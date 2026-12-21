use anyhow::{Context, Error, Result};
use burn::{Tensor, data::{
    dataloader::{DataLoader, DataLoaderBuilder, batcher::Batcher}, dataset::{
        Dataset, DatasetError, InMemDataset, transform::{
            ComposedDataset, PartialDataset, SelectionDataset, ShuffledDataset,
        },
    },
}, tensor::TensorData};
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::IndexedRandom};
use rustc_hash::FxHashMap;
use std::{
    fs::File, io::{BufRead, BufReader}, path::Path, sync::{Arc, Mutex},
};
use structscope_core::{ParseOptions, Residue, Structure};
use structscope_features::dihedral::{self, ResidueDihedrals};
use wrapnfold_model::{
    domain::{AminoAcid, interpolate_torus_tensor},
    items::TrainBatch,
    model::WrapnfoldModel,
    proteinchains::{
        AminoAcidDistribution, ChainBackboneCoordinates, ChainBackboneDistances,
        DihedralAngleChain, lengths_to_mask,
    },
};

use crate::extensions::BetterMappedDataset;

pub mod extensions;

#[derive(Debug, Clone, PartialEq)]
pub struct DomainListItem {
    pub label: String,
    pub class_id: u32,
    pub architecture_id: u32,
    pub topology_id: u32,
    pub homologous_superfamily_id: u32,
    pub residue_count: u32,
    /// in angstroms
    pub resolution: f32,
}

#[derive(Debug, Clone)]
pub struct LoadedStructure {
    pub domain: DomainListItem,
    pub structure: Structure,
    pub chains: Vec<LoadedChain>,
}

#[derive(Debug, Clone)]
pub struct LoadedChain {
    pub chain_id: String,
    pub length: usize,
    pub backbone_coordinates: Vec<(f32, f32, f32)>,
    pub amino_acids: Vec<AminoAcid>,
    pub backbone_dihedrals: Vec<(f32, f32)>,
}

impl DomainListItem {
    pub fn from_line(line: &str) -> Result<Self> {
        let mut parts = line.split_whitespace();

        let label = parts
            .next()
            .ok_or_else(|| Error::msg("Missing label"))?
            .to_string();
        let class_id = parts
            .next()
            .ok_or_else(|| Error::msg("Missing class_id"))?
            .parse::<u32>()?;
        let architecture_id = parts
            .next()
            .ok_or_else(|| Error::msg("Missing architecture_id"))?
            .parse::<u32>()?;
        let topology_id = parts
            .next()
            .ok_or_else(|| Error::msg("Missing topology_id"))?
            .parse::<u32>()?;
        let homologous_superfamily_id = parts
            .next()
            .ok_or_else(|| Error::msg("Missing homologous_superfamily_id"))?
            .parse::<u32>()?;

        // Skip S35, S60, S95, S100
        let mut parts = parts.skip(4);

        let residue_count = parts
            .next()
            .ok_or_else(|| Error::msg("Missing residue_count"))?
            .parse::<u32>()?;
        let resolution = parts
            .next()
            .ok_or_else(|| Error::msg("Missing resolution"))?
            .parse::<f32>()?;
        Ok(Self {
            label,
            class_id,
            architecture_id,
            topology_id,
            homologous_superfamily_id,
            residue_count,
            resolution,
        })
    }
}

pub fn iterate_domain_list(
    path: impl AsRef<Path>,
) -> Result<impl Iterator<Item = Result<DomainListItem>>> {
    let path = path.as_ref();
    let file = File::open(path).context(format!(
        "Failed to open domain list file: {}",
        path.display()
    ))?;
    let reader = BufReader::new(file);

    Ok(reader.lines().filter_map(|line| {
        let line = match line.map_err(Error::new) {
            Ok(line) => line,
            Err(e) => return Some(Err(e)),
        };
        if line.is_empty() || line.starts_with("#") {
            return None;
        }
        Some(DomainListItem::from_line(&line))
    }))
}

#[derive(Debug, Clone, PartialEq)]
pub enum ClusterLevel {
    CAT,
    CATH,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Cluster {
    CAT(u32, u32, u32),
    CATH(u32, u32, u32, u32),
}

pub fn load_domain_clusters(
    domain_list_path: impl AsRef<Path>,
    structure_files_dir: impl AsRef<Path>,
    cluster_level: ClusterLevel,
) -> Result<Vec<SelectionDataset<InMemDataset<DomainListItem>, DomainListItem>>> {
    let structure_files_dir = structure_files_dir.as_ref();

    let mut all_items = Vec::with_capacity(256);
    let mut cluster_indices = FxHashMap::with_capacity_and_hasher(256, Default::default());

    for item in iterate_domain_list(domain_list_path)? {
        let item = item?;
        if !structure_files_dir.join(&item.label).is_file() {
            continue;
        }
        let cluster = match cluster_level {
            ClusterLevel::CAT => {
                Cluster::CAT(item.class_id, item.architecture_id, item.topology_id)
            }
            ClusterLevel::CATH => Cluster::CATH(
                item.class_id,
                item.architecture_id,
                item.topology_id,
                item.homologous_superfamily_id,
            ),
        };

        cluster_indices
            .entry(cluster)
            .or_insert_with(Vec::new)
            .push(all_items.len());
        all_items.push(item);
    }

    let base_dataset = Arc::new(InMemDataset::new(all_items));
    let cluster_datasets = cluster_indices
        .into_values()
        .map(|indices| SelectionDataset::from_indices_checked(Arc::clone(&base_dataset), indices))
        .collect();

    Ok(cluster_datasets)
}

pub fn load_train_test_split<P: AsRef<Path>>(
    data_folder: P,
    cluster_level: ClusterLevel,
    ratio: f64,
    rng: &mut StdRng,
) -> Result<(
    impl Dataset<LoadedStructure> + use<P>,
    impl Dataset<LoadedStructure> + use<P>,
)> {
    let domain_clusters = load_domain_clusters(
        data_folder.as_ref().join("domain-list.txt"),
        data_folder.as_ref(),
        cluster_level,
    )?;
    let shuffled_clusters = domain_clusters
        .into_iter()
        .map(|cluster| ShuffledDataset::new(cluster, &mut *rng));
    let split_clusters = shuffled_clusters.map(|cluster| {
        let cluster = Arc::new(cluster);
        let mid_index = (cluster.len() as f64 * ratio) as usize;
        (
            PartialDataset::new(Arc::clone(&cluster), 0, mid_index),
            PartialDataset::new(Arc::clone(&cluster), mid_index, cluster.len()),
        )
    });
    let (train_datasets, test_datasets): (Vec<_>, Vec<_>) = split_clusters.unzip();
    let train_dataset = ComposedDataset::new(train_datasets);
    let test_dataset = ComposedDataset::new(test_datasets);

    Ok((
        ShuffledDataset::new(
            map_domain_list_to_loaded(train_dataset, data_folder.as_ref().to_path_buf()),
            &mut *rng,
        ),
        ShuffledDataset::new(
            map_domain_list_to_loaded(test_dataset, data_folder.as_ref().to_path_buf()),
            &mut *rng,
        ),
    ))
}

fn map_domain_list_to_loaded(
    dataset: impl Dataset<DomainListItem>,
    structure_files_dir: impl AsRef<Path>,
) -> impl Dataset<LoadedStructure> {
    let structure_files_dir = structure_files_dir.as_ref().to_path_buf();
    BetterMappedDataset::functional_new(dataset, move |item| {
        let path = structure_files_dir.join(&item.label);
        let structure = structscope_core::parse_str(
            &std::fs::read_to_string(&path).map_err(DatasetError::new)?,
            structscope_core::InputFormat::Pdb,
            Some(path.display().to_string()),
            ParseOptions { keep_hetero: false },
        ).unwrap();

        let dihedral_backbone = dihedral::backbone_dihedrals(&structure);
        let by_chain = dihedral_backbone.into_iter().fold(
            FxHashMap::<String, Vec<ResidueDihedrals>>::default(),
            |mut acc, item| {
                acc.entry(item.chain_id.clone()).or_default().push(item);
                acc
            },
        );
        let chains = by_chain.into_values().map(|mut chain| {
            let found_chain = structure.chains.iter().find(|structure_chain| structure_chain.id == chain.first().unwrap().chain_id).unwrap();
            chain.sort_by_key(|item| item.seq_number);
            let chain_length = chain.len();
            let mut coordinates = Vec::with_capacity(chain_length * 3);
            let mut amino_acids = Vec::with_capacity(chain_length);
            let mut dihedrals = Vec::with_capacity(chain_length);

            for angles in chain {
                dihedrals.push((angles.phi.unwrap_or(0.0) as f32, angles.psi.unwrap_or(0.0) as f32));
                let found_residue = found_chain.residues.iter().find(|residue| residue.seq_number == angles.seq_number).unwrap().clone();
                for atom_name in ["N", "CA", "C"] {
                    let atom = found_residue.atoms.iter().find(|atom| atom.name == atom_name).unwrap();
                    coordinates.push((atom.x as f32, atom.y as f32, atom.z as f32));
                }
                amino_acids.push(residue_to_amino_acid(&found_residue));
            }

            LoadedChain { chain_id: found_chain.id.clone(), length: chain_length, backbone_coordinates: coordinates, amino_acids, backbone_dihedrals: dihedrals }
        }).collect::<Vec<_>>();

        Ok(LoadedStructure {
            domain: item.clone(),
            structure,
            chains,
        })
    })
}

pub struct TrainBatcher {
    rng: Arc<Mutex<StdRng>>,
    chain_length: usize,
}

impl TrainBatcher {
    pub fn new(seed: u64, chain_length: usize) -> Self {
        Self {
            rng: Arc::new(Mutex::new(StdRng::seed_from_u64(seed))),
            chain_length,
        }
    }
}

impl Batcher<LoadedStructure, TrainBatch> for TrainBatcher {
    fn batch(&self, items: Vec<LoadedStructure>, device: &burn::prelude::Device) -> TrainBatch {
        let total_coarsity: usize = WrapnfoldModel::GOARSITY_FACTORS.iter().product();
        let chain_length = self.chain_length.div_ceil(total_coarsity) * total_coarsity;
        let goarsity_levels = WrapnfoldModel::coarsity_schedule();

        let mut rng = self.rng.lock().unwrap();

        let mut coordinates_batch = Vec::with_capacity(items.len());
        let mut dihedrals_batch = Vec::with_capacity(items.len());
        let mut amino_acids_batch = Vec::with_capacity(items.len());
        let mut lengths = Vec::with_capacity(items.len());
        let mut t_vals = Vec::with_capacity(items.len());
        let mut k_vals = Vec::with_capacity(items.len());

        for item in &items {
            let Some(chain) = item.chains.first() else {
                continue;
            };
            let start = if chain.length > chain_length {
                rng.random_range(0..=(chain.length - chain_length))
            } else {
                0
            };
            let end = (start + chain_length).min(chain.length);
            let actual_len = end - start;

            coordinates_batch.push(chain.backbone_coordinates[start * 3..end * 3].to_vec());
            dihedrals_batch.push(chain.backbone_dihedrals[start..end].to_vec());
            amino_acids_batch.push(chain.amino_acids[start..end].to_vec());
            lengths.push(actual_len);
            t_vals.push(rng.random::<f32>());
            k_vals.push(*goarsity_levels.choose(&mut rng).unwrap() as f32);
        }
        drop(rng);

        let batch_size = lengths.len();
        let coordinates =
            ChainBackboneCoordinates::from_xyz_vec(coordinates_batch, chain_length, device);
        let aa_distr = AminoAcidDistribution::from_vec(amino_acids_batch, chain_length, device);
        let x_1 = DihedralAngleChain::from_dihedrals_vec(dihedrals_batch, chain_length, device);
        let length_mask = lengths_to_mask(lengths.as_slice(), chain_length, device);

        let x_0 = DihedralAngleChain::random_uniform(batch_size, chain_length, device);
        let t_tensor = Tensor::<1>::from_data(TensorData::from(t_vals.as_slice()), device);
        let t_bcast = t_tensor.clone().unsqueeze_dim::<2>(1).unsqueeze_dim::<3>(2);
        let x_t_angles = DihedralAngleChain {
            angles: interpolate_torus_tensor(x_0.angles, x_1.angles.clone(), t_bcast),
            goarsity: x_1.goarsity.clone(),
            lengths: lengths.clone(),
        };

        // Build coarse prior by downsampling x_1 at the coarsest scale present in this batch
        let coarse_scale = k_vals
            .iter()
            .copied()
            .fold(1.0f32, f32::max) as usize;
        let x_k_pred = if coarse_scale >= total_coarsity {
            DihedralAngleChain::zeroes(batch_size, chain_length, device).sincos()
        } else {
            x_1.downsample(coarse_scale)
                .upsample(coarse_scale)
                .slice_length(chain_length)
                .sincos()
        };

        TrainBatch {
            aa_distr,
            x_t: x_t_angles.sincos(),
            x_k_pred,
            t: t_tensor,
            k: Tensor::from_data(TensorData::from(k_vals.as_slice()), device),
            x_angles: x_1,
            x_selfdistances: ChainBackboneDistances::from(coordinates),
            length_mask,
            batch_size,
            chain_length,
        }
    }
}

pub fn train_batch_loader(
    dataset: impl Dataset<LoadedStructure> + 'static,
    seed: u64,
    batch_size: usize,
    chain_length: usize,
    device: burn::prelude::Device,
) -> Arc<dyn DataLoader<TrainBatch>> {
    DataLoaderBuilder::new(TrainBatcher::new(seed, chain_length))
        .num_workers(4)
        .shuffle(seed)
        .set_device(device)
        .batch_size(batch_size)
        .build(dataset)
}

pub fn residue_to_amino_acid(residue: &Residue) -> AminoAcid {
    match residue.name.as_str() {
        "ALA" => AminoAcid::Ala,
        "ARG" => AminoAcid::Arg,
        "ASN" => AminoAcid::Asn,
        "ASP" => AminoAcid::Asp,
        "CYS" => AminoAcid::Cys,
        "GLN" => AminoAcid::Gln,
        "GLU" => AminoAcid::Glu,
        "GLY" => AminoAcid::Gly,
        "HIS" => AminoAcid::His,
        "ILE" => AminoAcid::Ile,
        "LEU" => AminoAcid::Leu,
        "LYS" => AminoAcid::Lys,
        "MET" => AminoAcid::Met,
        "PHE" => AminoAcid::Phe,
        "PRO" => AminoAcid::Pro,
        "SER" => AminoAcid::Ser,
        "THR" => AminoAcid::Thr,
        "TRP" => AminoAcid::Trp,
        "TYR" => AminoAcid::Tyr,
        "VAL" => AminoAcid::Val,
        _ => AminoAcid::Unknown,
    }
}
