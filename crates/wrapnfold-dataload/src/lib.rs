use anyhow::{Context, Error, Result};
use burn::{
    Tensor,
    data::{
        dataloader::{DataLoader, DataLoaderBuilder, batcher::Batcher},
        dataset::{
            Dataset, DatasetError, InMemDataset,
            transform::{ComposedDataset, PartialDataset, SelectionDataset, ShuffledDataset},
        },
    },
    tensor::TensorData,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rustc_hash::FxHashMap;
use std::{
    f32::consts::PI,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
    sync::{Arc, Mutex},
};
use structscope_core::{ParseOptions, Residue, Structure};
use structscope_features::dihedral::{self, ResidueDihedrals};
use wrapnfold_model::{
    domain::{AminoAcid, NUM_AMINO_ACIDS},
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
                dihedrals.push((
                    angles.phi.unwrap_or(0.0).to_radians() as f32,
                    angles.psi.unwrap_or(0.0).to_radians() as f32,
                ));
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
    max_chain_length: usize,
    cfg_dropout_prob: f64,
}

impl TrainBatcher {
    pub fn new(seed: u64, max_chain_length: usize, cfg_dropout_prob: f64) -> Self {
        Self {
            rng: Arc::new(Mutex::new(StdRng::seed_from_u64(seed))),
            max_chain_length,
            cfg_dropout_prob,
        }
    }
}

fn wrap_torus_f32(angle: f32) -> f32 {
    let two_pi = 2.0 * PI;
    let shifted = angle + PI;
    shifted - (shifted / two_pi).floor() * two_pi - PI
}

fn downsample_angles(angles: &[(f32, f32)], window: usize) -> Vec<(f32, f32)> {
    if window <= 1 {
        return angles.to_vec();
    }
    angles
        .chunks(window)
        .map(|chunk| {
            let (mut s_phi, mut c_phi, mut s_psi, mut c_psi) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for &(phi, psi) in chunk {
                s_phi += phi.sin();
                c_phi += phi.cos();
                s_psi += psi.sin();
                c_psi += psi.cos();
            }
            (s_phi.atan2(c_phi), s_psi.atan2(c_psi))
        })
        .collect()
}

fn upsample_angles(angles: &[(f32, f32)], scale: usize, target_len: usize) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(target_len);
    for &pair in angles {
        for _ in 0..scale {
            if out.len() == target_len {
                return out;
            }
            out.push(pair);
        }
    }
    out.resize(target_len, (0.0, 0.0));
    out
}

fn downsample_aa_probs(aas: &[AminoAcid], window: usize) -> Vec<[f32; NUM_AMINO_ACIDS]> {
    let chunks = aas.len().div_ceil(window.max(1));
    let mut out = Vec::with_capacity(chunks);
    for chunk in aas.chunks(window.max(1)) {
        let mut probs = [0.0f32; NUM_AMINO_ACIDS];
        let denom = chunk.len() as f32;
        for &aa in chunk {
            let idx = aa as usize;
            if idx < NUM_AMINO_ACIDS {
                probs[idx] += 1.0 / denom;
            }
        }
        out.push(probs);
    }
    out
}

impl Batcher<LoadedStructure, TrainBatch> for TrainBatcher {
    fn batch(&self, items: Vec<LoadedStructure>, device: &burn::prelude::Device) -> TrainBatch {
        let goarsity_levels = WrapnfoldModel::coarsity_schedule();
        let coarsest = goarsity_levels[0];

        let mut rng = self.rng.lock().unwrap();

        let mut x1_batch: Vec<Vec<(f32, f32)>> = Vec::with_capacity(items.len());
        let mut xt_batch: Vec<Vec<(f32, f32)>> = Vec::with_capacity(items.len());
        let mut prev_batch: Vec<Vec<(f32, f32)>> = Vec::with_capacity(items.len());
        let mut aa_batch: Vec<Vec<[f32; NUM_AMINO_ACIDS]>> = Vec::with_capacity(items.len());
        let mut raw_coords_batch: Vec<Option<Vec<(f32, f32, f32)>>> = Vec::with_capacity(items.len());
        let mut eff_lengths: Vec<usize> = Vec::with_capacity(items.len());
        let mut t_vals: Vec<f32> = Vec::with_capacity(items.len());
        let mut k_vals: Vec<usize> = Vec::with_capacity(items.len());

        for item in &items {
            let Some(chain) = item.chains.first() else {
                continue;
            };
            let start = if chain.length > self.max_chain_length {
                rng.random_range(0..=(chain.length - self.max_chain_length))
            } else {
                0
            };
            let end = (start + self.max_chain_length).min(chain.length);
            let raw_angles = &chain.backbone_dihedrals[start..end];
            let raw_aas = &chain.amino_acids[start..end];

            let k_idx = rng.random_range(0..goarsity_levels.len());
            let k = goarsity_levels[k_idx];
            let t = rng.random::<f32>();
            let drop_cfg = self.cfg_dropout_prob > 0.0 && rng.random::<f64>() < self.cfg_dropout_prob;

            let x1 = downsample_angles(raw_angles, k);
            let eff_len = x1.len();

            let prev = if k >= coarsest {
                vec![(0.0, 0.0); eff_len]
            } else {
                let prev_scale = goarsity_levels[k_idx - 1];
                let coarse = downsample_angles(raw_angles, prev_scale);
                upsample_angles(&coarse, prev_scale / k, eff_len)
            };

            let xt: Vec<(f32, f32)> = x1
                .iter()
                .map(|&(phi1, psi1)| {
                    let phi0 = rng.random_range(-PI..PI);
                    let psi0 = rng.random_range(-PI..PI);
                    (
                        wrap_torus_f32(phi0 + t * wrap_torus_f32(phi1 - phi0)),
                        wrap_torus_f32(psi0 + t * wrap_torus_f32(psi1 - psi0)),
                    )
                })
                .collect();

            let aa_probs = if drop_cfg {
                vec![[0.0f32; NUM_AMINO_ACIDS]; eff_len]
            } else {
                downsample_aa_probs(raw_aas, k)
            };

            let raw_coords = if k == 1 {
                Some(chain.backbone_coordinates[start * 3..end * 3].to_vec())
            } else {
                None
            };

            x1_batch.push(x1);
            xt_batch.push(xt);
            prev_batch.push(prev);
            aa_batch.push(aa_probs);
            raw_coords_batch.push(raw_coords);
            eff_lengths.push(eff_len);
            t_vals.push(t);
            k_vals.push(k);
        }
        drop(rng);

        let batch_size = eff_lengths.len();
        let chain_length = eff_lengths.iter().copied().max().unwrap_or(0);

        let mut x1_angles = DihedralAngleChain::from_dihedrals_vec(x1_batch, chain_length, device);
        let mut xt_angles = DihedralAngleChain::from_dihedrals_vec(xt_batch, chain_length, device);
        let mut prev_angles = DihedralAngleChain::from_dihedrals_vec(prev_batch, chain_length, device);

        let k_i64: Vec<i64> = k_vals.iter().map(|&k| k as i64).collect();
        let k_int = Tensor::<1, burn::tensor::Int>::from_data(TensorData::new(k_i64, [batch_size]), device);
        x1_angles.goarsity = k_int.clone();
        xt_angles.goarsity = k_int.clone();
        prev_angles.goarsity = k_int.clone();

        let mut aa_data = Vec::with_capacity(batch_size * chain_length * NUM_AMINO_ACIDS);
        for probs in aa_batch {
            for p in probs.iter().take(chain_length) {
                aa_data.extend_from_slice(p);
            }
            for _ in probs.len()..chain_length {
                aa_data.extend_from_slice(&[0.0f32; NUM_AMINO_ACIDS]);
            }
        }
        let aa_tensor = Tensor::<1>::from_data(aa_data.as_slice(), device)
            .reshape([batch_size, chain_length, NUM_AMINO_ACIDS]);
        let lens_i64: Vec<i64> = eff_lengths.iter().map(|&l| l as i64).collect();
        let aa_distr = AminoAcidDistribution {
            probabilities: aa_tensor,
            goarsity: k_int,
            lengths: Tensor::<1, burn::tensor::Int>::from_data(
                TensorData::new(lens_i64, [batch_size]),
                device,
            ),
        };

        let length_mask = lengths_to_mask(eff_lengths.as_slice(), chain_length, device);
        let t_tensor = Tensor::<1>::from_data(TensorData::from(t_vals.as_slice()), device);
        let k_f32: Vec<f32> = k_vals.iter().map(|&k| k as f32).collect();

        // Real PDB distances for fine (k=1) samples; reconstructed distances for coarse samples.
        let dist_slices: Vec<Tensor<3>> = (0..batch_size)
            .map(|i| {
                let coords = if let Some(ref xyz) = raw_coords_batch[i] {
                    ChainBackboneCoordinates::from_xyz_vec(vec![xyz.clone()], chain_length, device)
                } else {
                    let single_angles = x1_angles.angles.clone().slice(burn::tensor::s![i..i + 1, .., ..]);
                    let single_chain = DihedralAngleChain {
                        angles: single_angles,
                        goarsity: Tensor::ones([1], device),
                        lengths: vec![eff_lengths[i]],
                    };
                    ChainBackboneCoordinates::from_torsion_angled_chain(single_chain)
                };
                coords.pairwise_distances().distances
            })
            .collect();
        let x_selfdistances = ChainBackboneDistances {
            distances: Tensor::cat(dist_slices, 0),
        };

        TrainBatch {
            aa_distr,
            x_t: xt_angles.sincos(),
            x_k_pred: prev_angles.sincos(),
            t: t_tensor,
            k: Tensor::from_data(TensorData::from(k_f32.as_slice()), device),
            x_angles: x1_angles,
            x_selfdistances,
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
    max_chain_length: usize,
    cfg_dropout_prob: f64,
    device: burn::prelude::Device,
) -> Arc<dyn DataLoader<TrainBatch>> {
    DataLoaderBuilder::new(TrainBatcher::new(seed, max_chain_length, cfg_dropout_prob))
        .num_workers(4)
        .shuffle(seed)
        .set_device(device)
        .batch_size(batch_size)
        .build(dataset)
}

pub fn residue_to_amino_acid(residue: &Residue) -> AminoAcid {
    AminoAcid::from_three_letter(&residue.name)
}
