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
    tensor::{Bool, Int, TensorData},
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
use structscope_core::{ParseOptions, Structure};
use structscope_features::dihedral::{self, ResidueDihedrals};
use wrapnfold_model::{
    domain::{AminoAcid, interpolate_torus_tensor, target_velocity, wrap_torus},
    items::{InferenceBatch, TrainBatch},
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
        // Validate upfront and immediately drop parsed structure to avoid holding all PDBs in RAM.
        if load_structure(&item, structure_files_dir).is_err() {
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
        let len = cluster.len();
        let mid_index = if len <= 1 {
            len
        } else {
            ((len as f64) * ratio)
                .round()
                .clamp(1.0, (len - 1) as f64) as usize
        };
        (
            PartialDataset::new(Arc::clone(&cluster), 0, mid_index),
            PartialDataset::new(Arc::clone(&cluster), mid_index, len),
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

fn load_structure(
    item: &DomainListItem,
    structure_files_dir: &Path,
) -> Result<LoadedStructure, String> {
    let path = structure_files_dir.join(&item.label);
    let structure = structscope_core::parse_str(
        &std::fs::read_to_string(&path).map_err(|e| e.to_string())?,
        structscope_core::InputFormat::Pdb,
        Some(path.display().to_string()),
        ParseOptions { keep_hetero: false },
    )
    .map_err(|e| e.to_string())?;

    let dihedral_backbone = dihedral::backbone_dihedrals(&structure);
    let by_chain = dihedral_backbone.into_iter().fold(
        FxHashMap::<String, Vec<ResidueDihedrals>>::default(),
        |mut acc, item| {
            acc.entry(item.chain_id.clone()).or_default().push(item);
            acc
        },
    );

    let mut chains = Vec::with_capacity(by_chain.len());
    for mut chain in by_chain.into_values() {
        let Some(first) = chain.first() else {
            continue;
        };
        let chain_id = first.chain_id.clone();
        let found_chain = structure
            .chains
            .iter()
            .find(|c| c.id == chain_id)
            .ok_or_else(|| format!("Missing chain {chain_id} in {}", item.label))?;
        chain.sort_by_key(|d| d.seq_number);

        let mut coordinates = Vec::with_capacity(chain.len() * 3);
        let mut amino_acids = Vec::with_capacity(chain.len());
        let mut dihedrals = Vec::with_capacity(chain.len());
        let mut prev_seq: Option<i32> = None;

        for angles in chain {
            if let Some(prev) = prev_seq
                && angles.seq_number != prev + 1
            {
                return Err(format!(
                    "Non-continuous sequence index in {} chain {chain_id}: {prev} -> {}",
                    item.label, angles.seq_number
                ));
            }
            prev_seq = Some(angles.seq_number);

            let found_residue = found_chain
                .residues
                .iter()
                .find(|r| r.seq_number == angles.seq_number)
                .ok_or_else(|| {
                    format!(
                        "Missing residue {} in {} chain {chain_id}",
                        angles.seq_number, item.label
                    )
                })?;

            for atom_name in ["N", "CA", "C"] {
                let atom = found_residue
                    .atoms
                    .iter()
                    .find(|a| a.name == atom_name)
                    .ok_or_else(|| {
                        format!(
                            "Missing backbone atom {atom_name} at seq {} in {} chain {chain_id}",
                            angles.seq_number, item.label
                        )
                    })?;
                coordinates.push((atom.x as f32, atom.y as f32, atom.z as f32));
            }
            dihedrals.push((
                angles.phi.unwrap_or(0.0).to_radians() as f32,
                angles.psi.unwrap_or(0.0).to_radians() as f32,
            ));
            amino_acids.push(AminoAcid::from_three_letter(&found_residue.name));
        }

        chains.push(LoadedChain {
            chain_id,
            length: amino_acids.len(),
            backbone_coordinates: coordinates,
            amino_acids,
            backbone_dihedrals: dihedrals,
        });
    }

    if chains.is_empty() {
        return Err(format!("No valid chains in {}", item.label));
    }

    Ok(LoadedStructure {
        domain: item.clone(),
        structure,
        chains,
    })
}

fn map_domain_list_to_loaded(
    dataset: impl Dataset<DomainListItem>,
    structure_files_dir: impl AsRef<Path>,
) -> impl Dataset<LoadedStructure> {
    let structure_files_dir = structure_files_dir.as_ref().to_path_buf();
    BetterMappedDataset::functional_new(dataset, move |item| {
        load_structure(&item, &structure_files_dir)
            .map_err(|e| DatasetError::new(std::io::Error::other(e)))
    })
}

pub struct TrainBatcher {
    rng: Arc<Mutex<StdRng>>,
    chain_length: usize,
    cfg_dropout_prob: f64,
    prev_jitter_std: f32,
    prev_dropout_prob: f64,
    scale_weights: [f32; 3],
}

impl TrainBatcher {
    pub fn new(
        seed: u64,
        chain_length: usize,
        cfg_dropout_prob: f64,
        prev_jitter_std: f32,
        prev_dropout_prob: f64,
        scale_weights: [f32; 3],
    ) -> Self {
        Self {
            rng: Arc::new(Mutex::new(StdRng::seed_from_u64(seed))),
            chain_length,
            cfg_dropout_prob,
            prev_jitter_std,
            prev_dropout_prob,
            scale_weights,
        }
    }
}

impl Batcher<LoadedStructure, TrainBatch> for TrainBatcher {
    fn batch(&self, items: Vec<LoadedStructure>, device: &burn::prelude::Device) -> TrainBatch {
        let goarsity_levels = WrapnfoldModel::coarsity_schedule();
        let coarsest = goarsity_levels[0];

        let mut rng = self.rng.lock().unwrap();

        struct PreparedSample {
            x1: DihedralAngleChain,
            prev: DihedralAngleChain,
            aa: AminoAcidDistribution,
            raw_aa: AminoAcidDistribution,
            raw_len: usize,
            eff_len: usize,
            t: f32,
            k: usize,
            x0: Vec<(f32, f32)>,
        }

        let total_weight: f32 = self.scale_weights.iter().sum::<f32>().max(1e-6);
        let mut prepared = Vec::with_capacity(items.len());
        for item in &items {
            let Some(chain) = item.chains.first() else {
                continue;
            };
            let start = if chain.length > self.chain_length {
                rng.random_range(0..=(chain.length - self.chain_length))
            } else {
                0
            };
            let end = (start + self.chain_length).min(chain.length);
            let actual_len = end - start;

            let mut draw = rng.random::<f32>() * total_weight;
            let mut k_idx = goarsity_levels.len() - 1;
            for (idx, &w) in self.scale_weights.iter().enumerate() {
                if draw <= w {
                    k_idx = idx;
                    break;
                }
                draw -= w;
            }
            let k = goarsity_levels[k_idx];
            let t = rng.random::<f32>();
            let drop_cfg =
                self.cfg_dropout_prob > 0.0 && rng.random::<f64>() < self.cfg_dropout_prob;
            let drop_prev =
                self.prev_dropout_prob > 0.0 && rng.random::<f64>() < self.prev_dropout_prob;

            let raw_x1 = DihedralAngleChain::from_dihedrals_vec(
                vec![chain.backbone_dihedrals[start..end].to_vec()],
                actual_len,
                device,
            );
            let x1 = raw_x1.downsample(k);
            let eff_len = x1.angles.dims()[1];

            let prev = if k >= coarsest || drop_prev {
                DihedralAngleChain::zeroes(1, eff_len, device)
            } else {
                let prev_scale = goarsity_levels[k_idx - 1];
                let base = raw_x1
                    .downsample(prev_scale)
                    .upsample(prev_scale / k)
                    .slice_length(eff_len);
                if self.prev_jitter_std > 0.0 {
                    let jitter: Vec<f32> = (0..eff_len * 2)
                        .map(|_| {
                            // Irwin-Hall (sum of 3 uniforms scaled) avoids pulling in rand_distr.
                            let u = rng.random_range(-1.0f32..1.0)
                                + rng.random_range(-1.0f32..1.0)
                                + rng.random_range(-1.0f32..1.0);
                            u * self.prev_jitter_std
                        })
                        .collect();
                    let jitter_t =
                        Tensor::<1>::from_data(jitter.as_slice(), device).reshape([1, eff_len, 2]);
                    DihedralAngleChain {
                        angles: wrap_torus(base.angles + jitter_t),
                        goarsity: base.goarsity,
                        lengths: base.lengths,
                    }
                } else {
                    base
                }
            };

            let raw_aa = AminoAcidDistribution::from_vec(
                vec![chain.amino_acids[start..end].to_vec()],
                actual_len,
                device,
            );
            let drop_mask =
                Tensor::<1, Bool>::from_data(TensorData::new(vec![drop_cfg], [1]), device);
            let raw_aa = raw_aa.apply_cfg_dropout(&drop_mask);
            let aa = raw_aa.downsample(k);

            let x0 = (0..eff_len)
                .map(|_| (rng.random_range(-PI..PI), rng.random_range(-PI..PI)))
                .collect();

            prepared.push(PreparedSample {
                x1,
                prev,
                aa,
                raw_aa,
                raw_len: actual_len,
                eff_len,
                t,
                k,
                x0,
            });
        }
        drop(rng);

        let batch_size = prepared.len();
        if batch_size == 0 {
            let zeros_4 = Tensor::zeros([1, 1, 4], device);
            let zeros_2 = Tensor::zeros([1, 1, 2], device);
            let zeros_aa = Tensor::zeros([1, 1, 20], device);
            let zeros_dist = Tensor::zeros([1, 3, 3], device);
            let one_i = Tensor::<1, Int>::ones([1], device);
            let zero_l = Tensor::<1, Int>::zeros([1], device);
            return TrainBatch {
                aa_distr: AminoAcidDistribution {
                    probabilities: zeros_aa.clone(),
                    goarsity: one_i.clone(),
                    lengths: zero_l.clone(),
                },
                raw_aa_distr: AminoAcidDistribution {
                    probabilities: zeros_aa,
                    goarsity: one_i.clone(),
                    lengths: zero_l,
                },
                x_t: wrapnfold_model::proteinchains::DihedralSincosChain {
                    vectors: zeros_4.clone(),
                    goarsity: one_i.clone(),
                    lengths: Tensor::<1, Int>::zeros([1], device),
                },
                x_k_pred: wrapnfold_model::proteinchains::DihedralSincosChain {
                    vectors: zeros_4,
                    goarsity: one_i.clone(),
                    lengths: Tensor::<1, Int>::zeros([1], device),
                },
                t: Tensor::zeros([1], device),
                k: Tensor::ones([1], device),
                target_angles: DihedralAngleChain {
                    angles: zeros_2.clone(),
                    goarsity: one_i,
                    lengths: Tensor::<1, Int>::zeros([1], device),
                },
                target_velocity: zeros_2,
                target_selfdistance: ChainBackboneDistances {
                    distances: zeros_dist,
                },
                length_mask: Tensor::<2, Bool>::from_data(TensorData::new(vec![false], [1, 1]), device),
                batch_size: 0,
                chain_length: 1,
            };
        }
        let chain_length = self.chain_length;
        let eff_lengths: Vec<usize> = prepared.iter().map(|s| s.eff_len).collect();
        let t_vals: Vec<f32> = prepared.iter().map(|s| s.t).collect();
        let k_vals: Vec<usize> = prepared.iter().map(|s| s.k).collect();
        let k_i64: Vec<i64> = k_vals.iter().map(|&k| k as i64).collect();
        let k_f32: Vec<f32> = k_vals.iter().map(|&k| k as f32).collect();
        let k_int = Tensor::<1, Int>::from_data(TensorData::new(k_i64, [batch_size]), device);
        let lens_i64: Vec<i64> = eff_lengths.iter().map(|&l| l as i64).collect();

        let lens_tensor =
            Tensor::<1, Int>::from_data(TensorData::new(lens_i64, [batch_size]), device);

        let x1_padded: Vec<Tensor<3>> = prepared
            .iter()
            .map(|s| s.x1.slice_length(chain_length).angles)
            .collect();
        let prev_padded: Vec<Tensor<3>> = prepared
            .iter()
            .map(|s| s.prev.slice_length(chain_length).angles)
            .collect();
        let aa_padded: Vec<Tensor<3>> = prepared
            .iter()
            .map(|s| {
                let l = s.eff_len;
                if l < chain_length {
                    let pad = Tensor::zeros([1, chain_length - l, s.aa.probabilities.dims()[2]], device);
                    Tensor::cat(vec![s.aa.probabilities.clone(), pad], 1)
                } else {
                    s.aa.probabilities.clone()
                }
            })
            .collect();
        let raw_aa_padded: Vec<Tensor<3>> = prepared
            .iter()
            .map(|s| {
                let l = s.raw_len;
                if l < chain_length {
                    let pad = Tensor::zeros([1, chain_length - l, s.raw_aa.probabilities.dims()[2]], device);
                    Tensor::cat(vec![s.raw_aa.probabilities.clone(), pad], 1)
                } else {
                    s.raw_aa.probabilities.clone()
                }
            })
            .collect();
        let raw_lens_i64: Vec<i64> = prepared.iter().map(|s| s.raw_len as i64).collect();
        let raw_lens_tensor =
            Tensor::<1, Int>::from_data(TensorData::new(raw_lens_i64, [batch_size]), device);

        let x0_batch = DihedralAngleChain::from_dihedrals_vec(
            prepared.iter().map(|s| s.x0.clone()).collect(),
            chain_length,
            device,
        );
        let x1_angles = DihedralAngleChain {
            angles: Tensor::cat(x1_padded, 0),
            goarsity: k_int.clone(),
            lengths: lens_tensor.clone(),
        };
        let prev_angles = DihedralAngleChain {
            angles: Tensor::cat(prev_padded, 0),
            goarsity: k_int.clone(),
            lengths: lens_tensor.clone(),
        };
        let aa_distr = AminoAcidDistribution {
            probabilities: Tensor::cat(aa_padded, 0),
            goarsity: k_int.clone(),
            lengths: lens_tensor.clone(),
        };
        let raw_aa_distr = AminoAcidDistribution {
            probabilities: Tensor::cat(raw_aa_padded, 0),
            goarsity: Tensor::ones([batch_size], device),
            lengths: raw_lens_tensor,
        };

        let t_tensor = Tensor::<1>::from_data(TensorData::from(t_vals.as_slice()), device);
        let t_bcast = t_tensor.clone().unsqueeze_dim::<2>(1).unsqueeze_dim::<3>(2);
        let vel_target = target_velocity(x0_batch.angles.clone(), x1_angles.angles.clone());
        let xt_angles = DihedralAngleChain {
            angles: interpolate_torus_tensor(x0_batch.angles, x1_angles.angles.clone(), t_bcast),
            goarsity: k_int,
            lengths: lens_tensor,
        };

        let length_mask = lengths_to_mask(eff_lengths.as_slice(), chain_length, device);

        // Use idealized NeRF distances for all scales so training distogram loss has zero floor.
        let x_selfdistances =
            ChainBackboneCoordinates::from_torsion_angled_chain(x1_angles.clone())
                .pairwise_distances();

        TrainBatch {
            aa_distr,
            raw_aa_distr,
            x_t: xt_angles.sincos(),
            x_k_pred: prev_angles.sincos(),
            t: t_tensor,
            k: Tensor::from_data(TensorData::from(k_f32.as_slice()), device),
            target_angles: x1_angles,
            target_velocity: vel_target,
            target_selfdistance: x_selfdistances,
            length_mask,
            batch_size,
            chain_length,
        }
    }
}

pub struct InferenceBatcher {
    chain_length: usize,
}

impl InferenceBatcher {
    pub fn new(chain_length: usize) -> Self {
        Self { chain_length }
    }
}

impl Batcher<LoadedStructure, InferenceBatch> for InferenceBatcher {
    fn batch(
        &self,
        items: Vec<LoadedStructure>,
        device: &burn::prelude::Device,
    ) -> InferenceBatch {
        let mut coords_batch = Vec::with_capacity(items.len());
        let mut dihedrals_batch = Vec::with_capacity(items.len());
        let mut aa_batch = Vec::with_capacity(items.len());
        let mut lengths = Vec::with_capacity(items.len());

        for item in &items {
            let Some(chain) = item.chains.first() else {
                continue;
            };
            let len = chain.length.min(self.chain_length);
            coords_batch.push(chain.backbone_coordinates[..len * 3].to_vec());
            dihedrals_batch.push(chain.backbone_dihedrals[..len].to_vec());
            aa_batch.push(chain.amino_acids[..len].to_vec());
            lengths.push(len);
        }

        let batch_size = lengths.len();
        if batch_size == 0 {
            return InferenceBatch {
                aa_distr: AminoAcidDistribution {
                    probabilities: Tensor::zeros([1, 1, 20], device),
                    goarsity: Tensor::<1, Int>::ones([1], device),
                    lengths: Tensor::<1, Int>::zeros([1], device),
                },
                target_angles: DihedralAngleChain {
                    angles: Tensor::zeros([1, 1, 2], device),
                    goarsity: Tensor::<1, Int>::ones([1], device),
                    lengths: Tensor::<1, Int>::zeros([1], device),
                },
                target_selfdistance: ChainBackboneDistances {
                    distances: Tensor::zeros([1, 3, 3], device),
                },
                length_mask: Tensor::<2, Bool>::from_data(TensorData::new(vec![false], [1, 1]), device),
                batch_size: 0,
                chain_length: 1,
            };
        }
        let chain_length = self.chain_length;
        let coordinates =
            ChainBackboneCoordinates::from_xyz_vec(coords_batch, chain_length, device);
        let aa_distr = AminoAcidDistribution::from_vec(aa_batch, chain_length, device);
        let x_angles = DihedralAngleChain::from_dihedrals_vec(dihedrals_batch, chain_length, device);
        let length_mask = lengths_to_mask(lengths.as_slice(), chain_length, device);

        InferenceBatch {
            aa_distr,
            target_angles: x_angles,
            target_selfdistance: ChainBackboneDistances::from(coordinates),
            length_mask,
            batch_size,
            chain_length,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn train_batch_loader(
    dataset: impl Dataset<LoadedStructure> + 'static,
    seed: u64,
    batch_size: usize,
    chain_length: usize,
    cfg_dropout_prob: f64,
    prev_jitter_std: f32,
    prev_dropout_prob: f64,
    scale_weights: [f32; 3],
    device: burn::prelude::Device,
) -> Arc<dyn DataLoader<TrainBatch>> {
    DataLoaderBuilder::new(TrainBatcher::new(
        seed,
        chain_length,
        cfg_dropout_prob,
        prev_jitter_std,
        prev_dropout_prob,
        scale_weights,
    ))
        .num_workers(8)
        .shuffle(seed)
        .set_device(device)
        .batch_size(batch_size)
        .build(dataset)
}

pub fn inference_batch_loader(
    dataset: impl Dataset<LoadedStructure> + 'static,
    batch_size: usize,
    chain_length: usize,
    device: burn::prelude::Device,
) -> Arc<dyn DataLoader<InferenceBatch>> {
    DataLoaderBuilder::new(InferenceBatcher::new(chain_length))
        .num_workers(8)
        .set_device(device)
        .batch_size(batch_size)
        .build(dataset)
}
