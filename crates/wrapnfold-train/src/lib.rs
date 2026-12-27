//! Training, evaluation, and TensorBoard logging for `wrapnfold`.

use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use anyhow::Result;
use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{Dataset, transform::PartialDataset},
    },
    module::Module,
    optim::{
        AdamWConfig, GradientsParams, ModuleOptimizer,
        grad_clipping::GradientClippingConfig,
        lr_scheduler::{
            LrSchedulerConfig, cosine::CosineAnnealingLrSchedulerConfig,
            linear::LinearLrSchedulerConfig, module_lr_scheduler::ModuleLearningRate,
            sequential::SequentialLrSchedulerConfig,
        },
    },
    tensor::Device,
    train::{
        InferenceStep, Learner, SupervisedTraining, TrainOutput, TrainStep,
        checkpoint::{ComposedCheckpointingStrategy, KeepLastNCheckpoints, MetricCheckpointingStrategy},
        metric::{
            LearningRateMetric,
            store::{Aggregate, Direction, Split},
        },
    },
};
use rand::{SeedableRng, rngs::StdRng};
use wrapnfold_dataload::{
    ClusterLevel, InferenceBatcher, inference_batch_loader, load_train_test_split,
    train_batch_loader,
};
use wrapnfold_model::{
    config::{LossConfig, WrapnfoldModelConfig},
    domain::{AminoAcid, implied_clean_angles},
    items::{InferenceBatch, TrainBatch},
    loss::{compute_basic_loss, compute_step_loss},
    metrics::{RamaStats, StructureMetrics, evaluate_structure},
    create_model,
    model::WrapnfoldModel,
    proteinchains::{ChainBackboneCoordinates, DihedralAngleChain},
};

pub mod logger;
pub mod metrics;
pub mod render;

use logger::{PendingImage, TensorboardLogger};
use render::render_backbone_overlay_png;

const VIZ_SAMPLES_PER_EPOCH: usize = 4;
use metrics::{
    AngularMaeMetric, AngularRmseMetric, BackboneRmsdMetric, CaRmsdMetric, ClashLossMetric,
    ClashRateMetric, DistogramLossMetric, GeodesicLossMetric, InferenceStepOutput, LddtMetric,
    RamaAllowedMetric, RamaFavoredMetric, RamaOutlierMetric, RamaZMetric, TmScoreMetric,
    TotalLossMetric, TrainStepOutput, VelocityMseLossMetric,
};

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub data_folder: PathBuf,
    pub checkpoint_dir: PathBuf,
    pub log_dir: PathBuf,
    pub seed: u64,
    pub batch_size: usize,
    pub grad_accumulation: usize,
    pub chain_length: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub grad_clip_norm: f32,
    pub cfg_dropout_prob: f64,
    pub inference_steps: usize,
    pub max_valid_items: usize,
    pub resume: Option<usize>,
    pub model_config: WrapnfoldModelConfig,
    pub loss_config: LossConfig,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            data_folder: PathBuf::from("data/cath-dataset-nonredundant-S40"),
            checkpoint_dir: PathBuf::from("out/checkpoints/default"),
            log_dir: PathBuf::from("out/tensorboard-logs"),
            seed: 42,
            batch_size: 4,
            grad_accumulation: 1,
            chain_length: 512,
            epochs: 1000,
            learning_rate: 1e-4,
            min_lr: 1e-6,
            warmup_steps: 500,
            grad_clip_norm: 0.5,
            cfg_dropout_prob: 0.1,
            inference_steps: 32,
            max_valid_items: 512,
            resume: None,
            model_config: WrapnfoldModelConfig::default(),
            loss_config: LossConfig::default(),
        }
    }
}

/// Wrapper binding `WrapnfoldModel` to loss config and the shared logger step counter.
#[derive(Debug, Module)]
pub struct WrapnfoldLearnerModel {
    pub model: WrapnfoldModel,
    #[module(skip)]
    loss_config: LossConfig,
    #[module(skip)]
    inference_steps: usize,
    #[module(skip)]
    valid_seed: u64,
    #[module(skip)]
    step_counter: Arc<AtomicUsize>,
    #[module(skip)]
    in_valid: Arc<AtomicBool>,
    #[module(skip)]
    log_dir: PathBuf,
    #[module(skip)]
    pending_images: Arc<Mutex<Vec<PendingImage>>>,
    #[module(skip)]
    viz_samples: Arc<Vec<InferenceBatch>>,
}

impl WrapnfoldLearnerModel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: WrapnfoldModel,
        loss_config: LossConfig,
        inference_steps: usize,
        valid_seed: u64,
        step_counter: Arc<AtomicUsize>,
        log_dir: PathBuf,
        pending_images: Arc<Mutex<Vec<PendingImage>>>,
        viz_samples: Vec<InferenceBatch>,
    ) -> Self {
        step_counter.store(model.train_step(), Ordering::Relaxed);
        Self {
            model,
            loss_config,
            inference_steps,
            valid_seed,
            step_counter,
            in_valid: Arc::new(AtomicBool::new(false)),
            log_dir,
            pending_images,
            viz_samples: Arc::new(viz_samples),
        }
    }
}

impl TrainStep for WrapnfoldLearnerModel {
    type Input = TrainBatch;
    type Output = TrainStepOutput;

    fn step(&self, batch: Self::Input) -> TrainOutput<Self::Output> {
        if self.in_valid.swap(false, Ordering::Relaxed) {
            batch.target_angles.angles.device().memory_cleanup();
        }
        // On --resume, Burn loads the checkpoint after WrapnfoldLearnerModel::new, so sync
        // the logger step counter once on the first train micro-batch to avoid logging at step 0.
        if self.step_counter.load(Ordering::Relaxed) == 0 {
            let loaded_step = self.model.train_step();
            if loaded_step > 0 {
                self.step_counter.store(loaded_step, Ordering::Relaxed);
            }
        }
        let xt_angles = batch.x_t.to_angle_chain();
        let v_pred = self.model.step(
            batch.x_t,
            &batch.aa_distr,
            batch.t.clone(),
            Some(&batch.length_mask),
        );
        let implied_angles = DihedralAngleChain::new(
            implied_clean_angles(xt_angles.angles, v_pred.angles.clone(), batch.t),
            &batch.length_mask,
        );
        let losses = compute_step_loss(
            &v_pred.angles,
            &batch.target_velocity,
            &implied_angles,
            &batch.target_angles,
            &batch.target_selfdistance,
            &batch.length_mask,
            &self.loss_config,
        );
        let total_loss = losses.total_loss.mean();
        let grads = total_loss.backward();
        let output = TrainStepOutput {
            total_loss,
            velocity_mse_loss: losses.velocity_mse_loss.mean(),
            geodesic_loss: losses.geodesic_loss.mean(),
            distogram_loss: losses.distogram_loss.mean(),
            clash_loss: losses.clash_loss.mean(),
        };
        TrainOutput::new(self, grads, output)
    }

    fn optimize(
        mut self,
        optim: &mut ModuleOptimizer,
        lr_module: ModuleLearningRate,
        grads: GradientsParams,
    ) -> Self {
        let next_step = self.model.increment_train_step();
        self.step_counter.store(next_step, Ordering::Relaxed);
        optim.step(lr_module, self, grads)
    }
}

impl InferenceStep for WrapnfoldLearnerModel {
    type Input = InferenceBatch;
    type Output = InferenceStepOutput;

    fn step(&self, batch: Self::Input) -> Self::Output {
        if !self.in_valid.swap(true, Ordering::Relaxed) {
            batch.target_angles.angles.device().memory_cleanup();
            let step = self.step_counter.load(Ordering::Relaxed);
            for (idx, sample) in self.viz_samples.iter().enumerate() {
                let sample_pred = self
                    .model
                    .run(
                        &sample.aa_distr,
                        self.inference_steps.max(1),
                        1.0,
                        self.valid_seed.wrapping_add(idx as u64),
                    )
                    .slice_length(sample.chain_length);
                capture_validation_viz(
                    &sample_pred,
                    &sample.target_angles,
                    &sample.aa_distr,
                    idx,
                    1,
                    step,
                    &self.log_dir,
                    &self.pending_images,
                );
            }
        }
        let pred = self
            .model
            .run(
                &batch.aa_distr,
                self.inference_steps.max(1),
                1.0,
                self.valid_seed,
            )
            .slice_length(batch.chain_length);
        let losses = compute_basic_loss(
            &pred,
            &batch.target_angles,
            &batch.target_selfdistance,
            &batch.length_mask,
            &self.loss_config,
        );
        let structure_metrics =
            evaluate_batch(&pred, &batch.target_angles, &batch.aa_distr, &self.loss_config);
        InferenceStepOutput {
            geodesic_loss: losses.geodesic_loss.mean(),
            distogram_loss: losses.distogram_loss.mean(),
            clash_loss: losses.clash_loss.mean(),
            structure_metrics,
        }
    }
}

pub fn run_training(config: TrainConfig, device: Device) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(config.seed);
    let tb = TensorboardLogger::new(&config.log_dir)?;
    let step_counter = tb.step_counter();
    let pending_images = tb.pending_images();

    let (train, valid) =
        load_train_test_split(config.data_folder.clone(), ClusterLevel::CATH, 0.9, &mut rng)?;
    let train_len = train.len();
    let train_loader = train_batch_loader(
        train,
        config.seed,
        config.batch_size,
        config.chain_length,
        config.cfg_dropout_prob,
        device.clone(),
    );
    let valid_len = valid.len().min(config.max_valid_items);
    let valid = PartialDataset::new(Arc::new(valid), 0, valid_len);
    let viz_batcher = InferenceBatcher::new(config.chain_length);
    let viz_samples: Vec<InferenceBatch> = (0..valid_len.min(VIZ_SAMPLES_PER_EPOCH))
        .filter_map(|i| valid.get(i).ok())
        .map(|item| viz_batcher.batch(vec![item], &device))
        .collect();
    let valid_loader =
        inference_batch_loader(valid, config.batch_size, config.chain_length, device.clone());

    let model_device = if device.is_autodiff() {
        device.clone()
    } else {
        device.clone().autodiff()
    };
    let model = create_model(&model_device);
    let learner_model = WrapnfoldLearnerModel::new(
        model,
        config.loss_config.clone(),
        config.inference_steps,
        config.seed.wrapping_add(1_000_003),
        step_counter,
        config.log_dir.clone(),
        pending_images,
        viz_samples,
    );
    let optim = AdamWConfig::new()
        .with_grad_clipping(
            (config.grad_clip_norm > 0.0)
                .then_some(GradientClippingConfig::Norm(config.grad_clip_norm)),
        )
        .init();

    // Burn's gradient accumulation sums gradients instead of averaging, so scale LR by 1/accum.
    let accum = config.grad_accumulation.max(1);
    let effective_batch = (config.batch_size * accum).max(1);
    let scaled_lr = config.learning_rate / accum as f64;
    let scaled_min_lr = config.min_lr / accum as f64;
    let steps_per_epoch = train_len.div_ceil(effective_batch).max(1);
    let total_steps = (steps_per_epoch * config.epochs.max(1)).max(1);
    let warmup_steps = config.warmup_steps.min(total_steps.saturating_sub(1));
    let lr_scheduler = if warmup_steps > 0 {
        let decay_steps = (total_steps - warmup_steps).max(1);
        SequentialLrSchedulerConfig::new(
            vec![
                LrSchedulerConfig::Linear(LinearLrSchedulerConfig::new(
                    scaled_lr * 0.01,
                    scaled_lr,
                    warmup_steps,
                )),
                LrSchedulerConfig::Cosine(
                    CosineAnnealingLrSchedulerConfig::new(scaled_lr, decay_steps)
                        .with_min_lr(scaled_min_lr),
                ),
            ],
            vec![warmup_steps],
        )
        .init()
        .map_err(|e| anyhow::anyhow!("Failed to initialize LR scheduler: {e}"))?
    } else {
        CosineAnnealingLrSchedulerConfig::new(scaled_lr, total_steps)
            .with_min_lr(scaled_min_lr)
            .init()
            .map_err(|e| anyhow::anyhow!("Failed to initialize LR scheduler: {e}"))?
    };

    let checkpointing = ComposedCheckpointingStrategy::builder()
        .add(KeepLastNCheckpoints::new(2))
        .add(MetricCheckpointingStrategy::new(
            &GeodesicLossMetric::new(),
            Aggregate::Mean,
            Direction::Lowest,
            Split::Valid,
        ))
        .build();

    let mut training = SupervisedTraining::new(&config.checkpoint_dir, train_loader, valid_loader)
        .with_application_logger(None)
        .with_metric_logger(tb)
        .with_default_checkpointers()
        .with_checkpointing_strategy(checkpointing)
        .metric_train_numeric(TotalLossMetric::new())
        .metric_train_numeric(LearningRateMetric::new())
        .metric_train_numeric(VelocityMseLossMetric::new())
        .metric_train_numeric(GeodesicLossMetric::new())
        .metric_train_numeric(DistogramLossMetric::new())
        .metric_train_numeric(ClashLossMetric::new())
        .metric_valid_numeric(GeodesicLossMetric::new())
        .metric_valid_numeric(DistogramLossMetric::new())
        .metric_valid_numeric(ClashLossMetric::new())
        .metric_valid_numeric(CaRmsdMetric::new())
        .metric_valid_numeric(BackboneRmsdMetric::new())
        .metric_valid_numeric(TmScoreMetric::new())
        .metric_valid_numeric(LddtMetric::new())
        .metric_valid_numeric(AngularMaeMetric::new())
        .metric_valid_numeric(AngularRmseMetric::new())
        .metric_valid_numeric(ClashRateMetric::new())
        .metric_valid_numeric(RamaFavoredMetric::new())
        .metric_valid_numeric(RamaAllowedMetric::new())
        .metric_valid_numeric(RamaOutlierMetric::new())
        .metric_valid_numeric(RamaZMetric::new())
        .num_epochs(config.epochs);

    #[cfg(feature = "cuda")]
    {
        let cuda_metric = burn::train::metric::CudaMetric::new();
        training = training
            .metric_train(cuda_metric.clone())
            .metric_valid(cuda_metric);
    }

    if config.grad_accumulation > 1 {
        training = training.grads_accumulation(config.grad_accumulation);
    }

    if let Some(epoch) = config.resume {
        training = training.checkpoint(epoch);
    }

    let learner = Learner::new(learner_model, optim, lr_scheduler);
    let _result = training.launch(learner);
    Ok(())
}

fn evaluate_batch(
    pred: &wrapnfold_model::proteinchains::DihedralAngleChain,
    target: &wrapnfold_model::proteinchains::DihedralAngleChain,
    aa: &wrapnfold_model::proteinchains::AminoAcidDistribution,
    loss_cfg: &LossConfig,
) -> StructureMetrics {
    let [batch_size, seq_len, _] = target.angles.dims();
    let pred_vals: Vec<f32> = pred.angles.to_data().try_to_vec().unwrap_or_default();
    let target_vals: Vec<f32> = target.angles.to_data().try_to_vec().unwrap_or_default();
    let aa_probs: Vec<f32> = aa.probabilities.to_data().try_to_vec().unwrap_or_default();

    let pred_coords_vec: Vec<f32> =
        ChainBackboneCoordinates::from_torsion_angled_chain(pred.clone())
            .coordinates
            .to_data()
            .try_to_vec()
            .unwrap_or_default();
    let target_coords_vec: Vec<f32> =
        ChainBackboneCoordinates::from_torsion_angled_chain(target.clone())
            .coordinates
            .to_data()
            .try_to_vec()
            .unwrap_or_default();

    let mut acc = StructureMetrics {
        ca_rmsd: 0.0,
        backbone_rmsd: 0.0,
        tm_score: 0.0,
        lddt: 0.0,
        angular_mae_deg: 0.0,
        angular_rmse_deg: 0.0,
        clash_rate: 0.0,
        ramachandran: RamaStats {
            favored_pct: 0.0,
            allowed_pct: 0.0,
            outlier_pct: 0.0,
            total: 0,
            rama_z: 0.0,
        },
    };
    let mut count = 0usize;

    let target_lengths: Vec<usize> = target
        .lengths
        .to_data()
        .iter::<i64>()
        .map(|v| v.max(0) as usize)
        .collect();

    for b in 0..batch_size {
        let valid_len = target_lengths.get(b).copied().unwrap_or(0).min(seq_len);
        if valid_len == 0 {
            continue;
        }
        let ang_base = b * seq_len * 2;
        let aa_base = b * seq_len * 20;
        let coord_base = b * seq_len * 3 * 3;

        let pred_angles: Vec<(f32, f32)> = (0..valid_len)
            .map(|i| (pred_vals[ang_base + i * 2], pred_vals[ang_base + i * 2 + 1]))
            .collect();
        let target_angles: Vec<(f32, f32)> = (0..valid_len)
            .map(|i| (target_vals[ang_base + i * 2], target_vals[ang_base + i * 2 + 1]))
            .collect();
        let amino_acids: Vec<AminoAcid> = (0..valid_len)
            .map(|i| {
                let start = aa_base + i * 20;
                let slice = &aa_probs[start..start + 20];
                let (max_idx, &max_val) = slice
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .unwrap_or((20, &0.0));
                if max_val > 0.0 {
                    AminoAcid::from_index(max_idx)
                } else {
                    AminoAcid::Unknown
                }
            })
            .collect();

        let n_atoms = valid_len * 3;
        let pred_backbone: Vec<[f32; 3]> = (0..n_atoms)
            .map(|i| {
                let idx = coord_base + i * 3;
                [
                    pred_coords_vec[idx],
                    pred_coords_vec[idx + 1],
                    pred_coords_vec[idx + 2],
                ]
            })
            .collect();
        let target_backbone: Vec<[f32; 3]> = (0..n_atoms)
            .map(|i| {
                let idx = coord_base + i * 3;
                [
                    target_coords_vec[idx],
                    target_coords_vec[idx + 1],
                    target_coords_vec[idx + 2],
                ]
            })
            .collect();

        let m = evaluate_structure(
            &pred_angles,
            &target_angles,
            &pred_backbone,
            &target_backbone,
            &amino_acids,
            loss_cfg.clash_threshold,
        );
        acc.ca_rmsd += m.ca_rmsd;
        acc.backbone_rmsd += m.backbone_rmsd;
        acc.tm_score += m.tm_score;
        acc.lddt += m.lddt;
        acc.angular_mae_deg += m.angular_mae_deg;
        acc.angular_rmse_deg += m.angular_rmse_deg;
        acc.clash_rate += m.clash_rate;
        acc.ramachandran.favored_pct += m.ramachandran.favored_pct;
        acc.ramachandran.allowed_pct += m.ramachandran.allowed_pct;
        acc.ramachandran.outlier_pct += m.ramachandran.outlier_pct;
        acc.ramachandran.total += m.ramachandran.total;
        acc.ramachandran.rama_z += m.ramachandran.rama_z;
        count += 1;
    }

    if count > 0 {
        let inv = 1.0 / count as f32;
        acc.ca_rmsd *= inv;
        acc.backbone_rmsd *= inv;
        acc.tm_score *= inv;
        acc.lddt *= inv;
        acc.angular_mae_deg *= inv;
        acc.angular_rmse_deg *= inv;
        acc.clash_rate *= inv;
        acc.ramachandran.favored_pct *= inv;
        acc.ramachandran.allowed_pct *= inv;
        acc.ramachandran.outlier_pct *= inv;
        acc.ramachandran.rama_z *= inv;
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn capture_validation_viz(
    pred: &DihedralAngleChain,
    target: &DihedralAngleChain,
    aa: &wrapnfold_model::proteinchains::AminoAcidDistribution,
    start_idx: usize,
    take: usize,
    step: usize,
    log_dir: &std::path::Path,
    pending_images: &Arc<Mutex<Vec<PendingImage>>>,
) {
    let [batch_size, seq_len, _] = target.angles.dims();
    let count = take.min(batch_size);
    if count == 0 {
        return;
    }

    let pred_coords_vec: Vec<f32> =
        ChainBackboneCoordinates::from_torsion_angled_chain(pred.clone())
            .coordinates
            .to_data()
            .try_to_vec()
            .unwrap_or_default();
    let target_coords_vec: Vec<f32> =
        ChainBackboneCoordinates::from_torsion_angled_chain(target.clone())
            .coordinates
            .to_data()
            .try_to_vec()
            .unwrap_or_default();
    let lengths: Vec<usize> = target
        .lengths
        .to_data()
        .iter::<i64>()
        .map(|v| v.max(0) as usize)
        .collect();

    let pred_pdbs = pred.to_pdb_strings(Some(aa), 'A');
    let target_pdbs = target.to_pdb_strings(Some(aa), 'A');
    let pdb_dir = log_dir.join("pdbs");
    let _ = std::fs::create_dir_all(&pdb_dir);

    let mut queue = pending_images.lock().ok();
    for b in 0..count {
        let sample_idx = start_idx + b;
        let valid_len = lengths.get(b).copied().unwrap_or(0).min(seq_len);
        if valid_len == 0 {
            continue;
        }
        let coord_base = b * seq_len * 3 * 3;
        let pred_ca: Vec<[f32; 3]> = (0..valid_len)
            .map(|i| {
                let idx = coord_base + (i * 3 + 1) * 3;
                [
                    pred_coords_vec[idx],
                    pred_coords_vec[idx + 1],
                    pred_coords_vec[idx + 2],
                ]
            })
            .collect();
        let target_ca: Vec<[f32; 3]> = (0..valid_len)
            .map(|i| {
                let idx = coord_base + (i * 3 + 1) * 3;
                [
                    target_coords_vec[idx],
                    target_coords_vec[idx + 1],
                    target_coords_vec[idx + 2],
                ]
            })
            .collect();

        if let Ok(img) = render_backbone_overlay_png(&pred_ca, &target_ca)
            && let Some(ref mut pending) = queue
        {
            pending.push(PendingImage {
                tag: format!("valid/structure_overlay_{sample_idx}"),
                width: img.width as i32,
                height: img.height as i32,
                png_bytes: img.png_bytes,
            });
        }

        if let Some(pdb) = pred_pdbs.get(b) {
            let _ = std::fs::write(
                pdb_dir.join(format!("step_{step}_sample_{sample_idx}_pred.pdb")),
                pdb,
            );
        }
        if let Some(pdb) = target_pdbs.get(b) {
            let _ = std::fs::write(
                pdb_dir.join(format!("step_{step}_sample_{sample_idx}_target.pdb")),
                pdb,
            );
        }
    }
}
