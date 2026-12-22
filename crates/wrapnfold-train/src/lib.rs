//! Training, evaluation, and TensorBoard logging for `wrapnfold`.

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::Result;
use burn::{
    module::Module,
    optim::{
        AdamWConfig, GradientsParams, ModuleOptimizer,
        lr_scheduler::module_lr_scheduler::ModuleLearningRate,
    },
    tensor::Device,
    train::{
        InferenceStep, Learner, SupervisedTraining, TrainOutput, TrainStep,
        checkpoint::{ComposedCheckpointingStrategy, KeepLastNCheckpoints, MetricCheckpointingStrategy},
        metric::store::{Aggregate, Direction, Split},
    },
};
use rand::{SeedableRng, rngs::StdRng};
use wrapnfold_dataload::{
    ClusterLevel, inference_batch_loader, load_train_test_split, train_batch_loader,
};
use wrapnfold_model::{
    config::{LossConfig, WrapnfoldModelConfig},
    domain::AminoAcid,
    items::{InferenceBatch, TrainBatch},
    loss::compute_loss,
    metrics::{StructureMetrics, evaluate_structure},
    model::WrapnfoldModel,
    proteinchains::ChainBackboneCoordinates,
};

pub mod logger;
pub mod metrics;

use logger::TensorboardLogger;
use metrics::{
    BackboneRmsdMetric, CaRmsdMetric, ClashLossMetric, ClashRateMetric, DihedralMaeMetric,
    DihedralRmseMetric, DistogramLossMetric, GeodesicLossMetric, InferenceStepOutput, LddtMetric,
    RamaAllowedMetric, RamaFavoredMetric, RamaOutlierMetric, RamaZMetric, TmScoreMetric,
    TotalLossMetric, TrainStepOutput,
};

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub data_folder: PathBuf,
    pub checkpoint_dir: PathBuf,
    pub log_dir: PathBuf,
    pub seed: u64,
    pub batch_size: usize,
    pub max_chain_length: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub cfg_dropout_prob: f64,
    pub inference_steps: usize,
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
            max_chain_length: 512,
            epochs: 1000,
            learning_rate: 3e-4,
            cfg_dropout_prob: 0.1,
            inference_steps: 4,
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
    step_counter: Arc<AtomicUsize>,
}

impl WrapnfoldLearnerModel {
    pub fn new(
        model: WrapnfoldModel,
        loss_config: LossConfig,
        inference_steps: usize,
        step_counter: Arc<AtomicUsize>,
    ) -> Self {
        step_counter.store(model.train_step(), Ordering::Relaxed);
        Self {
            model,
            loss_config,
            inference_steps,
            step_counter,
        }
    }
}

impl TrainStep for WrapnfoldLearnerModel {
    type Input = TrainBatch;
    type Output = TrainStepOutput;

    fn step(&self, batch: Self::Input) -> TrainOutput<Self::Output> {
        let pred = self.model.step(
            batch.x_t,
            batch.x_k_pred,
            &batch.aa_distr,
            batch.t,
            batch.k.int(),
            Some(&batch.length_mask),
        );
        let losses = compute_loss(
            &pred,
            &batch.x_angles,
            &batch.x_selfdistances,
            &batch.length_mask,
            &self.loss_config,
        );
        let total_loss = losses.total_loss.mean();
        let grads = total_loss.backward();
        let output = TrainStepOutput {
            total_loss,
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
        let pred = self
            .model
            .run(&batch.aa_distr, self.inference_steps.max(1), 1.0)
            .slice_length(batch.chain_length);
        let losses = compute_loss(
            &pred,
            &batch.x_angles,
            &batch.x_selfdistances,
            &batch.length_mask,
            &self.loss_config,
        );
        let structure_metrics =
            evaluate_first_sample(&pred, &batch.x_angles, &batch.aa_distr, &self.loss_config);
        InferenceStepOutput {
            total_loss: losses.total_loss.mean(),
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

    let model_device = if device.is_autodiff() {
        device.clone()
    } else {
        device.clone().autodiff()
    };
    let model = WrapnfoldModel::new(&config.model_config, &model_device);
    let learner_model = WrapnfoldLearnerModel::new(
        model,
        config.loss_config.clone(),
        config.inference_steps,
        step_counter,
    );
    let optim = AdamWConfig::new().init();

    let (train, valid) =
        load_train_test_split(config.data_folder.clone(), ClusterLevel::CATH, 0.8, &mut rng)?;
    let train_loader = train_batch_loader(
        train,
        config.seed,
        config.batch_size,
        config.max_chain_length,
        config.cfg_dropout_prob,
        device.clone(),
    );
    let valid_loader =
        inference_batch_loader(valid, config.batch_size, config.max_chain_length, device);

    let checkpointing = ComposedCheckpointingStrategy::builder()
        .add(KeepLastNCheckpoints::new(2))
        .add(MetricCheckpointingStrategy::new(
            &TotalLossMetric::new(),
            Aggregate::Mean,
            Direction::Lowest,
            Split::Valid,
        ))
        .build();

    let mut training = SupervisedTraining::new(&config.checkpoint_dir, train_loader, valid_loader)
        .with_metric_logger(tb)
        .with_default_checkpointers()
        .with_checkpointing_strategy(checkpointing)
        .metric_train_numeric(TotalLossMetric::new())
        .metric_train_numeric(GeodesicLossMetric::new())
        .metric_train_numeric(DistogramLossMetric::new())
        .metric_train_numeric(ClashLossMetric::new())
        .metric_valid_numeric(TotalLossMetric::new())
        .metric_valid_numeric(GeodesicLossMetric::new())
        .metric_valid_numeric(DistogramLossMetric::new())
        .metric_valid_numeric(ClashLossMetric::new())
        .metric_valid_numeric(CaRmsdMetric::new())
        .metric_valid_numeric(BackboneRmsdMetric::new())
        .metric_valid_numeric(TmScoreMetric::new())
        .metric_valid_numeric(LddtMetric::new())
        .metric_valid_numeric(DihedralMaeMetric::new())
        .metric_valid_numeric(DihedralRmseMetric::new())
        .metric_valid_numeric(ClashRateMetric::new())
        .metric_valid_numeric(RamaFavoredMetric::new())
        .metric_valid_numeric(RamaAllowedMetric::new())
        .metric_valid_numeric(RamaOutlierMetric::new())
        .metric_valid_numeric(RamaZMetric::new())
        .num_epochs(config.epochs);

    if let Some(epoch) = config.resume {
        training = training.checkpoint(epoch);
    }

    let learner = Learner::new(learner_model, optim, config.learning_rate);
    let _result = training.launch(learner);
    Ok(())
}

fn evaluate_first_sample(
    pred: &wrapnfold_model::proteinchains::DihedralAngleChain,
    target: &wrapnfold_model::proteinchains::DihedralAngleChain,
    aa: &wrapnfold_model::proteinchains::AminoAcidDistribution,
    loss_cfg: &LossConfig,
) -> StructureMetrics {
    let valid_len = target.lengths.first().copied().unwrap_or(0);
    let pred_vals: Vec<f32> = pred.angles.to_data().try_to_vec().unwrap_or_default();
    let target_vals: Vec<f32> = target.angles.to_data().try_to_vec().unwrap_or_default();
    let aa_probs: Vec<f32> = aa.probabilities.to_data().try_to_vec().unwrap_or_default();

    let pred_angles: Vec<(f32, f32)> = (0..valid_len)
        .map(|i| (pred_vals[i * 2], pred_vals[i * 2 + 1]))
        .collect();
    let target_angles: Vec<(f32, f32)> = (0..valid_len)
        .map(|i| (target_vals[i * 2], target_vals[i * 2 + 1]))
        .collect();
    let amino_acids: Vec<AminoAcid> = (0..valid_len)
        .map(|i| {
            let slice = &aa_probs[i * 20..(i + 1) * 20];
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

    let pred_coords_vec: Vec<f32> =
        ChainBackboneCoordinates::from_torsion_angled_chain(pred.slice_length(valid_len))
            .coordinates
            .to_data()
            .try_to_vec()
            .unwrap_or_default();
    let target_coords_vec: Vec<f32> =
        ChainBackboneCoordinates::from_torsion_angled_chain(target.slice_length(valid_len))
            .coordinates
            .to_data()
            .try_to_vec()
            .unwrap_or_default();

    let n_atoms = valid_len * 3;
    let pred_backbone: Vec<[f32; 3]> = (0..n_atoms)
        .map(|i| {
            [
                pred_coords_vec[i * 3],
                pred_coords_vec[i * 3 + 1],
                pred_coords_vec[i * 3 + 2],
            ]
        })
        .collect();
    let target_backbone: Vec<[f32; 3]> = (0..n_atoms)
        .map(|i| {
            [
                target_coords_vec[i * 3],
                target_coords_vec[i * 3 + 1],
                target_coords_vec[i * 3 + 2],
            ]
        })
        .collect();

    evaluate_structure(
        &pred_angles,
        &target_angles,
        &pred_backbone,
        &target_backbone,
        &amino_acids,
        loss_cfg.clash_threshold,
    )
}
