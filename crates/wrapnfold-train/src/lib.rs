//! Training, evaluation, and TensorBoard logging for `wrapnfold`.

use std::path::PathBuf;

use anyhow::Result;
use burn::{
    optim::{AdamWConfig, GradientsParams},
    tensor::{Bool, Device, Tensor, TensorData},
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use wrapnfold_dataload::{ClusterLevel, load_train_test_split, train_batch_loader};
use wrapnfold_model::{
    config::{LossConfig, WrapnfoldModelConfig},
    domain::AminoAcid,
    loss::compute_loss,
    metrics::{StructureMetrics, evaluate_structure},
    model::WrapnfoldModel,
    proteinchains::ChainBackboneCoordinates,
};

pub mod logger;

use logger::TensorboardLogger;

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub data_folder: PathBuf,
    pub log_dir: PathBuf,
    pub seed: u64,
    pub batch_size: usize,
    pub chain_length: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub log_every: usize,
    pub model_config: WrapnfoldModelConfig,
    pub loss_config: LossConfig,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            data_folder: PathBuf::from("data/cath-dataset-nonredundant-S40"),
            log_dir: PathBuf::from("out/tensorboard-logs"),
            seed: 42,
            batch_size: 4,
            chain_length: 128,
            epochs: 10,
            learning_rate: 3e-4,
            log_every: 10,
            model_config: WrapnfoldModelConfig::default(),
            loss_config: LossConfig::default(),
        }
    }
}

pub fn sample_cfg_drop_mask(
    batch_size: usize,
    prob: f64,
    rng: &mut StdRng,
    device: &Device,
) -> Tensor<1, Bool> {
    let flags: Vec<bool> = (0..batch_size).map(|_| rng.random::<f64>() < prob).collect();
    Tensor::<1, Bool>::from_data(TensorData::new(flags, [batch_size]), device)
}

pub fn run_training(config: TrainConfig, device: Device) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut model = WrapnfoldModel::new(&config.model_config, &device);
    let mut optim = AdamWConfig::new().init();
    let mut tb = TensorboardLogger::new(&config.log_dir)?;

    let (train, valid) =
        load_train_test_split(config.data_folder.clone(), ClusterLevel::CATH, 0.8, &mut rng)?;
    let train_loader = train_batch_loader(
        train,
        config.seed,
        config.batch_size,
        config.chain_length,
        device.clone(),
    );
    let valid_loader = train_batch_loader(
        valid,
        config.seed + 1,
        config.batch_size,
        config.chain_length,
        device.clone(),
    );

    let mut step = 0usize;
    for _epoch in 0..config.epochs {
        for batch in train_loader.iter() {
            let batch = batch?;
            if batch.batch_size == 0 {
                continue;
            }
            step += 1;
            tb.set_step(step);

            let aa = if config.model_config.cfg_dropout_prob > 0.0 {
                let drop_mask = sample_cfg_drop_mask(
                    batch.batch_size,
                    config.model_config.cfg_dropout_prob,
                    &mut rng,
                    &device,
                );
                batch.aa_distr.apply_cfg_dropout(&drop_mask)
            } else {
                batch.aa_distr.clone()
            };

            let pred = model.step(
                batch.x_t,
                batch.x_k_pred,
                &aa,
                batch.t,
                batch.k.int(),
                Some(&batch.length_mask),
            );
            let losses = compute_loss(
                &pred,
                &batch.x_angles,
                &batch.x_selfdistances,
                &batch.length_mask,
                &config.loss_config,
            );
            let loss = losses.total_loss.clone().mean();
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(config.learning_rate, model, grads);

            if step.is_multiple_of(config.log_every) {
                tb.log_scalar("train/total_loss", loss.into_scalar::<f32>())?;
                tb.log_scalar(
                    "train/geodesic_loss",
                    losses.geodesic_loss.mean().into_scalar::<f32>(),
                )?;
                tb.log_scalar(
                    "train/distogram_loss",
                    losses.distogram_loss.mean().into_scalar::<f32>(),
                )?;
                tb.log_scalar(
                    "train/clash_loss",
                    losses.clash_loss.mean().into_scalar::<f32>(),
                )?;
            }
        }

        if let Some(Ok(batch)) = valid_loader.iter().next()
            && batch.batch_size > 0
        {
            let pred = model.step(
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
                &config.loss_config,
            );
            tb.log_scalar(
                "valid/total_loss",
                losses.total_loss.mean().into_scalar::<f32>(),
            )?;
            let metrics = evaluate_first_sample(&pred, &batch.x_angles, &batch.aa_distr, &config.loss_config);
            tb.log_structure_metrics("valid", &metrics)?;
        }

        tb.flush()?;
    }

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
        .map(|i| [pred_coords_vec[i * 3], pred_coords_vec[i * 3 + 1], pred_coords_vec[i * 3 + 2]])
        .collect();
    let target_backbone: Vec<[f32; 3]> = (0..n_atoms)
        .map(|i| [target_coords_vec[i * 3], target_coords_vec[i * 3 + 1], target_coords_vec[i * 3 + 2]])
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
