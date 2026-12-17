use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use burn::tensor::ElementConversion;
use burn::tensor::backend::Backend;
use depixy_data::{
    ClipBatchData, ClipCacheIndex, DataLoaderConfig, VideoIndex, build_fixed_cached_val_batches,
    build_fixed_synthetic_val_batches, build_fixed_val_batches, resolve_dataset_dir,
};
use depixy_model::{
    DepixyLossConfig, DepixyMetrics, DepixyNet, compute_depixy_loss, compute_depixy_metrics,
};
use tensorboard_logger::{TensorBoardLogger, build_depixy_comparison_grid};

use crate::checkpoint::{ResumeTarget, load_model_for_validation};
use crate::trainer::{
    ValidationSummary, clip_batch_to_tensors, mask_5d_to_frames, tensor_5d_to_rgb_frames,
};

#[derive(Debug, Clone)]
pub struct ValidateConfig {
    pub data_dir: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub amp_f16: bool,
    pub checkpoint_dir: PathBuf,
    pub checkpoint: String,
    pub tb_dir: Option<PathBuf>,
    pub num_batches: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub image_size: usize,
    pub seed: u64,
    pub loss_config: DepixyLossConfig,
    /// Strictly internal toggle for unit/integration tests without real video files.
    pub use_synthetic_for_test: bool,
}

impl Default for ValidateConfig {
    fn default() -> Self {
        Self {
            data_dir: None,
            cache_dir: None,
            amp_f16: false,
            checkpoint_dir: PathBuf::from("out/checkpoints/default"),
            checkpoint: "latest".to_string(),
            tb_dir: None,
            num_batches: 4,
            batch_size: 2,
            seq_len: 5,
            image_size: 256,
            seed: 42,
            loss_config: DepixyLossConfig::default(),
            use_synthetic_for_test: false,
        }
    }
}

/// Evaluate `model` across one or more `ClipBatchData` batches and aggregate metrics.
pub fn evaluate_batches<B: Backend>(
    model: &DepixyNet<B>,
    batches: &[ClipBatchData],
    loss_cfg: &DepixyLossConfig,
    checkpoint_step: Option<usize>,
    device: &B::Device,
) -> Result<ValidationSummary> {
    if batches.is_empty() {
        bail!("evaluate_batches requires at least one batch");
    }

    let n = batches.len() as f64;
    let nf = batches.len() as f32;
    let mut sum_loss = 0.0f64;
    let mut sum_psnr_pred = 0.0f32;
    let mut sum_psnr_in = 0.0f32;
    let mut sum_psnr_unmasked = 0.0f32;
    let mut sum_psnr_unmasked_in = 0.0f32;
    let mut sum_l1_pred = 0.0f32;
    let mut sum_l1_in = 0.0f32;
    let mut sum_tce = 0.0f32;
    let mut sum_flicker = 0.0f32;

    for batch in batches {
        let (inputs, targets, masks) = clip_batch_to_tensors::<B>(batch, device);
        let out = model.forward(inputs.clone(), masks.clone());
        let loss = compute_depixy_loss(&out.raw_reconstructed, &targets, &masks, loss_cfg);
        let loss_val: f32 = loss.total.into_scalar().elem();
        let m = compute_depixy_metrics(&out.reconstructed, &inputs, &targets, &masks);

        sum_loss += f64::from(loss_val);
        sum_psnr_pred += m.psnr_masked_pred;
        sum_psnr_in += m.psnr_masked_input;
        sum_psnr_unmasked += m.psnr_unmasked_pred;
        sum_psnr_unmasked_in += m.psnr_unmasked_vs_input;
        sum_l1_pred += m.l1_masked_pred;
        sum_l1_in += m.l1_masked_input;
        sum_tce += m.temporal_consistency_error;
        sum_flicker += m.temporal_flicker_ratio;
    }

    let psnr_masked_pred = sum_psnr_pred / nf;
    let psnr_masked_input = sum_psnr_in / nf;
    let avg_metrics = DepixyMetrics {
        psnr_masked_pred,
        psnr_masked_input,
        psnr_masked_gain: psnr_masked_pred - psnr_masked_input,
        psnr_unmasked_pred: sum_psnr_unmasked / nf,
        psnr_unmasked_vs_input: sum_psnr_unmasked_in / nf,
        l1_masked_pred: sum_l1_pred / nf,
        l1_masked_input: sum_l1_in / nf,
        temporal_consistency_error: sum_tce / nf,
        temporal_flicker_ratio: sum_flicker / nf,
    };

    Ok(ValidationSummary::from_metrics(
        checkpoint_step,
        batches.len(),
        sum_loss / n,
        &avg_metrics,
    ))
}

/// Run the `validate` evaluation flow from a saved checkpoint.
pub fn run_validation<B: Backend>(
    cfg: &ValidateConfig,
    device: &B::Device,
) -> Result<ValidationSummary> {
    if cfg.num_batches == 0 || cfg.batch_size == 0 || cfg.seq_len == 0 || cfg.image_size == 0 {
        bail!("num_batches, batch_size, seq_len, and image_size must all be > 0");
    }
    if !cfg.image_size.is_multiple_of(8) {
        bail!("image_size ({}) must be divisible by 8", cfg.image_size);
    }

    let target = ResumeTarget::parse(&cfg.checkpoint)?;
    let (loaded_model, meta) = load_model_for_validation::<B>(&cfg.checkpoint_dir, target, device)?;
    let model = loaded_model.with_amp_f16(cfg.amp_f16);

    let mut loader_cfg = DataLoaderConfig {
        batch_size: cfg.batch_size,
        seq_len: cfg.seq_len,
        height: cfg.image_size,
        width: cfg.image_size,
        num_workers: 1,
        prefetch_capacity: 2,
        seed: cfg.seed,
        ..DataLoaderConfig::default()
    };
    loader_cfg.augment.target_width = cfg.image_size as u32;
    loader_cfg.augment.target_height = cfg.image_size as u32;

    let batches = if cfg.use_synthetic_for_test {
        build_fixed_synthetic_val_batches(&loader_cfg, cfg.num_batches, cfg.seed)?
    } else if let Some(cache_dir) = &cfg.cache_dir {
        let cache_idx = ClipCacheIndex::scan(cache_dir)?;
        let pool = if !cache_idx.val_clips.is_empty() {
            cache_idx.val_clips
        } else {
            cache_idx.train_clips
        };
        build_fixed_cached_val_batches(&pool, &loader_cfg, cfg.num_batches, cfg.seed)?
    } else {
        let dataset_dir = resolve_dataset_dir(cfg.data_dir.as_deref())
            .context("failed to resolve real video dataset directory for validation")?;
        let index = VideoIndex::scan(&dataset_dir, cfg.seed)?;
        build_fixed_val_batches(&index, &loader_cfg, cfg.num_batches, cfg.seed)?
    };

    let summary = evaluate_batches(&model, &batches, &cfg.loss_config, Some(meta.step), device)?;
    summary.write_to_dir(&cfg.checkpoint_dir)?;

    if let Some(tb_dir) = &cfg.tb_dir {
        let mut tb_logger = TensorBoardLogger::new(tb_dir)?;
        let step = meta.step as u64;
        tb_logger.log_scalar("validate/loss_total", summary.loss_total, step);
        tb_logger.log_scalar(
            "validate/psnr_masked_input",
            f64::from(summary.psnr_masked_input),
            step,
        );
        tb_logger.log_scalar(
            "validate/psnr_masked_pred",
            f64::from(summary.psnr_masked_pred),
            step,
        );
        tb_logger.log_scalar(
            "validate/psnr_unmasked_pred",
            f64::from(summary.psnr_unmasked_pred),
            step,
        );
        tb_logger.log_scalar(
            "validate/temporal_consistency_error",
            f64::from(summary.temporal_consistency_error),
            step,
        );

        let (inputs, targets, masks) = clip_batch_to_tensors::<B>(&batches[0], device);
        let out = model.forward(inputs.clone(), masks.clone());
        let in_imgs = tensor_5d_to_rgb_frames(&inputs, 0)?;
        let tgt_imgs = tensor_5d_to_rgb_frames(&targets, 0)?;
        let pred_imgs = tensor_5d_to_rgb_frames(&out.reconstructed, 0)?;
        let mask_frames = mask_5d_to_frames(&masks, 0)?;
        let grid =
            build_depixy_comparison_grid(&in_imgs, &tgt_imgs, &pred_imgs, Some(&mask_frames));
        tb_logger.log_rgb_image("validate/depixy_sample", &grid, step)?;
        tb_logger.flush_checked()?;
    }

    println!(
        "checkpoint_step={} num_batches={} loss_total={:.4} psnr_masked_input={:.2} psnr_masked_pred={:.2} psnr_unmasked_pred={:.2} temporal_consistency_error={:.4}",
        meta.step,
        summary.num_batches,
        summary.loss_total,
        summary.psnr_masked_input,
        summary.psnr_masked_pred,
        summary.psnr_unmasked_pred,
        summary.temporal_consistency_error
    );

    Ok(summary)
}

/// Evaluate multi-frame `[B, T, 3, H, W]` temporal consistency metrics on a batch.
pub fn check_temporal_consistency<B: Backend>(
    model: &DepixyNet<B>,
    batch: &ClipBatchData,
    device: &B::Device,
) -> DepixyMetrics {
    let (inputs, targets, masks) = clip_batch_to_tensors::<B>(batch, device);
    let out = model.forward(inputs.clone(), masks.clone());
    compute_depixy_metrics(&out.reconstructed, &inputs, &targets, &masks)
}

/// Verify net loss reduction between the initial window and final window of recorded losses.
pub fn assert_loss_decreased(step_losses: &[(usize, f64)]) -> Result<(f64, f64)> {
    if step_losses.len() < 4 {
        bail!(
            "need at least 4 recorded steps to check loss progression, got {}",
            step_losses.len()
        );
    }
    let window = (step_losses.len() / 4).max(2).min(step_losses.len() / 2);
    let initial_mean: f64 =
        step_losses[..window].iter().map(|(_, l)| *l).sum::<f64>() / (window as f64);
    let final_mean: f64 = step_losses[step_losses.len() - window..]
        .iter()
        .map(|(_, l)| *l)
        .sum::<f64>()
        / (window as f64);

    if !final_mean.is_finite() || !initial_mean.is_finite() || final_mean >= initial_mean {
        bail!(
            "expected final window mean loss ({final_mean:.5}) < initial window mean loss ({initial_mean:.5})"
        );
    }
    Ok((initial_mean, final_mean))
}
