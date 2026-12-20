use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::{AutodiffModule, Module, ModuleVisitor, Param};
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{ElementConversion, Tensor, TensorData};
use chrono::Utc;
use depixy_data::{
    ClipBatchData, ClipBatchLoader, ClipCacheIndex, DataLoaderConfig, VideoIndex,
    build_fixed_cached_val_batches, build_fixed_synthetic_val_batches, build_fixed_val_batches,
    resolve_dataset_dir,
};
use depixy_model::{
    DepixyLossConfig, DepixyMetrics, DepixyModelConfig, DepixyNet, PatchDiscriminator,
    compute_depixy_loss, compute_depixy_metrics, compute_discriminator_lsgan_loss,
    compute_feature_matching_loss, compute_generator_lsgan_loss,
};
use serde::{Deserialize, Serialize};
use tensorboard_logger::{RgbImage, TensorBoardLogger, build_depixy_comparison_grid};

use crate::checkpoint::{
    ResumeTarget, load_checkpoint, load_model_from_path, save_best_model, save_checkpoint,
};

const MAX_RECORDED_LOSS_HISTORY: usize = 10_000;
const AMP_INIT_LOSS_SCALE: f32 = 32768.0;
const AMP_MAX_LOSS_SCALE: f32 = 65536.0;
const AMP_MIN_LOSS_SCALE: f32 = 1.0;
const AMP_GROWTH_INTERVAL: usize = 200;

struct GradScaleAndCheckVisitor<'a, B: Backend> {
    grads: &'a mut GradientsParams,
    inv_scale: f32,
    finite_probe: Option<Tensor<B, 1>>,
}

impl<B: AutodiffBackend> ModuleVisitor<B> for GradScaleAndCheckVisitor<'_, B::InnerBackend> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let Some(grad) = self.grads.remove::<B::InnerBackend, D>(param.id) else {
            return;
        };
        let unscaled = grad.mul_scalar(self.inv_scale);
        let grad_sum = unscaled.clone().sum();
        self.finite_probe = Some(match self.finite_probe.take() {
            Some(acc) => acc + grad_sum,
            None => grad_sum,
        });
        self.grads
            .register::<B::InnerBackend, D>(param.id, unscaled);
    }
}

fn unscale_and_check_gradients<B: AutodiffBackend, M: Module<B>>(
    grads: &mut GradientsParams,
    module: &M,
    inv_scale: f32,
) -> bool {
    let finite_probe = {
        let mut visitor = GradScaleAndCheckVisitor::<B::InnerBackend> {
            grads,
            inv_scale,
            finite_probe: None,
        };
        module.visit(&mut visitor);
        visitor.finite_probe
    };
    let Some(probe) = finite_probe else {
        return true;
    };
    let val: f32 = probe.into_scalar().elem();
    val.is_finite()
}

struct GradAccumVisitor<'a, B: Backend> {
    accum: &'a mut GradientsParams,
    micro: &'a mut GradientsParams,
    factor: f32,
    finite_probe: Option<Tensor<B, 1>>,
}

impl<B: AutodiffBackend> ModuleVisitor<B> for GradAccumVisitor<'_, B::InnerBackend> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let Some(g_micro) = self.micro.remove::<B::InnerBackend, D>(param.id) else {
            return;
        };
        let scaled_micro = g_micro.mul_scalar(self.factor);
        let grad_sum = scaled_micro.clone().sum();
        self.finite_probe = Some(match self.finite_probe.take() {
            Some(acc) => acc + grad_sum,
            None => grad_sum,
        });
        let combined = match self.accum.remove::<B::InnerBackend, D>(param.id) {
            Some(prev) => prev + scaled_micro,
            None => scaled_micro,
        };
        self.accum
            .register::<B::InnerBackend, D>(param.id, combined);
    }
}

fn accumulate_gradients<B: AutodiffBackend, M: Module<B>>(
    accum: &mut GradientsParams,
    micro: &mut GradientsParams,
    module: &M,
    factor: f32,
) -> bool {
    let finite_probe = {
        let mut visitor = GradAccumVisitor::<B::InnerBackend> {
            accum,
            micro,
            factor,
            finite_probe: None,
        };
        module.visit(&mut visitor);
        visitor.finite_probe
    };
    let Some(probe) = finite_probe else {
        return true;
    };
    let val: f32 = probe.into_scalar().elem();
    val.is_finite()
}

fn default_one() -> usize {
    1
}

fn default_gan_start_step() -> usize {
    200
}

fn default_gan_ramp_steps() -> usize {
    250
}

fn default_disc_lr_ratio() -> f64 {
    0.5
}

/// Training configuration matching the `train` CLI contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub data_dir: Option<PathBuf>,
    #[serde(default)]
    pub cache_dir: Option<PathBuf>,
    #[serde(default)]
    pub amp_f16: bool,
    pub checkpoint_dir: PathBuf,
    pub tb_dir: PathBuf,
    pub resume: Option<String>,
    pub max_steps: Option<usize>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub image_size: usize,
    pub lr: f64,
    pub warmup_steps: usize,
    pub lr_cycle_steps: Option<usize>,
    pub log_every: usize,
    pub val_every: usize,
    pub checkpoint_every: usize,
    pub tb_image_every: usize,
    pub keep_last_checkpoints: usize,
    pub seed: u64,
    #[serde(default = "default_one")]
    pub grad_accum_steps: usize,
    #[serde(default = "default_one")]
    pub val_batches: usize,
    #[serde(default)]
    pub target_psnr_gain: Option<f32>,
    #[serde(default)]
    pub init_weights: Option<PathBuf>,
    #[serde(default)]
    pub w_adv: f32,
    #[serde(default)]
    pub w_fm: f32,
    #[serde(default = "default_gan_start_step")]
    pub gan_start_step: usize,
    #[serde(default = "default_gan_ramp_steps")]
    pub gan_ramp_steps: usize,
    #[serde(default = "default_disc_lr_ratio")]
    pub disc_lr_ratio: f64,
    pub model_config: DepixyModelConfig,
    pub loss_config: DepixyLossConfig,
    /// Strictly internal toggle for unit/integration tests without real video files.
    /// Never exposed as a CLI option and never used as a fallback on missing data.
    #[serde(skip)]
    pub use_synthetic_for_test: bool,
    #[serde(skip)]
    pub num_workers: usize,
    #[serde(skip)]
    pub run_id: String,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            data_dir: None,
            cache_dir: None,
            amp_f16: false,
            checkpoint_dir: PathBuf::from("out/checkpoints/default"),
            tb_dir: PathBuf::from("out/tensorboard-logs"),
            resume: None,
            max_steps: None,
            batch_size: 2,
            seq_len: 5,
            image_size: 256,
            lr: 3e-4,
            warmup_steps: 50,
            lr_cycle_steps: None,
            log_every: 10,
            val_every: 100,
            checkpoint_every: 250,
            tb_image_every: 100,
            keep_last_checkpoints: 5,
            seed: 42,
            grad_accum_steps: 1,
            val_batches: 1,
            target_psnr_gain: None,
            init_weights: None,
            w_adv: 0.0,
            w_fm: 0.0,
            gan_start_step: 200,
            gan_ramp_steps: 250,
            disc_lr_ratio: 0.5,
            model_config: DepixyModelConfig::default(),
            loss_config: DepixyLossConfig::default(),
            use_synthetic_for_test: false,
            num_workers: 4,
            run_id: "default".to_string(),
        }
    }
}

/// Summary written to `validation_summary.json` after bounded training or `validate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationSummary {
    pub checkpoint_step: Option<usize>,
    pub num_batches: usize,
    pub loss_total: f64,
    pub psnr_masked_input: f32,
    pub psnr_masked_pred: f32,
    pub psnr_masked_gain: f32,
    pub psnr_unmasked_pred: f32,
    pub psnr_unmasked_vs_input: f32,
    pub l1_masked_input: f32,
    pub l1_masked_pred: f32,
    pub temporal_consistency_error: f32,
    pub temporal_flicker_ratio: f32,
    pub timestamp_utc: String,
}

impl ValidationSummary {
    pub fn from_metrics(
        checkpoint_step: Option<usize>,
        num_batches: usize,
        loss_total: f64,
        m: &DepixyMetrics,
    ) -> Self {
        Self {
            checkpoint_step,
            num_batches,
            loss_total,
            psnr_masked_input: m.psnr_masked_input,
            psnr_masked_pred: m.psnr_masked_pred,
            psnr_masked_gain: m.psnr_masked_gain,
            psnr_unmasked_pred: m.psnr_unmasked_pred,
            psnr_unmasked_vs_input: m.psnr_unmasked_vs_input,
            l1_masked_input: m.l1_masked_input,
            l1_masked_pred: m.l1_masked_pred,
            temporal_consistency_error: m.temporal_consistency_error,
            temporal_flicker_ratio: m.temporal_flicker_ratio,
            timestamp_utc: Utc::now().to_rfc3339(),
        }
    }

    pub fn write_to_dir(&self, dir: &std::path::Path) -> Result<PathBuf> {
        fs::create_dir_all(dir)?;
        let path = dir.join("validation_summary.json");
        let json = serde_json::to_string_pretty(self)?;
        fs::write(&path, json)?;
        Ok(path)
    }
}

/// Outcome returned by `run_training` on bounded completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainRunOutcome {
    pub start_step: usize,
    pub end_step: usize,
    pub step_losses: Vec<(usize, f64)>,
    pub final_validation: Option<ValidationSummary>,
    pub last_checkpoint_step: Option<usize>,
}

/// Compute learning rate at 1-indexed global `step`.
pub fn compute_lr(step: usize, cfg: &TrainConfig) -> f64 {
    let base_lr = cfg.lr;
    if cfg.warmup_steps > 0 && step <= cfg.warmup_steps {
        return base_lr * (step as f64) / (cfg.warmup_steps as f64);
    }

    let lr_min = 0.05 * base_lr;
    if let Some(cycle) = cfg.lr_cycle_steps
        && cycle > 0
    {
        let pos = step.saturating_sub(cfg.warmup_steps) % cycle;
        let progress = (pos as f64) / (cycle as f64);
        return lr_min + 0.5 * (base_lr - lr_min) * (1.0 + (std::f64::consts::PI * progress).cos());
    }

    if let Some(max_steps) = cfg.max_steps {
        let decay_steps = max_steps.saturating_sub(cfg.warmup_steps).max(1);
        let progress =
            ((step.saturating_sub(cfg.warmup_steps)) as f64 / (decay_steps as f64)).clamp(0.0, 1.0);
        return lr_min + 0.5 * (base_lr - lr_min) * (1.0 + (std::f64::consts::PI * progress).cos());
    }

    base_lr
}

/// Convert a host `ClipBatchData` into `(inputs, targets, masks)` device tensors.
pub fn clip_batch_to_tensors<B: Backend>(
    batch: &ClipBatchData,
    device: &B::Device,
) -> (Tensor<B, 5>, Tensor<B, 5>, Tensor<B, 5>) {
    let b = batch.batch_size;
    let t = batch.seq_len;
    let h = batch.height;
    let w = batch.width;

    let inputs = Tensor::<B, 5>::from_data(
        TensorData::new(batch.inputs.clone(), [b, t, 3, h, w]),
        device,
    );
    let targets = Tensor::<B, 5>::from_data(
        TensorData::new(batch.targets.clone(), [b, t, 3, h, w]),
        device,
    );
    let masks = Tensor::<B, 5>::from_data(
        TensorData::new(batch.masks.clone(), [b, t, 1, h, w]),
        device,
    );
    (inputs, targets, masks)
}

/// Convert sample `batch_idx` of a `[B, T, 3, H, W]` tensor in `[0.0, 1.0]` to RGB8 frames.
pub fn tensor_5d_to_rgb_frames<B: Backend>(
    tensor: &Tensor<B, 5>,
    batch_idx: usize,
) -> Result<Vec<RgbImage>> {
    let [b, t, c, h, w] = tensor.dims();
    if batch_idx >= b {
        bail!("batch_idx {batch_idx} out of bounds for batch size {b}");
    }
    if c != 3 {
        bail!("expected 3 RGB channels, got {c}");
    }

    let slice = tensor
        .clone()
        .slice([batch_idx..batch_idx + 1, 0..t, 0..3, 0..h, 0..w])
        .clamp(0.0, 1.0);
    let data = slice
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("failed to read RGB tensor data: {e:?}"))?;

    let hw = h * w;
    let mut frames = Vec::with_capacity(t);
    for ti in 0..t {
        let base = ti * 3 * hw;
        let mut rgb = vec![0u8; hw * 3];
        for px in 0..hw {
            let r = (data[base + px] * 255.0).round().clamp(0.0, 255.0) as u8;
            let g = (data[base + hw + px] * 255.0).round().clamp(0.0, 255.0) as u8;
            let bl = (data[base + 2 * hw + px] * 255.0).round().clamp(0.0, 255.0) as u8;
            let dst = px * 3;
            rgb[dst] = r;
            rgb[dst + 1] = g;
            rgb[dst + 2] = bl;
        }
        frames.push(RgbImage::new(w as u32, h as u32, rgb)?);
    }
    Ok(frames)
}

/// Extract sample `batch_idx` of a `[B, T, 1, H, W]` mask tensor into `Vec<Vec<f32>>`.
pub fn mask_5d_to_frames<B: Backend>(
    masks: &Tensor<B, 5>,
    batch_idx: usize,
) -> Result<Vec<Vec<f32>>> {
    let [b, t, c, h, w] = masks.dims();
    if batch_idx >= b {
        bail!("batch_idx {batch_idx} out of bounds for batch size {b}");
    }
    if c != 1 {
        bail!("expected 1 mask channel, got {c}");
    }
    let slice = masks
        .clone()
        .slice([batch_idx..batch_idx + 1, 0..t, 0..1, 0..h, 0..w])
        .clamp(0.0, 1.0);
    let data = slice
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("failed to read mask tensor data: {e:?}"))?;
    let hw = h * w;
    Ok((0..t)
        .map(|ti| data[ti * hw..(ti + 1) * hw].to_vec())
        .collect())
}

fn validate_train_config(cfg: &TrainConfig) -> Result<()> {
    if cfg.batch_size == 0 || cfg.seq_len == 0 || cfg.image_size == 0 {
        bail!("batch_size, seq_len, and image_size must all be > 0");
    }
    if !cfg.image_size.is_multiple_of(8) {
        bail!(
            "image_size ({}) must be divisible by 8 for DepixyNet",
            cfg.image_size
        );
    }
    if cfg.lr <= 0.0 || !cfg.lr.is_finite() {
        bail!("learning rate must be finite and > 0, got {}", cfg.lr);
    }
    if cfg.resume.is_some() && cfg.init_weights.is_some() {
        bail!("--resume and --init-weights are mutually exclusive");
    }
    if cfg.w_adv < 0.0 || cfg.w_fm < 0.0 || cfg.disc_lr_ratio < 0.0 {
        bail!("w_adv, w_fm, and disc_lr_ratio must be >= 0");
    }
    Ok(())
}

/// Evaluate a non-autodiff model across `val_batches` and optionally log TensorBoard
/// comparison images and scalar metrics.
#[allow(clippy::too_many_arguments)]
fn run_validation_eval<B: Backend>(
    model: &DepixyNet<B>,
    val_batches: &[ClipBatchData],
    loss_cfg: &DepixyLossConfig,
    device: &B::Device,
    step: usize,
    log_scalars: bool,
    log_image: bool,
    tb_logger: &mut TensorBoardLogger,
) -> Result<(f64, DepixyMetrics)> {
    let nf = val_batches.len().max(1) as f32;
    let mut sum_loss = 0.0f64;
    let mut sum_psnr_pred = 0.0f32;
    let mut sum_psnr_in = 0.0f32;
    let mut sum_psnr_unmasked = 0.0f32;
    let mut sum_psnr_unmasked_in = 0.0f32;
    let mut sum_l1_pred = 0.0f32;
    let mut sum_l1_in = 0.0f32;
    let mut sum_tce = 0.0f32;
    let mut sum_flicker = 0.0f32;

    for (batch_idx, val_batch) in val_batches.iter().enumerate() {
        let (inputs, targets, masks) = clip_batch_to_tensors::<B>(val_batch, device);
        let out = model.forward(inputs.clone(), masks.clone());
        let loss = compute_depixy_loss(&out.raw_reconstructed, &targets, &masks, loss_cfg);
        let loss_total: f32 = loss.total.into_scalar().elem();
        let m = compute_depixy_metrics(&out.reconstructed, &inputs, &targets, &masks);

        sum_loss += f64::from(loss_total);
        sum_psnr_pred += m.psnr_masked_pred;
        sum_psnr_in += m.psnr_masked_input;
        sum_psnr_unmasked += m.psnr_unmasked_pred;
        sum_psnr_unmasked_in += m.psnr_unmasked_vs_input;
        sum_l1_pred += m.l1_masked_pred;
        sum_l1_in += m.l1_masked_input;
        sum_tce += m.temporal_consistency_error;
        sum_flicker += m.temporal_flicker_ratio;

        if log_image && batch_idx < 2 {
            let in_imgs = tensor_5d_to_rgb_frames(&inputs, 0)?;
            let tgt_imgs = tensor_5d_to_rgb_frames(&targets, 0)?;
            let pred_imgs = tensor_5d_to_rgb_frames(&out.reconstructed, 0)?;
            let mask_frames = mask_5d_to_frames(&masks, 0)?;
            let grid =
                build_depixy_comparison_grid(&in_imgs, &tgt_imgs, &pred_imgs, Some(&mask_frames));
            let tag = if batch_idx == 0 {
                "val/depixy_sample"
            } else {
                "val/depixy_sample_2"
            };
            tb_logger
                .log_rgb_image(tag, &grid, step as u64)
                .context("failed to log TensorBoard comparison grid")?;
        }
    }

    let psnr_masked_pred = sum_psnr_pred / nf;
    let psnr_masked_input = sum_psnr_in / nf;
    let metrics = DepixyMetrics {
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
    let avg_loss = sum_loss / f64::from(nf);

    if log_scalars {
        tb_logger.log_scalar("val/loss_total", avg_loss, step as u64);
        tb_logger.log_scalar(
            "val/psnr_masked_pred",
            f64::from(metrics.psnr_masked_pred),
            step as u64,
        );
        tb_logger.log_scalar(
            "val/psnr_masked_input",
            f64::from(metrics.psnr_masked_input),
            step as u64,
        );
        tb_logger.log_scalar(
            "val/psnr_masked_gain",
            f64::from(metrics.psnr_masked_gain),
            step as u64,
        );
        tb_logger.log_scalar(
            "val/psnr_unmasked_pred",
            f64::from(metrics.psnr_unmasked_pred),
            step as u64,
        );
        tb_logger.log_scalar(
            "val/l1_masked_pred",
            f64::from(metrics.l1_masked_pred),
            step as u64,
        );
        tb_logger.log_scalar(
            "val/l1_masked_input",
            f64::from(metrics.l1_masked_input),
            step as u64,
        );
        tb_logger.log_scalar(
            "val/temporal_consistency_error",
            f64::from(metrics.temporal_consistency_error),
            step as u64,
        );
        tb_logger.log_scalar(
            "val/temporal_flicker_ratio",
            f64::from(metrics.temporal_flicker_ratio),
            step as u64,
        );
    }

    tb_logger.flush_checked()?;
    Ok((avg_loss, metrics))
}

/// Execute the custom infinite or bounded training loop on `B: AutodiffBackend`.
pub fn run_training<B: AutodiffBackend>(
    cfg: &TrainConfig,
    device: &B::Device,
) -> Result<TrainRunOutcome> {
    validate_train_config(cfg)?;
    B::seed(device, cfg.seed);

    let optim_cfg = AdamWConfig::new()
        .with_epsilon(1e-8)
        .with_weight_decay(1e-4)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(0.5)));

    let mut optimizer = optim_cfg.init::<B, DepixyNet<B>>();
    let (mut model, model_cfg, start_step, mut best_val_loss, run_id) = if let Some(resume_str) =
        &cfg.resume
    {
        let target = ResumeTarget::parse(resume_str)?;
        let (loaded_model, loaded_optim, meta) =
            load_checkpoint::<B, _>(&cfg.checkpoint_dir, target, optimizer, device)?;
        optimizer = loaded_optim;
        eprintln!(
            "[depixy-train] Resumed from checkpoint step={} (run_id='{}'), continuing at step={}",
            meta.step,
            meta.run_id,
            meta.step + 1
        );
        (
            loaded_model,
            meta.model_config,
            meta.step + 1,
            meta.best_val_loss,
            meta.run_id,
        )
    } else if let Some(init_path) = &cfg.init_weights {
        let (loaded_model, meta) =
            load_model_from_path::<B>(init_path, Some(&cfg.model_config), device)?;
        eprintln!(
            "[depixy-train] Initialized model weights from '{}' (source step={}), starting fresh at step=1",
            init_path.display(),
            meta.step
        );
        (
            loaded_model,
            meta.model_config,
            1usize,
            f64::INFINITY,
            cfg.run_id.clone(),
        )
    } else {
        (
            DepixyNet::<B>::new(&cfg.model_config, device),
            cfg.model_config.clone(),
            1usize,
            f64::INFINITY,
            cfg.run_id.clone(),
        )
    };
    model = model.with_amp_f16(cfg.amp_f16);

    let val_seed = cfg.seed ^ 0x5641_4c01;
    let train_seed = cfg
        .seed
        .wrapping_add((start_step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));

    let mut val_loader_cfg = DataLoaderConfig {
        batch_size: cfg.batch_size,
        seq_len: cfg.seq_len,
        height: cfg.image_size,
        width: cfg.image_size,
        num_workers: cfg.num_workers.max(1),
        prefetch_capacity: (cfg.num_workers.max(1) * 2).max(6),
        seed: val_seed,
        ..DataLoaderConfig::default()
    };
    val_loader_cfg.augment.target_width = cfg.image_size as u32;
    val_loader_cfg.augment.target_height = cfg.image_size as u32;

    let mut train_loader_cfg = val_loader_cfg.clone();
    train_loader_cfg.seed = train_seed;

    let val_num_batches = cfg.val_batches.max(1);
    let (val_batches, train_loader) = if cfg.use_synthetic_for_test {
        let val_batches =
            build_fixed_synthetic_val_batches(&val_loader_cfg, val_num_batches, val_seed)?;
        let loader = ClipBatchLoader::new_synthetic(train_loader_cfg)?;
        (val_batches, loader)
    } else if let Some(cache_dir) = &cfg.cache_dir {
        let cache_idx = ClipCacheIndex::scan(cache_dir)
            .context("failed to scan pre-extracted .dpxc clip cache")?;
        eprintln!(
            "[depixy-train] Cached clips '{}': {} train / {} val",
            cache_idx.root.display(),
            cache_idx.train_clips.len(),
            cache_idx.val_clips.len()
        );
        let val_pool = if !cache_idx.val_clips.is_empty() {
            &cache_idx.val_clips
        } else {
            &cache_idx.train_clips
        };
        let val_batches =
            build_fixed_cached_val_batches(val_pool, &val_loader_cfg, val_num_batches, val_seed)
                .context("failed to build fixed validation batches from clip cache")?;
        let loader = ClipBatchLoader::new_cached(cache_idx.train_clips, train_loader_cfg)
            .context("failed to start cached ClipBatchLoader")?;
        (val_batches, loader)
    } else {
        // Production path: hard error if no real dataset is found (never fall back to synthetic).
        let dataset_dir = resolve_dataset_dir(cfg.data_dir.as_deref())
            .context("failed to resolve real video dataset directory")?;
        let index = VideoIndex::scan(&dataset_dir, cfg.seed)
            .context("failed to index real video dataset")?;
        eprintln!(
            "[depixy-train] Dataset '{}' indexed: {} total ({} train / {} val)",
            index.root.display(),
            index.total_len(),
            index.train_videos.len(),
            index.val_videos.len()
        );
        let val_batches =
            build_fixed_val_batches(&index, &val_loader_cfg, val_num_batches, val_seed)
                .context("failed to build fixed validation batches from val_videos")?;
        let loader = ClipBatchLoader::new(index.train_videos, train_loader_cfg)
            .context("failed to start real video ClipBatchLoader")?;
        (val_batches, loader)
    };

    fs::create_dir_all(&cfg.tb_dir)?;
    let mut tb_logger = TensorBoardLogger::new(&cfg.tb_dir).with_context(|| {
        format!(
            "failed to create TensorBoardLogger in '{}'",
            cfg.tb_dir.display()
        )
    })?;

    let mut loss_ring: VecDeque<(usize, f64)> = VecDeque::new();
    let mut last_checkpoint_step: Option<usize> = None;
    let mut last_val_summary: Option<ValidationSummary> = None;
    let mut last_completed_step = start_step.saturating_sub(1);

    // Log step-0 baseline validation on fresh runs so TensorBoard shows initial vs trained progression.
    if start_step == 1 {
        let valid_model = model.valid();
        let (val_loss, val_metrics) = run_validation_eval(
            &valid_model,
            &val_batches,
            &cfg.loss_config,
            device,
            0,
            true,
            cfg.tb_image_every > 0,
            &mut tb_logger,
        )?;
        best_val_loss = val_loss;
        save_best_model(
            &cfg.checkpoint_dir,
            0,
            &run_id,
            best_val_loss,
            cfg.seed,
            &model_cfg,
            &model,
        )?;
        eprintln!(
            "[val 0] ({} batches) loss={val_loss:.4} masked_in={:.2}dB masked_pred={:.2}dB (gain={:+.2}dB) l1_in={:.4} l1_pred={:.4} unmasked={:.2}dB tce={:.4}",
            val_batches.len(),
            val_metrics.psnr_masked_input,
            val_metrics.psnr_masked_pred,
            val_metrics.psnr_masked_gain,
            val_metrics.l1_masked_input,
            val_metrics.l1_masked_pred,
            val_metrics.psnr_unmasked_pred,
            val_metrics.temporal_consistency_error
        );
        last_val_summary = Some(ValidationSummary::from_metrics(
            Some(0),
            val_batches.len(),
            val_loss,
            &val_metrics,
        ));
    }

    if let Some(max_steps) = cfg.max_steps
        && start_step > max_steps
    {
        eprintln!(
            "[depixy-train] start_step ({start_step}) already exceeds max_steps ({max_steps}); nothing to run"
        );
        return Ok(TrainRunOutcome {
            start_step,
            end_step: start_step.saturating_sub(1),
            step_losses: Vec::new(),
            final_validation: last_val_summary,
            last_checkpoint_step,
        });
    }

    let accum_steps = cfg.grad_accum_steps.max(1);
    let mut amp_loss_scale = AMP_INIT_LOSS_SCALE;
    let mut amp_finite_steps: usize = 0;
    let mut consecutive_target_hits: usize = 0;
    let mut stopped_on_target = false;

    let gan_enabled = cfg.w_adv > 0.0 || cfg.w_fm > 0.0;
    let disc_optim_cfg = AdamWConfig::new()
        .with_epsilon(1e-8)
        .with_weight_decay(1e-4)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(0.5)));
    let mut disc =
        gan_enabled.then(|| PatchDiscriminator::<B>::new(device).with_amp_f16(cfg.amp_f16));
    let mut disc_optimizer = gan_enabled.then(|| disc_optim_cfg.init::<B, PatchDiscriminator<B>>());
    let mut amp_loss_scale_d = AMP_INIT_LOSS_SCALE;
    let mut amp_finite_steps_d: usize = 0;

    let mut step = start_step;
    loop {
        if let Some(max_steps) = cfg.max_steps
            && step > max_steps
        {
            break;
        }

        let step_start = Instant::now();
        let lr_now = compute_lr(step, cfg);
        let should_log = cfg.log_every > 0 && (step % cfg.log_every == 0 || step == start_step);
        let gan_active = gan_enabled && step >= cfg.gan_start_step;
        let gan_ramp = if gan_active {
            ((step - cfg.gan_start_step + 1) as f32 / (cfg.gan_ramp_steps.max(1) as f32))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut accum_grads_g = GradientsParams::new();
        let mut accum_grads_d = GradientsParams::new();
        let mut all_finite_g = true;
        let mut all_finite_d = true;
        let mut sum_loss_val = 0.0f32;
        let mut executed_micros = 0usize;
        let mut last_log_state = None;
        let mut sum_g_adv = 0.0f32;
        let mut sum_g_fm = 0.0f32;
        let mut sum_d_loss = 0.0f32;
        let mut sum_d_real = 0.0f32;
        let mut sum_d_fake = 0.0f32;

        for micro_idx in 0..accum_steps {
            let batch = train_loader
                .next_batch()
                .with_context(|| format!("data loader failed at step {step}.{micro_idx}"))?;
            let (inputs, targets, masks) = clip_batch_to_tensors::<B>(&batch, device);
            let out = model.forward(inputs.clone(), masks.clone());
            let sup_loss =
                compute_depixy_loss(&out.raw_reconstructed, &targets, &masks, &cfg.loss_config);
            let sup_total_tensor = sup_loss.total.clone().inner();

            let (g_total, fake_comp_inner, micro_g_adv, micro_g_fm) = if gan_active {
                let d_ref = disc.as_ref().expect("disc present when gan_active");
                let inv_masks = masks.clone().neg().add_scalar(1.0);
                let fake_comp =
                    masks.clone() * out.raw_reconstructed.clone() + inv_masks * targets.clone();
                let fake_inner = fake_comp.clone().inner();

                let disc_valid = d_ref.valid();
                let (_real_logits_v, real_feats_v) =
                    disc_valid.forward_features(targets.clone().inner(), masks.clone().inner());
                let real_feats: Vec<Tensor<B, 4>> =
                    real_feats_v.into_iter().map(Tensor::from_inner).collect();

                let (fake_logits_g, fake_feats_g) =
                    d_ref.forward_features(fake_comp, masks.clone());
                let g_adv = compute_generator_lsgan_loss(&fake_logits_g, &masks);
                let g_fm = compute_feature_matching_loss(&fake_feats_g, &real_feats);
                let adv_val: f32 = g_adv.clone().into_scalar().elem();
                let fm_val: f32 = g_fm.clone().into_scalar().elem();

                let combined = sup_loss.total.clone()
                    + g_adv.mul_scalar(cfg.w_adv * gan_ramp)
                    + g_fm.mul_scalar(cfg.w_fm * gan_ramp);
                (combined, Some(fake_inner), adv_val, fm_val)
            } else {
                (sup_loss.total.clone(), None, 0.0, 0.0)
            };

            let loss_val: f32 = sup_total_tensor.into_scalar().elem();
            sum_loss_val += loss_val;
            sum_g_adv += micro_g_adv;
            sum_g_fm += micro_g_fm;
            executed_micros += 1;

            if cfg.amp_f16 {
                let grads_g = g_total.mul_scalar(amp_loss_scale).backward();
                let mut micro_grads_g = GradientsParams::from_grads(grads_g, &model);
                let factor_g = 1.0 / (amp_loss_scale * accum_steps as f32);
                let finite_g = if accum_steps == 1 {
                    let ok = unscale_and_check_gradients(
                        &mut micro_grads_g,
                        &model,
                        1.0 / amp_loss_scale,
                    );
                    if ok {
                        accum_grads_g = micro_grads_g;
                    }
                    ok
                } else {
                    accumulate_gradients(&mut accum_grads_g, &mut micro_grads_g, &model, factor_g)
                };
                if !finite_g {
                    all_finite_g = false;
                }
            } else {
                let grads_g = g_total.backward();
                let mut micro_grads_g = GradientsParams::from_grads(grads_g, &model);
                if accum_steps == 1 {
                    accum_grads_g = micro_grads_g;
                } else {
                    let factor_g = 1.0 / (accum_steps as f32);
                    let _ = accumulate_gradients(
                        &mut accum_grads_g,
                        &mut micro_grads_g,
                        &model,
                        factor_g,
                    );
                }
            }

            if let (Some(fake_inner), Some(d_ref)) = (fake_comp_inner, disc.as_ref()) {
                let fake_det = Tensor::<B, 5>::from_inner(fake_inner);
                let real_det = Tensor::<B, 5>::from_inner(targets.clone().inner());
                let masks_det = Tensor::<B, 5>::from_inner(masks.clone().inner());
                let real_logits = d_ref.forward_logits(real_det, masks_det.clone());
                let fake_logits = d_ref.forward_logits(fake_det, masks_det.clone());
                let d_real_mean: f32 = real_logits.clone().inner().mean().into_scalar().elem();
                let d_fake_mean: f32 = fake_logits.clone().inner().mean().into_scalar().elem();
                let d_loss =
                    compute_discriminator_lsgan_loss(&real_logits, &fake_logits, &masks_det);
                let d_val: f32 = d_loss.clone().into_scalar().elem();
                sum_d_loss += d_val;
                sum_d_real += d_real_mean;
                sum_d_fake += d_fake_mean;

                if cfg.amp_f16 {
                    let grads_d = d_loss.mul_scalar(amp_loss_scale_d).backward();
                    let mut micro_grads_d = GradientsParams::from_grads(grads_d, d_ref);
                    let factor_d = 1.0 / (amp_loss_scale_d * accum_steps as f32);
                    let finite_d = if accum_steps == 1 {
                        let ok = unscale_and_check_gradients(
                            &mut micro_grads_d,
                            d_ref,
                            1.0 / amp_loss_scale_d,
                        );
                        if ok {
                            accum_grads_d = micro_grads_d;
                        }
                        ok
                    } else {
                        accumulate_gradients(
                            &mut accum_grads_d,
                            &mut micro_grads_d,
                            d_ref,
                            factor_d,
                        )
                    };
                    if !finite_d {
                        all_finite_d = false;
                    }
                } else {
                    let grads_d = d_loss.backward();
                    let mut micro_grads_d = GradientsParams::from_grads(grads_d, d_ref);
                    if accum_steps == 1 {
                        accum_grads_d = micro_grads_d;
                    } else {
                        let factor_d = 1.0 / (accum_steps as f32);
                        let _ = accumulate_gradients(
                            &mut accum_grads_d,
                            &mut micro_grads_d,
                            d_ref,
                            factor_d,
                        );
                    }
                }
            }

            if should_log && micro_idx + 1 == accum_steps {
                last_log_state =
                    Some((sup_loss, out.reconstructed.inner(), inputs, targets, masks));
            }
            if cfg.amp_f16 && !all_finite_g {
                break;
            }
        }

        if !cfg.amp_f16 || all_finite_g {
            model = optimizer.step(lr_now, model, accum_grads_g);
            if cfg.amp_f16 {
                amp_finite_steps += 1;
                if amp_finite_steps >= AMP_GROWTH_INTERVAL {
                    amp_loss_scale = (amp_loss_scale * 2.0).min(AMP_MAX_LOSS_SCALE);
                    amp_finite_steps = 0;
                }
            }
        } else {
            amp_loss_scale = (amp_loss_scale * 0.5).max(AMP_MIN_LOSS_SCALE);
            amp_finite_steps = 0;
            eprintln!(
                "[step {step}] AMP non-finite G gradient detected; skipping G step (loss_scale -> {amp_loss_scale})"
            );
        }

        let avg_d_loss = sum_d_loss / (executed_micros.max(1) as f32);
        if gan_active && (!cfg.amp_f16 || all_finite_g) {
            if !cfg.amp_f16 || all_finite_d {
                if avg_d_loss >= 0.05
                    && let (Some(d_mod), Some(mut d_opt)) = (disc.take(), disc_optimizer.take())
                {
                    let d_lr = lr_now * cfg.disc_lr_ratio;
                    disc = Some(d_opt.step(d_lr, d_mod, accum_grads_d));
                    disc_optimizer = Some(d_opt);
                }
                if cfg.amp_f16 {
                    amp_finite_steps_d += 1;
                    if amp_finite_steps_d >= AMP_GROWTH_INTERVAL {
                        amp_loss_scale_d = (amp_loss_scale_d * 2.0).min(AMP_MAX_LOSS_SCALE);
                        amp_finite_steps_d = 0;
                    }
                }
            } else {
                amp_loss_scale_d = (amp_loss_scale_d * 0.5).max(AMP_MIN_LOSS_SCALE);
                amp_finite_steps_d = 0;
                eprintln!(
                    "[step {step}] AMP non-finite D gradient detected; skipping D step (loss_scale_d -> {amp_loss_scale_d})"
                );
            }
        }

        let n_exec = executed_micros.max(1) as f32;
        let loss_total_val = sum_loss_val / n_exec;
        let avg_g_adv = sum_g_adv / n_exec;
        let avg_g_fm = sum_g_fm / n_exec;
        let avg_d_real = sum_d_real / n_exec;
        let avg_d_fake = sum_d_fake / n_exec;

        if !loss_total_val.is_finite() {
            bail!("non-finite training loss encountered at step {step}: {loss_total_val}");
        }
        let step_ms = step_start.elapsed().as_secs_f64() * 1000.0;

        if loss_ring.len() >= MAX_RECORDED_LOSS_HISTORY {
            loss_ring.pop_front();
        }
        loss_ring.push_back((step, f64::from(loss_total_val)));
        last_completed_step = step;

        if let Some((loss, rec_inner, inputs, targets, masks)) = last_log_state {
            let loss_masked: f32 = loss.masked.into_scalar().elem();
            let loss_unmasked: f32 = loss.unmasked.into_scalar().elem();
            let loss_grad: f32 = loss.grad.into_scalar().elem();
            let loss_temporal: f32 = loss.temporal.into_scalar().elem();
            let loss_laplacian: f32 = loss.laplacian.into_scalar().elem();
            let train_metrics = compute_depixy_metrics(
                &rec_inner,
                &inputs.inner(),
                &targets.inner(),
                &masks.inner(),
            );

            tb_logger.log_scalar("train/loss_total", f64::from(loss_total_val), step as u64);
            tb_logger.log_scalar("train/loss_masked", f64::from(loss_masked), step as u64);
            tb_logger.log_scalar("train/loss_unmasked", f64::from(loss_unmasked), step as u64);
            tb_logger.log_scalar("train/loss_grad", f64::from(loss_grad), step as u64);
            tb_logger.log_scalar("train/loss_temporal", f64::from(loss_temporal), step as u64);
            if cfg.loss_config.w_laplacian > 0.0 {
                tb_logger.log_scalar(
                    "train/loss_laplacian",
                    f64::from(loss_laplacian),
                    step as u64,
                );
            }
            if gan_enabled {
                tb_logger.log_scalar("train/loss_g_adv", f64::from(avg_g_adv), step as u64);
                tb_logger.log_scalar("train/loss_g_fm", f64::from(avg_g_fm), step as u64);
                tb_logger.log_scalar("train/loss_d", f64::from(avg_d_loss), step as u64);
                tb_logger.log_scalar("train/d_real_mean", f64::from(avg_d_real), step as u64);
                tb_logger.log_scalar("train/d_fake_mean", f64::from(avg_d_fake), step as u64);
            }
            tb_logger.log_scalar(
                "train/psnr_masked_gain",
                f64::from(train_metrics.psnr_masked_gain),
                step as u64,
            );
            tb_logger.log_scalar("train/lr", lr_now, step as u64);
            tb_logger.log_scalar("train/step_ms", step_ms, step as u64);
            tb_logger.flush_checked()?;

            if gan_enabled || cfg.loss_config.w_laplacian > 0.0 {
                eprintln!(
                    "[step {step}] loss={loss_total_val:.4} (masked={loss_masked:.4} unmasked={loss_unmasked:.4} grad={loss_grad:.4} temp={loss_temporal:.4} lap={loss_laplacian:.4} g_adv={avg_g_adv:.4} g_fm={avg_g_fm:.4} d={avg_d_loss:.4} real={avg_d_real:.3} fake={avg_d_fake:.3}) gain={:+.2}dB lr={lr_now:.2e} {step_ms:.1}ms",
                    train_metrics.psnr_masked_gain
                );
            } else {
                eprintln!(
                    "[step {step}] loss={loss_total_val:.4} (masked={loss_masked:.4} unmasked={loss_unmasked:.4} grad={loss_grad:.4} temp={loss_temporal:.4}) gain={:+.2}dB lr={lr_now:.2e} {step_ms:.1}ms",
                    train_metrics.psnr_masked_gain
                );
            }
        }

        let should_val = cfg.val_every > 0 && step % cfg.val_every == 0;
        let should_tb_img = cfg.tb_image_every > 0 && step % cfg.tb_image_every == 0;
        if should_val || should_tb_img {
            let valid_model = model.valid();
            let (val_loss, val_metrics) = run_validation_eval(
                &valid_model,
                &val_batches,
                &cfg.loss_config,
                device,
                step,
                should_val,
                should_tb_img,
                &mut tb_logger,
            )?;
            if should_val {
                if val_loss < best_val_loss {
                    best_val_loss = val_loss;
                    save_best_model(
                        &cfg.checkpoint_dir,
                        step,
                        &run_id,
                        best_val_loss,
                        cfg.seed,
                        &model_cfg,
                        &model,
                    )?;
                    eprintln!(
                        "[ckpt {step}] new best val_loss={val_loss:.4} (saved model_best.bpk)"
                    );
                }
                last_val_summary = Some(ValidationSummary::from_metrics(
                    Some(step),
                    val_batches.len(),
                    val_loss,
                    &val_metrics,
                ));
                eprintln!(
                    "[val {step}] ({} batches) loss={val_loss:.4} masked_in={:.2}dB masked_pred={:.2}dB (gain={:+.2}dB) l1_in={:.4} l1_pred={:.4} unmasked={:.2}dB tce={:.4}",
                    val_batches.len(),
                    val_metrics.psnr_masked_input,
                    val_metrics.psnr_masked_pred,
                    val_metrics.psnr_masked_gain,
                    val_metrics.l1_masked_input,
                    val_metrics.l1_masked_pred,
                    val_metrics.psnr_unmasked_pred,
                    val_metrics.temporal_consistency_error
                );

                if let Some(target_gain) = cfg.target_psnr_gain {
                    if val_metrics.psnr_masked_gain >= target_gain
                        && val_metrics.psnr_unmasked_pred >= 35.0
                        && val_metrics.temporal_consistency_error < 0.03
                    {
                        consecutive_target_hits += 1;
                    } else {
                        consecutive_target_hits = 0;
                    }
                    if consecutive_target_hits >= 2 && step >= 300 {
                        eprintln!(
                            "[depixy-train] Quality target reached for {consecutive_target_hits} consecutive validations (step={step}, gain={:+.2}dB >= +{target_gain:.2}dB); stopping cleanly.",
                            val_metrics.psnr_masked_gain
                        );
                        stopped_on_target = true;
                    }
                }
            }
        }

        if cfg.checkpoint_every > 0 && step % cfg.checkpoint_every == 0 {
            save_checkpoint(
                &cfg.checkpoint_dir,
                step,
                &run_id,
                best_val_loss,
                cfg.seed,
                &model_cfg,
                &model,
                &optimizer,
                cfg.keep_last_checkpoints,
            )?;
            last_checkpoint_step = Some(step);
            eprintln!(
                "[ckpt {step}] saved checkpoint to '{}'",
                cfg.checkpoint_dir.display()
            );
        }

        if stopped_on_target {
            break;
        }

        step += 1;
    }

    // Bounded completion or quality-target stop: ensure final validation, checkpoint, summary JSON, and TB flush.
    if (cfg.max_steps.is_some() || stopped_on_target) && last_completed_step >= start_step {
        let need_final_val = cfg.val_every == 0 || last_completed_step % cfg.val_every != 0;
        let need_final_img =
            cfg.tb_image_every > 0 && last_completed_step % cfg.tb_image_every != 0;
        if need_final_val || need_final_img {
            let valid_model = model.valid();
            let (val_loss, val_metrics) = run_validation_eval(
                &valid_model,
                &val_batches,
                &cfg.loss_config,
                device,
                last_completed_step,
                need_final_val || last_val_summary.is_none(),
                need_final_img,
                &mut tb_logger,
            )?;
            if val_loss < best_val_loss {
                best_val_loss = val_loss;
                save_best_model(
                    &cfg.checkpoint_dir,
                    last_completed_step,
                    &run_id,
                    best_val_loss,
                    cfg.seed,
                    &model_cfg,
                    &model,
                )?;
            }
            last_val_summary = Some(ValidationSummary::from_metrics(
                Some(last_completed_step),
                val_batches.len(),
                val_loss,
                &val_metrics,
            ));
        }

        if last_checkpoint_step != Some(last_completed_step) {
            save_checkpoint(
                &cfg.checkpoint_dir,
                last_completed_step,
                &run_id,
                best_val_loss,
                cfg.seed,
                &model_cfg,
                &model,
                &optimizer,
                cfg.keep_last_checkpoints,
            )?;
            last_checkpoint_step = Some(last_completed_step);
        }

        if let Some(summary) = &last_val_summary {
            summary.write_to_dir(&cfg.checkpoint_dir)?;
        }
        tb_logger.flush_checked()?;
    }

    Ok(TrainRunOutcome {
        start_step,
        end_step: last_completed_step,
        step_losses: loss_ring.into_iter().collect(),
        final_validation: last_val_summary,
        last_checkpoint_step,
    })
}
