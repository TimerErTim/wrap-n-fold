use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use depixy_data::{MosaicFilterConfig, VideoIndex, build_clip_cache, resolve_dataset_dir};
use depixy_model::{DepixyLossConfig, DepixyModelConfig};
use depixy_train::{TrainConfig, ValidateConfig, run_training, run_validation};

#[derive(Parser, Debug)]
#[command(
    name = "depixy-train",
    about = "Spatio-temporal anime video depixelizer trainer & validator (Burn 0.21)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run infinite or bounded depixelizer training loop.
    Train(TrainArgs),
    /// Evaluate a saved checkpoint on validation batches.
    Validate(ValidateArgs),
    /// Pre-extract clean native-filtered .dpxc clips to local disk for fast training.
    PrepareCache(PrepareCacheArgs),
}

fn default_tb_dir() -> PathBuf {
    std::env::var_os("TENSORBOARD_LOG_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("out/tensorboard-logs"))
}

#[derive(Args, Debug)]
struct TrainArgs {
    /// Explicit dataset directory (overrides DEPIXY_DATA_DIR and automatic discovery).
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Optional pre-extracted .dpxc clip cache directory (bypasses runtime ffmpeg/NAS streaming).
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Number of background data loader worker threads.
    #[arg(long, default_value_t = 8)]
    num_workers: usize,

    /// Directory for saving/resuming checkpoints.
    #[arg(long, default_value = "out/checkpoints/default")]
    checkpoint_dir: PathBuf,

    /// TensorBoard event output directory (defaults to $TENSORBOARD_LOG_DIR or out/tensorboard-logs).
    #[arg(long)]
    tb_dir: Option<PathBuf>,

    /// Resume from checkpoint ('latest' or integer step S).
    #[arg(long)]
    resume: Option<String>,

    /// Maximum global training steps (omitted = infinite training loop).
    #[arg(long)]
    max_steps: Option<usize>,

    /// Clips per training batch.
    #[arg(long, default_value_t = 2)]
    batch_size: usize,

    /// Consecutive frames per clip.
    #[arg(long, default_value_t = 5)]
    seq_len: usize,

    /// Spatial crop/resize height & width (must be divisible by 8).
    #[arg(long, default_value_t = 256)]
    image_size: usize,

    /// Peak learning rate.
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,

    /// Linear warmup steps.
    #[arg(long, default_value_t = 50)]
    warmup_steps: usize,

    /// Optional cosine annealing cycle length in steps.
    #[arg(long)]
    lr_cycle_steps: Option<usize>,

    /// Log training scalars every N steps.
    #[arg(long, default_value_t = 10)]
    log_every: usize,

    /// Evaluate fixed validation batch every N steps.
    #[arg(long, default_value_t = 100)]
    val_every: usize,

    /// Save atomic checkpoint every N steps.
    #[arg(long, default_value_t = 250)]
    checkpoint_every: usize,

    /// Log TensorBoard comparison image grid every N steps.
    #[arg(long, default_value_t = 100)]
    tb_image_every: usize,

    /// Number of most recent checkpoints to retain.
    #[arg(long, default_value_t = 5)]
    keep_last_checkpoints: usize,

    /// Deterministic seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Disable FP16 mixed-precision (AMP) Tensor Core acceleration on CUDA.
    #[arg(long)]
    no_amp: bool,

    /// Micro-batches to accumulate per optimizer step.
    #[arg(long, default_value_t = 1)]
    grad_accum_steps: usize,

    /// Number of diverse validation batches to evaluate per validation step.
    #[arg(long, default_value_t = 8)]
    val_batches: usize,

    /// Optional masked PSNR gain target (dB) to stop cleanly after 2 consecutive validations.
    #[arg(long)]
    target_psnr_gain: Option<f32>,

    /// Base channel count C0 for `DepixyNet`.
    #[arg(long, default_value_t = 32)]
    base_channels: usize,

    /// Number of spatio-temporal attention blocks in `DepixyNet` bottleneck.
    #[arg(long, default_value_t = 2)]
    num_temporal_blocks: usize,

    /// Optional Stage 1 checkpoint file or directory to warm-start model weights (fresh step=1 optimizer).
    #[arg(long)]
    init_weights: Option<PathBuf>,

    /// Weight for 2nd-order Laplacian edge/detail loss inside & around masks (Stage 2).
    #[arg(long, default_value_t = 0.0)]
    w_laplacian: f32,

    /// Weight for LSGAN adversarial loss (Stage 2).
    #[arg(long, default_value_t = 0.0)]
    w_adv: f32,

    /// Weight for discriminator multi-scale feature-matching loss (Stage 2).
    #[arg(long, default_value_t = 0.0)]
    w_fm: f32,

    /// Step to activate discriminator & adversarial losses.
    #[arg(long, default_value_t = 200)]
    gan_start_step: usize,

    /// Steps over which adversarial and feature-matching loss weights linearly ramp from 0 to 1.
    #[arg(long, default_value_t = 250)]
    gan_ramp_steps: usize,

    /// Discriminator learning rate multiplier relative to generator LR.
    #[arg(long, default_value_t = 0.5)]
    disc_lr_ratio: f64,
}

#[derive(Args, Debug)]
struct ValidateArgs {
    /// Explicit dataset directory (overrides DEPIXY_DATA_DIR and automatic discovery).
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Optional pre-extracted .dpxc clip cache directory.
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Checkpoint to evaluate ('latest' or integer step S).
    #[arg(long, default_value = "latest")]
    checkpoint: String,

    /// Directory containing checkpoints.
    #[arg(long, default_value = "out/checkpoints/default")]
    checkpoint_dir: PathBuf,

    /// Optional TensorBoard directory for logging validation scalars and sample grid.
    #[arg(long)]
    tb_dir: Option<PathBuf>,

    /// Number of validation batches to evaluate.
    #[arg(long, default_value_t = 4)]
    num_batches: usize,

    /// Clips per validation batch.
    #[arg(long, default_value_t = 2)]
    batch_size: usize,

    /// Consecutive frames per clip.
    #[arg(long, default_value_t = 5)]
    seq_len: usize,

    /// Spatial height & width (must be divisible by 8).
    #[arg(long, default_value_t = 256)]
    image_size: usize,

    /// Deterministic seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Disable FP16 mixed-precision (AMP) Tensor Core acceleration on CUDA.
    #[arg(long)]
    no_amp: bool,

    /// Micro-batches to accumulate per optimizer step.
    #[arg(long, default_value_t = 1)]
    grad_accum_steps: usize,

    /// Number of diverse validation batches to evaluate per validation step.
    #[arg(long, default_value_t = 8)]
    val_batches: usize,

    /// Optional masked PSNR gain target (dB) to stop cleanly after 2 consecutive validations.
    #[arg(long)]
    target_psnr_gain: Option<f32>,

    /// Base channel count C0 for `DepixyNet`.
    #[arg(long, default_value_t = 32)]
    base_channels: usize,

    /// Number of spatio-temporal attention blocks in `DepixyNet` bottleneck.
    #[arg(long, default_value_t = 2)]
    num_temporal_blocks: usize,

    /// Optional Stage 1 checkpoint file or directory to warm-start model weights (fresh step=1 optimizer).
    #[arg(long)]
    init_weights: Option<PathBuf>,

    /// Weight for 2nd-order Laplacian edge/detail loss inside & around masks (Stage 2).
    #[arg(long, default_value_t = 0.0)]
    w_laplacian: f32,

    /// Weight for LSGAN adversarial loss (Stage 2).
    #[arg(long, default_value_t = 0.0)]
    w_adv: f32,

    /// Weight for discriminator multi-scale feature-matching loss (Stage 2).
    #[arg(long, default_value_t = 0.0)]
    w_fm: f32,

    /// Step to activate discriminator & adversarial losses.
    #[arg(long, default_value_t = 200)]
    gan_start_step: usize,

    /// Steps over which adversarial and feature-matching loss weights linearly ramp from 0 to 1.
    #[arg(long, default_value_t = 250)]
    gan_ramp_steps: usize,

    /// Discriminator learning rate multiplier relative to generator LR.
    #[arg(long, default_value_t = 0.5)]
    disc_lr_ratio: f64,
}

#[derive(Args, Debug)]
struct PrepareCacheArgs {
    /// Explicit dataset directory (overrides DEPIXY_DATA_DIR and automatic discovery).
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Output directory for cached train/ and val/ .dpxc shards.
    #[arg(long, default_value = "out/clip-cache")]
    out_dir: PathBuf,

    /// Number of clean training clips to extract.
    #[arg(long, default_value_t = 2400)]
    num_train: usize,

    /// Number of clean validation clips to extract.
    #[arg(long, default_value_t = 64)]
    num_val: usize,

    /// Frames per extracted clip.
    #[arg(long, default_value_t = 5)]
    seq_len: usize,

    /// Downscale shortest spatial dimension to at most this size (after native mosaic filtering).
    #[arg(long, default_value_t = 256)]
    max_side: u32,

    /// Parallel extraction worker threads.
    #[arg(long, default_value_t = 12)]
    num_workers: usize,

    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Train(args) => {
            let tb_dir = args.tb_dir.unwrap_or_else(default_tb_dir);
            let model_config = DepixyModelConfig::new()
                .with_base_channels(args.base_channels)
                .with_num_temporal_blocks(args.num_temporal_blocks);
            let loss_config = DepixyLossConfig::default().with_w_laplacian(args.w_laplacian);
            let cfg = TrainConfig {
                data_dir: args.data_dir,
                cache_dir: args.cache_dir,
                amp_f16: cfg!(feature = "cuda") && !args.no_amp,
                checkpoint_dir: args.checkpoint_dir,
                tb_dir,
                resume: args.resume,
                max_steps: args.max_steps,
                batch_size: args.batch_size,
                seq_len: args.seq_len,
                image_size: args.image_size,
                lr: args.lr,
                warmup_steps: args.warmup_steps,
                lr_cycle_steps: args.lr_cycle_steps,
                log_every: args.log_every,
                val_every: args.val_every,
                checkpoint_every: args.checkpoint_every,
                tb_image_every: args.tb_image_every,
                keep_last_checkpoints: args.keep_last_checkpoints,
                seed: args.seed,
                grad_accum_steps: args.grad_accum_steps.max(1),
                val_batches: args.val_batches.max(1),
                target_psnr_gain: args.target_psnr_gain,
                init_weights: args.init_weights,
                w_adv: args.w_adv,
                w_fm: args.w_fm,
                gan_start_step: args.gan_start_step,
                gan_ramp_steps: args.gan_ramp_steps,
                disc_lr_ratio: args.disc_lr_ratio,
                model_config,
                loss_config,
                use_synthetic_for_test: false,
                num_workers: args.num_workers,
                run_id: "default".to_string(),
            };

            #[cfg(feature = "cuda")]
            {
                use burn::backend::{Autodiff, Cuda, cuda::CudaDevice};
                let device = CudaDevice::default();
                run_training::<Autodiff<Cuda>>(&cfg, &device)?;
            }

            #[cfg(not(feature = "cuda"))]
            {
                use burn::backend::{Autodiff, Flex, flex::FlexDevice};
                let device = FlexDevice;
                run_training::<Autodiff<Flex>>(&cfg, &device)?;
            }
        }
        Command::Validate(args) => {
            let cfg = ValidateConfig {
                data_dir: args.data_dir,
                cache_dir: args.cache_dir,
                amp_f16: cfg!(feature = "cuda") && !args.no_amp,
                checkpoint_dir: args.checkpoint_dir,
                checkpoint: args.checkpoint,
                tb_dir: args.tb_dir,
                num_batches: args.num_batches,
                batch_size: args.batch_size,
                seq_len: args.seq_len,
                image_size: args.image_size,
                seed: args.seed,
                loss_config: DepixyLossConfig::default(),
                use_synthetic_for_test: false,
            };

            #[cfg(feature = "cuda")]
            {
                use burn::backend::{Cuda, cuda::CudaDevice};
                let device = CudaDevice::default();
                run_validation::<Cuda>(&cfg, &device)?;
            }

            #[cfg(not(feature = "cuda"))]
            {
                use burn::backend::{Flex, flex::FlexDevice};
                let device = FlexDevice;
                run_validation::<Flex>(&cfg, &device)?;
            }
        }
        Command::PrepareCache(args) => {
            let dataset_dir = resolve_dataset_dir(args.data_dir.as_deref())?;
            let index = VideoIndex::scan(&dataset_dir, args.seed)?;
            eprintln!(
                "[depixy-cache] Building clip cache in '{}' from '{}' ({} train / {} val videos)",
                args.out_dir.display(),
                index.root.display(),
                index.train_videos.len(),
                index.val_videos.len()
            );
            let stats = build_clip_cache(
                &index,
                &args.out_dir,
                args.num_train,
                args.num_val,
                args.seq_len,
                args.max_side,
                args.num_workers,
                args.seed,
                &MosaicFilterConfig::default(),
            )?;
            println!(
                "out_dir={} train_written={} val_written={} attempts={} rejected={} decode_errors={}",
                stats.out_dir.display(),
                stats.train_written,
                stats.val_written,
                stats.attempts,
                stats.rejected_mosaic_or_static,
                stats.decode_errors
            );
        }
    }

    Ok(())
}
