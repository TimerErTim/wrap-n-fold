use std::path::PathBuf;

use anyhow::Result;
use burn::tensor::Device;
use clap::{Args, Parser, Subcommand};
use wrapnfold_model::config::{LossConfig, WrapnfoldModelConfig};
use wrapnfold_train::{TrainConfig, run_training};

#[derive(Parser, Debug)]
#[command(
    name = "wrapnfold-train",
    about = "Sequence-guided flow-matching protein backbone folding trainer"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    Train(TrainArgs),
}

#[derive(Args, Debug)]
struct TrainArgs {
    #[arg(long, default_value = "data/cath-dataset-nonredundant-S40")]
    data_folder: PathBuf,

    #[arg(long, default_value = "out/checkpoints/default")]
    checkpoint_dir: PathBuf,

    #[arg(long, default_value = "out/tensorboard-logs")]
    log_dir: PathBuf,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    #[arg(long, default_value_t = 4)]
    batch_size: usize,

    #[arg(long, default_value_t = 1)]
    grad_accumulation: usize,

    #[arg(long, default_value_t = 512)]
    chain_length: usize,

    #[arg(long, default_value_t = 1000)]
    epochs: usize,

    #[arg(long, default_value_t = 1e-4)]
    lr: f64,

    #[arg(long, default_value_t = 1e-6)]
    min_lr: f64,

    #[arg(long, default_value_t = 500)]
    warmup_steps: usize,

    #[arg(long, default_value_t = 0.5)]
    grad_clip_norm: f32,

    #[arg(long, default_value_t = 0.1)]
    cfg_dropout_prob: f64,

    #[arg(long, default_value_t = 32)]
    inference_steps: usize,

    #[arg(long, default_value_t = 512)]
    max_valid_items: usize,

    #[arg(long, default_value_t = 0.5)]
    geodesic_lambda: f32,

    #[arg(long, default_value_t = 0.0)]
    distogram_lambda: f32,

    #[arg(long, default_value_t = 0.0)]
    clash_lambda: f32,

    #[arg(long)]
    resume: Option<usize>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Train(args) => {
            let cfg = TrainConfig {
                data_folder: args.data_folder,
                checkpoint_dir: args.checkpoint_dir,
                log_dir: args.log_dir,
                seed: args.seed,
                batch_size: args.batch_size,
                grad_accumulation: args.grad_accumulation,
                chain_length: args.chain_length,
                epochs: args.epochs,
                learning_rate: args.lr,
                min_lr: args.min_lr,
                warmup_steps: args.warmup_steps,
                grad_clip_norm: args.grad_clip_norm,
                cfg_dropout_prob: args.cfg_dropout_prob,
                inference_steps: args.inference_steps,
                max_valid_items: args.max_valid_items,
                resume: args.resume,
                model_config: WrapnfoldModelConfig::default(),
                loss_config: LossConfig::default()
                    .with_geodesic_lambda(args.geodesic_lambda)
                    .with_distogram_lambda(args.distogram_lambda)
                    .with_clash_lambda(args.clash_lambda),
            };
            let device = default_device();
            run_training(cfg, device)?;
        }
    }
    Ok(())
}

fn default_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        Device::cuda(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Device::flex()
    }
}
