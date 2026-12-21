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

    #[arg(long, default_value = "out/tensorboard-logs")]
    log_dir: PathBuf,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    #[arg(long, default_value_t = 4)]
    batch_size: usize,

    #[arg(long, default_value_t = 128)]
    chain_length: usize,

    #[arg(long, default_value_t = 10)]
    epochs: usize,

    #[arg(long, default_value_t = 3e-4)]
    lr: f64,

    #[arg(long, default_value_t = 10)]
    log_every: usize,

    #[arg(long, default_value_t = 0.1)]
    cfg_dropout_prob: f64,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Train(args) => {
            let model_config =
                WrapnfoldModelConfig::default().with_cfg_dropout_prob(args.cfg_dropout_prob);
            let cfg = TrainConfig {
                data_folder: args.data_folder,
                log_dir: args.log_dir,
                seed: args.seed,
                batch_size: args.batch_size,
                chain_length: args.chain_length,
                epochs: args.epochs,
                learning_rate: args.lr,
                log_every: args.log_every,
                model_config,
                loss_config: LossConfig::default(),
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
