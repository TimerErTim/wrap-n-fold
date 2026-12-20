//! Training, checkpointing, and validation utilities for `wrapnfold`.

use std::path::PathBuf;

use burn::{tensor::Device, train::{EarlyStoppingStrategy, SupervisedTraining}};
use rand::{SeedableRng, rngs::StdRng};
use wrapnfold_dataload::{load_train_test_split, train_batch_loader};
use wrapnfold_model::model::WrapnfoldModel;
mod logger;

pub struct TrainConfig {
    data_folder: PathBuf,
    checkpoint_folder: PathBuf,
    seed: u64,
    batch_size: usize,
    gradient_accumulation: usize,
    chain_length: usize,
}

pub fn run_training(config: TrainConfig, device: Device) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(config.seed);
    let model = WrapnfoldModel::new(&device);

    let (train, test) = load_train_test_split(config.data_folder, 
        wrapnfold_dataload::ClusterLevel::CATH, 0.8, &mut rng)?;

    let mut training = SupervisedTraining::new(
        config.checkpoint_folder, 
        train_batch_loader(train, config.seed, config.batch_size, config.chain_length, device), 
        dataloader_valid
    ).num_epochs(10000)
    .early_stopping(EarlyStoppingStrategy::);

    if config.gradient_accumulation > 1 {
        training = training.grads_accumulation(config.gradient_accumulation);
    }

    Ok(())
}