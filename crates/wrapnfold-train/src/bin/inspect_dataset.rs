use std::path::PathBuf;

use anyhow::Result;
use burn::{data::dataset::Dataset, tensor::Device};
use rand::{SeedableRng, rngs::StdRng};
use wrapnfold_dataload::{ClusterLevel, load_train_test_split, train_batch_loader};

pub fn main() -> Result<()> {
    let data_folder = PathBuf::from(std::env::var("DATA_DIR").unwrap()).join("cath-dataset-nonredundant-S40");
    let mut rng = StdRng::seed_from_u64(42);

    let (train_dataset, test_dataset) = load_train_test_split(&data_folder, ClusterLevel::CAT, 0.9, &mut rng)?;
    
    println!("CAT clusters: Train = {} items; Test = {} items", train_dataset.len(), test_dataset.len());

    let (train_dataset, test_dataset) = load_train_test_split(data_folder.clone(), ClusterLevel::CATH, 0.9, &mut rng)?;
    println!("CATH clusters: Train = {} items; Test = {} items", train_dataset.len(), test_dataset.len());

    let train_loader = train_batch_loader(train_dataset, 32, 8, 512, 0.1, 0.6, 0.5, [0.5, 0.25, 0.25], Device::flex());

    for batch in train_loader.iter() {
        let batch = batch?;
        println!("Batch: {}", batch.batch_size);
    }

    Ok(())
}
