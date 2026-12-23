//! Sequence-guided flow-matching protein backbone folding model, losses, and metrics.

use burn::tensor::Device;

pub mod config;
pub mod domain;
pub mod items;
pub mod loss;
pub mod metrics;
pub mod model;
pub mod proteinchains;

pub use config::{WrapnfoldModelConfig, default_model_config};
pub use model::WrapnfoldModel;

/// Creates `WrapnfoldModel` using the hardcoded default (~250M-parameter) configuration.
pub fn create_model(device: &Device) -> WrapnfoldModel {
    let config = default_model_config();
    WrapnfoldModel::new(&config, device)
}
