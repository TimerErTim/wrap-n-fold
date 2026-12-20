//! Spatio-temporal anime video depixelizer model, losses, and metrics.

pub mod config;
pub mod items;
pub mod loss;
pub mod model;
pub mod proteinchains;
pub mod domain;

pub use loss::{DepixyLossBreakdown, DepixyMetrics, compute_depixy_loss, compute_depixy_metrics};
