use burn::{nn::loss::HuberLossConfig, tensor::Tensor};
use serde::{Deserialize, Serialize};

use crate::proteinchains::{ChainBackboneCoordinates, ChainBackboneDistances, DihedralAngleChain};

/// Losses shaped [B]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LossMetrics {
    pub geodesic_loss: Tensor<1>,
    pub distogram_loss: Tensor<1>,
    pub total_loss: Tensor<1>,
}

pub struct LossConfig {
    /// Geodesic loss power in [2.5, 4]
    pub geodesic_p: f32,
    /// Centrality weighting factor ~[0.5, 1.0]
    pub geodesic_alpha: f32,
    /// Distogram lambda factor for balancing geodesic and distogram losses
    pub distogram_lambda: f32,
    /// Distogram huber loss delta
    pub distogram_huber_delta: f32,
    /// Distance clamp ~[10, 30] Angstroms
    pub distogram_distance_clamp: f32,
}

pub fn compute_loss(prediction: &DihedralAngleChain, target_angles: &DihedralAngleChain, target_selfdistances: &ChainBackboneDistances, cfg: &LossConfig) -> LossMetrics {
    let geodesic_loss = compute_geodesic_loss(prediction, target_angles, cfg);
    let distogram_loss = compute_distogram_loss(prediction, target_selfdistances, cfg);
    let total_loss = geodesic_loss.clone() + cfg.distogram_lambda * distogram_loss.clone();
    LossMetrics {
        geodesic_loss,
        distogram_loss,
        total_loss,
    }
}

pub fn compute_geodesic_loss(prediction: &DihedralAngleChain, target: &DihedralAngleChain, cfg: &LossConfig) -> Tensor<1> {
    let n = prediction.angles.dims()[1];
    let i = Tensor::arange(1..(n as i64 + 1), &prediction.angles.device());
    let n_minus_i = i.clone().neg().add_scalar(n as i64);
    let min_dist = i.min_pair(n_minus_i).float();
    let weights = min_dist.powf_scalar(cfg.geodesic_alpha);
    weighted_geodesic_loss(prediction, target, weights.unsqueeze_dim(0), cfg)
}

pub fn weighted_geodesic_loss(prediction: &DihedralAngleChain, target: &DihedralAngleChain, weights: Tensor<2>, cfg: &LossConfig) -> Tensor<1> {
    let angular_difference = prediction - target;
    angular_difference.abs().powf_scalar(cfg.geodesic_p)  // [B, L - 1, 2]
      .sum_dim(-1)  // [B, L - 1, 1]
      .squeeze_dim(-1)  // [B, L - 1]
      .mul(weights)  // [B, L - 1]
      .sum_dim(-1) // [B, 1]
      .squeeze_dim(-1) // [B]
}

pub fn compute_distogram_loss(prediction: &DihedralAngleChain, d_target: &ChainBackboneDistances, cfg: &LossConfig) -> Tensor<1> {
    let d_pred = ChainBackboneCoordinates::from_torsion_angled_chain(prediction.clone()).squared_pairwise_distances();
    let huber_loss = HuberLossConfig::new(cfg.distogram_huber_delta).init();
    huber_loss.forward_residuals((d_target.distances.clone() - d_pred.distances).clamp_max(cfg.distogram_distance_clamp))
      .mean_dims(&[-1, -2]).squeeze_dims(&[-1, -2])
}