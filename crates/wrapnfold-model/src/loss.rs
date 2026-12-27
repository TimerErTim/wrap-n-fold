use burn::{
    nn::loss::HuberLossConfig,
    tensor::{Bool, Int, Tensor},
};
use serde::{Deserialize, Serialize};

use crate::{
    config::LossConfig,
    domain::angular_difference,
    proteinchains::{
        ChainBackboneCoordinates, ChainBackboneDistances, DihedralAngleChain,
        atom_pair_mask_from_residue_mask,
    },
};

/// Per-sample basic losses shaped `[B]`, without velocity MSE or total loss.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasicLossMetrics {
    pub geodesic_loss: Tensor<1>,
    pub distogram_loss: Tensor<1>,
    pub clash_loss: Tensor<1>,
}

/// Per-sample step losses shaped `[B]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LossMetrics {
    pub velocity_mse_loss: Tensor<1>,
    pub geodesic_loss: Tensor<1>,
    pub distogram_loss: Tensor<1>,
    pub clash_loss: Tensor<1>,
    pub total_loss: Tensor<1>,
}

/// Computes velocity MSE loss against `target_velocity` plus endpoint losses on `implied_angles`.
pub fn compute_step_loss(
    pred_velocity: &Tensor<3>,
    target_velocity: &Tensor<3>,
    implied_angles: &DihedralAngleChain,
    target_angles: &DihedralAngleChain,
    target_distances: &ChainBackboneDistances,
    length_mask: &Tensor<2, Bool>,
    cfg: &LossConfig,
) -> LossMetrics {
    let velocity_mse_loss = compute_velocity_mse_loss(pred_velocity, target_velocity, length_mask);
    let endpoint = compute_basic_loss(
        implied_angles,
        target_angles,
        target_distances,
        length_mask,
        cfg,
    );
    let mut total_loss = velocity_mse_loss.clone();
    if cfg.geodesic_lambda != 0.0 {
        total_loss = total_loss + endpoint.geodesic_loss.clone() * cfg.geodesic_lambda;
    }
    if cfg.distogram_lambda != 0.0 {
        total_loss = total_loss + endpoint.distogram_loss.clone() * cfg.distogram_lambda;
    }
    if cfg.clash_lambda != 0.0 {
        total_loss = total_loss + endpoint.clash_loss.clone() * cfg.clash_lambda;
    }
    LossMetrics {
        velocity_mse_loss,
        geodesic_loss: endpoint.geodesic_loss,
        distogram_loss: endpoint.distogram_loss,
        clash_loss: endpoint.clash_loss,
        total_loss,
    }
}

/// Masked per-sample wrapped torus MSE between predicted and target angular velocities.
pub fn compute_velocity_mse_loss(
    pred_velocity: &Tensor<3>,
    target_velocity: &Tensor<3>,
    length_mask: &Tensor<2, Bool>,
) -> Tensor<1> {
    let mask_f = length_mask.clone().float();
    let count = mask_f.clone().sum_dim(1).squeeze_dim::<1>(1).clamp_min(1.0);
    let sq_err = angular_difference(pred_velocity.clone(), target_velocity.clone())
        .powf_scalar(2.0)
        .sum_dim(2)
        .squeeze_dim::<2>(2);
    (sq_err * mask_f).sum_dim(1).squeeze_dim::<1>(1) / count
}

pub fn compute_basic_loss(
    prediction: &DihedralAngleChain,
    target_angles: &DihedralAngleChain,
    target_distances: &ChainBackboneDistances,
    length_mask: &Tensor<2, Bool>,
    cfg: &LossConfig,
) -> BasicLossMetrics {
    let geodesic_loss = compute_geodesic_loss(prediction, target_angles, length_mask, cfg);
    let pred_coords = ChainBackboneCoordinates::from_torsion_angled_chain(prediction.clone());
    let pred_distances = pred_coords.pairwise_distances();
    let distogram_loss =
        compute_distogram_loss_from_distances(&pred_distances, target_distances, length_mask, cfg);
    let clash_loss = compute_clash_loss_from_distances(&pred_distances, length_mask, cfg);
    BasicLossMetrics {
        geodesic_loss,
        distogram_loss,
        clash_loss,
    }
}

pub fn compute_geodesic_loss(
    prediction: &DihedralAngleChain,
    target: &DihedralAngleChain,
    length_mask: &Tensor<2, Bool>,
    cfg: &LossConfig,
) -> Tensor<1> {
    let [b, l] = length_mask.dims();
    let device = prediction.angles.device();
    let mask_f = length_mask.clone().float();

    // Centrality weights computed against each sample's true length
    let i = Tensor::<1, Int>::arange(1..(l as i64 + 1), &device)
        .float()
        .unsqueeze_dim::<2>(0)
        .repeat_dim(0, b);
    let lengths = mask_f.clone().sum_dim(1); // [B, 1]
    let n_minus_i = (lengths - i.clone()).clamp_min(1.0);
    let weights = i.min_pair(n_minus_i).powf_scalar(cfg.geodesic_alpha) * mask_f;

    weighted_geodesic_loss(prediction, target, weights, cfg)
}

pub fn weighted_geodesic_loss(
    prediction: &DihedralAngleChain,
    target: &DihedralAngleChain,
    weights: Tensor<2>,
    cfg: &LossConfig,
) -> Tensor<1> {
    let weight_sum = weights.clone().sum_dim(1).squeeze_dim::<1>(1).clamp_min(1e-6);
    let angular_diff = prediction - target;
    let per_res = angular_diff
        .abs()
        .powf_scalar(cfg.geodesic_p)
        .sum_dim(2)
        .squeeze_dim::<2>(2);
    (per_res * weights).sum_dim(1).squeeze_dim::<1>(1) / weight_sum
}

pub fn compute_distogram_loss(
    prediction: &DihedralAngleChain,
    d_target: &ChainBackboneDistances,
    length_mask: &Tensor<2, Bool>,
    cfg: &LossConfig,
) -> Tensor<1> {
    let d_pred = ChainBackboneCoordinates::from_torsion_angled_chain(prediction.clone())
        .pairwise_distances();
    compute_distogram_loss_from_distances(&d_pred, d_target, length_mask, cfg)
}

fn compute_distogram_loss_from_distances(
    d_pred: &ChainBackboneDistances,
    d_target: &ChainBackboneDistances,
    length_mask: &Tensor<2, Bool>,
    cfg: &LossConfig,
) -> Tensor<1> {
    let pair_mask = atom_pair_mask_from_residue_mask(length_mask);
    let pair_count = pair_mask.clone().sum_dims(&[-1, -2]).squeeze_dims::<1>(&[-1, -2]).clamp_min(1.0);

    let pred_clamped = d_pred.distances.clone().clamp(0.0, cfg.distogram_distance_clamp);
    let target_clamped = d_target.distances.clone().clamp(0.0, cfg.distogram_distance_clamp);

    let huber = HuberLossConfig::new(cfg.distogram_huber_delta).init();
    let per_pair = huber.forward_residuals(target_clamped - pred_clamped) * pair_mask;
    per_pair.sum_dims(&[-1, -2]).squeeze_dims::<1>(&[-1, -2]) / pair_count
}

fn compute_clash_loss_from_distances(
    d_pred: &ChainBackboneDistances,
    length_mask: &Tensor<2, Bool>,
    cfg: &LossConfig,
) -> Tensor<1> {
    let [_, num_atoms, _] = d_pred.distances.dims();
    let device = d_pred.distances.device();
    let pair_mask = atom_pair_mask_from_residue_mask(length_mask);

    // Exclude bonded and adjacent atoms (|i - j| <= 3)
    let idx = Tensor::<1, Int>::arange(0..num_atoms as i64, &device);
    let diff = (idx.clone().unsqueeze_dim::<2>(1) - idx.unsqueeze_dim::<2>(0)).abs();
    let non_bonded = diff.greater_elem(3).float().unsqueeze_dim::<3>(0);

    let valid_mask = pair_mask * non_bonded;
    let valid_count = valid_mask
        .clone()
        .sum_dims(&[-1, -2])
        .squeeze_dims::<1>(&[-1, -2])
        .clamp_min(1.0);

    let overlap = (d_pred.distances.clone().neg().add_scalar(cfg.clash_threshold)).clamp_min(0.0);
    (overlap.powf_scalar(2.0) * valid_mask)
        .sum_dims(&[-1, -2])
        .squeeze_dims::<1>(&[-1, -2])
        / valid_count
}
