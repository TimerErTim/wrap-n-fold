use burn::tensor::backend::Backend;
use burn::tensor::{ElementConversion, Tensor};
use serde::{Deserialize, Serialize};

use crate::config::DepixyLossConfig;

/// Composite loss breakdown (`Tensor<B, 1>` scalars of shape `[1]`).
#[derive(Debug, Clone)]
pub struct DepixyLossBreakdown<B: Backend> {
    pub total: Tensor<B, 1>,
    pub masked: Tensor<B, 1>,
    pub unmasked: Tensor<B, 1>,
    pub grad: Tensor<B, 1>,
    pub temporal: Tensor<B, 1>,
    pub laplacian: Tensor<B, 1>,
}

/// Evaluation metrics computed on clamped predictions in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DepixyMetrics {
    pub psnr_masked_pred: f32,
    pub psnr_masked_input: f32,
    pub psnr_masked_gain: f32,
    pub psnr_unmasked_pred: f32,
    pub psnr_unmasked_vs_input: f32,
    pub l1_masked_pred: f32,
    pub l1_masked_input: f32,
    pub temporal_consistency_error: f32,
    pub temporal_flicker_ratio: f32,
}

/// Computes the composite spatio-temporal training loss over **unclamped** `raw_reconstructed`.
///
/// Shapes:
/// - `raw_reconstructed`: `[B, T, 3, H, W]`
fn spatial_grad_l1<B: Backend>(
    pred: &Tensor<B, 5>,
    target: &Tensor<B, 5>,
    masks: &Tensor<B, 5>,
    step: usize,
    device: &B::Device,
) -> Tensor<B, 1> {
    let [_, _, _, h, w] = pred.dims();
    let axis_grad = |dim: usize, len: usize| -> Tensor<B, 1> {
        if len <= step {
            return Tensor::<B, 1>::zeros([1], device);
        }
        let d_pred =
            pred.clone().slice_dim(dim, step..len) - pred.clone().slice_dim(dim, 0..len - step);
        let d_targ =
            target.clone().slice_dim(dim, step..len) - target.clone().slice_dim(dim, 0..len - step);
        let mask = masks
            .clone()
            .slice_dim(dim, step..len)
            .max_pair(masks.clone().slice_dim(dim, 0..len - step));
        let denom = mask.clone().sum().mul_scalar(3.0).add_scalar(1e-6);
        ((d_pred - d_targ).abs() * mask).sum() / denom
    };
    axis_grad(4, w) + axis_grad(3, h)
}

fn interior_and_neighbors<B: Backend>(t: &Tensor<B, 5>, h: usize, w: usize) -> [Tensor<B, 5>; 5] {
    [
        t.clone().slice_dim(3, 1..h - 1).slice_dim(4, 1..w - 1),
        t.clone().slice_dim(3, 0..h - 2).slice_dim(4, 1..w - 1),
        t.clone().slice_dim(3, 2..h).slice_dim(4, 1..w - 1),
        t.clone().slice_dim(3, 1..h - 1).slice_dim(4, 0..w - 2),
        t.clone().slice_dim(3, 1..h - 1).slice_dim(4, 2..w),
    ]
}

fn spatial_laplacian_l1<B: Backend>(
    pred: &Tensor<B, 5>,
    target: &Tensor<B, 5>,
    masks: &Tensor<B, 5>,
    device: &B::Device,
) -> Tensor<B, 1> {
    let [_, _, _, h, w] = pred.dims();
    if h < 3 || w < 3 {
        return Tensor::<B, 1>::zeros([1], device);
    }
    let [pc, pu, pd, pl, pr] = interior_and_neighbors(pred, h, w);
    let [tc, tu, td, tl, tr] = interior_and_neighbors(target, h, w);
    let [mc, mu, md, ml, mr] = interior_and_neighbors(masks, h, w);
    let lap_pred = pu + pd + pl + pr - pc.mul_scalar(4.0);
    let lap_targ = tu + td + tl + tr - tc.mul_scalar(4.0);
    let mask_lap = mc.max_pair(mu).max_pair(md).max_pair(ml).max_pair(mr);
    let denom = mask_lap.clone().sum().mul_scalar(3.0).add_scalar(1e-6);
    ((lap_pred - lap_targ).abs() * mask_lap).sum() / denom
}

/// - `targets`: `[B, T, 3, H, W]`
/// - `masks`: `[B, T, 1, H, W]` in `[0.0, 1.0]`
pub fn compute_depixy_loss<B: Backend>(
    raw_reconstructed: &Tensor<B, 5>,
    targets: &Tensor<B, 5>,
    masks: &Tensor<B, 5>,
    cfg: &DepixyLossConfig,
) -> DepixyLossBreakdown<B> {
    let device = raw_reconstructed.device();
    let [_, t, _, _h, _w] = raw_reconstructed.dims();

    // 1. Masked Charbonnier + MSE hybrid reconstruction loss (emphasizes sharp anime line art inside blocks)
    let diff = raw_reconstructed.clone() - targets.clone();
    let eps2 = cfg.charbonnier_eps * cfg.charbonnier_eps;
    let diff2 = diff.clone() * diff.clone();
    let charbonnier = (diff2.clone() + eps2).sqrt();
    let masked_err = charbonnier + diff2.mul_scalar(0.5);
    let mask_denom = masks.clone().sum().mul_scalar(3.0).add_scalar(1e-6);
    let masked = (masked_err * masks.clone()).sum() / mask_denom;

    // 2. Unmasked L1 identity preservation loss
    let inv_masks = masks.clone().neg().add_scalar(1.0);
    let unmasked_denom = inv_masks.clone().sum().mul_scalar(3.0).add_scalar(1e-6);
    let unmasked = (diff.abs() * inv_masks).sum() / unmasked_denom;

    // 3. Multi-scale spatial gradient loss (1px fine edges + 2px stroke coherence, seam-free via max_pair)
    let grad1 = spatial_grad_l1(raw_reconstructed, targets, masks, 1, &device);
    let grad2 = spatial_grad_l1(raw_reconstructed, targets, masks, 2, &device);
    let grad = grad1.mul_scalar(0.6) + grad2.mul_scalar(0.4);

    // 4. Temporal consistency loss across consecutive frames
    let temporal = if t >= 2 {
        let dt_pred = raw_reconstructed.clone().slice_dim(1, 1..t)
            - raw_reconstructed.clone().slice_dim(1, 0..t - 1);
        let dt_targ = targets.clone().slice_dim(1, 1..t) - targets.clone().slice_dim(1, 0..t - 1);
        let mask_pair = masks
            .clone()
            .slice_dim(1, 1..t)
            .max_pair(masks.clone().slice_dim(1, 0..t - 1));
        let denom_t = mask_pair.clone().sum().mul_scalar(3.0).add_scalar(1e-6);
        ((dt_pred - dt_targ).abs() * mask_pair).sum() / denom_t
    } else {
        Tensor::<B, 1>::zeros([1], &device)
    };

    let laplacian = if cfg.w_laplacian > 0.0 {
        spatial_laplacian_l1(raw_reconstructed, targets, masks, &device)
    } else {
        Tensor::<B, 1>::zeros([1], &device)
    };

    let mut total = masked.clone().mul_scalar(cfg.w_masked)
        + unmasked.clone().mul_scalar(cfg.w_unmasked)
        + grad.clone().mul_scalar(cfg.w_grad)
        + temporal.clone().mul_scalar(cfg.w_temporal);
    if cfg.w_laplacian > 0.0 {
        total = total + laplacian.clone().mul_scalar(cfg.w_laplacian);
    }

    DepixyLossBreakdown {
        total,
        masked,
        unmasked,
        grad,
        temporal,
        laplacian,
    }
}

fn mse_to_psnr(mse: f32) -> f32 {
    10.0 * (1.0 / mse.max(1e-10)).log10()
}

/// Computes scalar evaluation metrics on clamped `reconstructed` in `[0.0, 1.0]`.
pub fn compute_depixy_metrics<B: Backend>(
    reconstructed: &Tensor<B, 5>,
    inputs: &Tensor<B, 5>,
    targets: &Tensor<B, 5>,
    masks: &Tensor<B, 5>,
) -> DepixyMetrics {
    let pred = reconstructed.clone().clamp(0.0, 1.0);
    let [_, t, _, _, _] = pred.dims();

    let mask_denom = masks.clone().sum().mul_scalar(3.0).add_scalar(1e-6);
    let inv_masks = masks.clone().neg().add_scalar(1.0);
    let unmasked_denom = inv_masks.clone().sum().mul_scalar(3.0).add_scalar(1e-6);

    let err_pred = pred.clone() - targets.clone();
    let err_input = inputs.clone() - targets.clone();
    let err_pred_vs_in = pred.clone() - inputs.clone();

    let mse_masked_pred: f32 = ((err_pred.clone() * err_pred.clone() * masks.clone()).sum()
        / mask_denom.clone())
    .into_scalar()
    .elem();
    let mse_masked_input: f32 = ((err_input.clone() * err_input.clone() * masks.clone()).sum()
        / mask_denom.clone())
    .into_scalar()
    .elem();

    let l1_masked_pred: f32 = ((err_pred.clone().abs() * masks.clone()).sum() / mask_denom.clone())
        .into_scalar()
        .elem();
    let l1_masked_input: f32 = ((err_input.abs() * masks.clone()).sum() / mask_denom)
        .into_scalar()
        .elem();

    let mse_unmasked_pred: f32 = ((err_pred.clone() * err_pred * inv_masks.clone()).sum()
        / unmasked_denom.clone())
    .into_scalar()
    .elem();
    let mse_unmasked_vs_input: f32 = ((err_pred_vs_in.clone() * err_pred_vs_in * inv_masks).sum()
        / unmasked_denom)
        .into_scalar()
        .elem();

    let psnr_masked_pred = mse_to_psnr(mse_masked_pred);
    let psnr_masked_input = mse_to_psnr(mse_masked_input);
    let psnr_masked_gain = psnr_masked_pred - psnr_masked_input;
    let psnr_unmasked_pred = mse_to_psnr(mse_unmasked_pred);
    let psnr_unmasked_vs_input = mse_to_psnr(mse_unmasked_vs_input);

    let (temporal_consistency_error, temporal_flicker_ratio) = if t >= 2 {
        let dt_pred = pred.clone().slice_dim(1, 1..t) - pred.slice_dim(1, 0..t - 1);
        let dt_targ = targets.clone().slice_dim(1, 1..t) - targets.clone().slice_dim(1, 0..t - 1);
        let mask_pair = masks
            .clone()
            .slice_dim(1, 1..t)
            .max_pair(masks.clone().slice_dim(1, 0..t - 1));
        let denom_t = mask_pair.clone().sum().mul_scalar(3.0).add_scalar(1e-6);

        let tce: f32 = (((dt_pred.clone() - dt_targ.clone()).abs() * mask_pair.clone()).sum()
            / denom_t.clone())
        .into_scalar()
        .elem();

        // Masked standard deviation of temporal deltas
        let mean_p = (dt_pred.clone() * mask_pair.clone()).sum() / denom_t.clone();
        let mean_t = (dt_targ.clone() * mask_pair.clone()).sum() / denom_t.clone();
        let diff_p = dt_pred - mean_p.reshape([1, 1, 1, 1, 1]);
        let diff_t = dt_targ - mean_t.reshape([1, 1, 1, 1, 1]);
        let var_p: f32 = ((diff_p.clone() * diff_p * mask_pair.clone()).sum() / denom_t.clone())
            .into_scalar()
            .elem();
        let var_t: f32 = ((diff_t.clone() * diff_t * mask_pair).sum() / denom_t)
            .into_scalar()
            .elem();
        let flicker_ratio = var_p.max(0.0).sqrt() / (var_t.max(0.0).sqrt() + 1e-6);

        (tce, flicker_ratio)
    } else {
        (0.0, 1.0)
    };

    DepixyMetrics {
        psnr_masked_pred,
        psnr_masked_input,
        psnr_masked_gain,
        psnr_unmasked_pred,
        psnr_unmasked_vs_input,
        l1_masked_pred,
        l1_masked_input,
        temporal_consistency_error,
        temporal_flicker_ratio,
    }
}
