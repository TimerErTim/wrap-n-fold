use burn::backend::{Autodiff, Flex};
use burn::tensor::{Distribution, ElementConversion, Tensor, TensorData, backend::Backend};
use depixy_model::{
    DepixyLossConfig, DepixyModelConfig, DepixyNet, PatchDiscriminator, compute_depixy_loss,
    compute_depixy_metrics, compute_discriminator_lsgan_loss, compute_feature_matching_loss,
    compute_generator_lsgan_loss, partition_spatiotemporal_windows, select_window_size,
    temporal_shift_5d, unpartition_spatiotemporal_windows,
};

type CpuBackend = Flex;
type CpuAutodiffBackend = Autodiff<Flex>;

fn assert_grad_finite_nonzero<B: burn::tensor::backend::AutodiffBackend, const D: usize>(
    name: &str,
    param: &burn::module::Param<Tensor<B, D>>,
    grads: &B::Gradients,
) {
    let grad = param
        .val()
        .grad(grads)
        .unwrap_or_else(|| panic!("missing gradient for {name}"));
    let data = grad.into_data();
    let vals = data
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap_or_else(|e| panic!("failed to read gradient for {name}: {e:?}"));
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "non-finite gradient detected for {name}"
    );
    let max_abs = vals.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    assert!(
        max_abs > 0.0,
        "zero gradient detected for {name} (max_abs={max_abs})"
    );
}

fn make_synthetic_batch<B: Backend>(
    b: usize,
    t: usize,
    h: usize,
    w: usize,
    device: &B::Device,
) -> (Tensor<B, 5>, Tensor<B, 5>, Tensor<B, 5>) {
    let mut target_data = vec![0.0_f32; b * t * 3 * h * w];
    let mut input_data = vec![0.0_f32; b * t * 3 * h * w];
    let mut mask_data = vec![0.0_f32; b * t * h * w];

    for bi in 0..b {
        for ti in 0..t {
            let shift = (ti as f32) * 0.03 + (bi as f32) * 0.05;
            for y in 0..h {
                for x in 0..w {
                    let fx = x as f32 / w as f32;
                    let fy = y as f32 / h as f32;
                    let in_mask = y >= h / 4 && y < (3 * h) / 4 && x >= w / 4 && x < (3 * w) / 4;
                    let m = if in_mask { 1.0 } else { 0.0 };

                    let m_idx = ((bi * t + ti) * h + y) * w + x;
                    mask_data[m_idx] = m;

                    let r = (0.2 + 0.6 * ((fx + shift) * std::f32::consts::PI).sin().abs())
                        .clamp(0.0, 1.0);
                    let g = (0.15 + 0.7 * ((fy + shift) * std::f32::consts::PI).cos().abs())
                        .clamp(0.0, 1.0);
                    let bl = (0.25 + 0.5 * (fx * fy + shift).fract()).clamp(0.0, 1.0);

                    let channels = [r, g, bl];
                    for (ci, &tv) in channels.iter().enumerate() {
                        let idx = (((bi * t + ti) * 3 + ci) * h + y) * w + x;
                        target_data[idx] = tv;
                        // Degrade inside mask toward flat gray block
                        input_data[idx] = if in_mask { 0.5 } else { tv };
                    }
                }
            }
        }
    }

    let inputs = Tensor::<B, 5>::from_data(TensorData::new(input_data, [b, t, 3, h, w]), device);
    let targets = Tensor::<B, 5>::from_data(TensorData::new(target_data, [b, t, 3, h, w]), device);
    let masks = Tensor::<B, 5>::from_data(TensorData::new(mask_data, [b, t, 1, h, w]), device);
    (inputs, targets, masks)
}

#[test]
fn config_defaults_and_serde_roundtrip() {
    let model_cfg = DepixyModelConfig::default();
    assert_eq!(model_cfg.base_channels, 32);
    assert_eq!(model_cfg.num_groups, 8);
    assert!((model_cfg.leaky_relu_slope - 0.1).abs() < 1e-9);
    assert_eq!(model_cfg.se_reduction, 4);
    assert_eq!(model_cfg.num_temporal_blocks, 2);

    let json = serde_json::to_string(&model_cfg).expect("serialize model config");
    let decoded: DepixyModelConfig = serde_json::from_str(&json).expect("deserialize model config");
    assert_eq!(decoded.base_channels, model_cfg.base_channels);
    assert_eq!(decoded.num_groups, model_cfg.num_groups);

    let loss_cfg = DepixyLossConfig::default();
    assert!((loss_cfg.w_masked - 1.0).abs() < 1e-6);
    assert!((loss_cfg.w_unmasked - 0.25).abs() < 1e-6);
    assert!((loss_cfg.w_grad - 0.20).abs() < 1e-6);
    assert!((loss_cfg.w_temporal - 0.35).abs() < 1e-6);
    assert!((loss_cfg.charbonnier_eps - 1e-3).abs() < 1e-6);
}

#[test]
fn cpu_forward_shapes_unclamped_clamped_and_blended() {
    let device = Default::default();
    CpuBackend::seed(&device, 42);

    let cfg = DepixyModelConfig::new().with_base_channels(16);
    let model = DepixyNet::<CpuBackend>::new(&cfg, &device);

    let (b, t, h, w) = (2, 3, 32, 32);
    let (inputs, _targets, masks) = make_synthetic_batch::<CpuBackend>(b, t, h, w, &device);

    let out = model.forward(inputs.clone(), masks.clone());
    assert_eq!(out.raw_reconstructed.dims(), [b, t, 3, h, w]);
    assert_eq!(out.reconstructed.dims(), [b, t, 3, h, w]);
    assert_eq!(out.blended.dims(), [b, t, 3, h, w]);

    // Near-zero head init means raw_reconstructed starts near identity
    let init_delta = (out.raw_reconstructed.clone() - inputs.clone()).abs();
    let mean_init_delta: f32 = init_delta.clone().mean().into_scalar().elem();
    let max_init_delta: f32 = init_delta.clone().max().into_scalar().elem();
    let inv_masks_init = masks.clone().neg().add_scalar(1.0);
    let unmasked_init_delta: f32 = ((init_delta * inv_masks_init.clone()).sum()
        / inv_masks_init.sum().mul_scalar(3.0).add_scalar(1e-6))
    .into_scalar()
    .elem();
    assert!(
        mean_init_delta < 0.01,
        "expected mean initial residual delta < 0.01, got {mean_init_delta}"
    );
    assert!(
        unmasked_init_delta < 0.01,
        "expected unmasked mean initial residual delta < 0.01, got {unmasked_init_delta}"
    );
    assert!(
        max_init_delta < 0.08,
        "expected small initial residual delta < 0.08, got {max_init_delta}"
    );

    // Clamped output must lie strictly inside [0.0, 1.0] even on extreme 0.0 / 1.0 boundary inputs
    let boundary_inputs = Tensor::<CpuBackend, 5>::random(
        [1, 2, 3, 32, 32],
        Distribution::Uniform(0.0, 1.0),
        &device,
    )
    .round(); // exact 0.0 and 1.0 values
    let boundary_masks = Tensor::<CpuBackend, 5>::ones([1, 2, 1, 32, 32], &device);
    let boundary_out = model.forward(boundary_inputs, boundary_masks);
    let min_val: f32 = boundary_out
        .reconstructed
        .clone()
        .min()
        .into_scalar()
        .elem();
    let max_val: f32 = boundary_out
        .reconstructed
        .clone()
        .max()
        .into_scalar()
        .elem();
    assert!(
        min_val >= 0.0 && max_val <= 1.0,
        "reconstructed out of [0,1]: [{min_val}, {max_val}]"
    );

    // Blended must equal inputs exactly where mask == 0.0
    let inv_masks = masks.clone().neg().add_scalar(1.0);
    let unmasked_diff: f32 = ((out.blended - inputs) * inv_masks)
        .abs()
        .max()
        .into_scalar()
        .elem();
    assert!(
        unmasked_diff < 1e-6,
        "blended modified unmasked pixels: max diff = {unmasked_diff}"
    );
}

#[test]
fn cpu_loss_decomposition_and_metrics() {
    let device = Default::default();
    let cfg = DepixyLossConfig::default();

    let (b, t, h, w) = (1, 3, 16, 16);
    let (inputs, targets, masks) = make_synthetic_batch::<CpuBackend>(b, t, h, w, &device);

    // Case 1: Prediction == targets everywhere -> masked ≈ eps, unmasked == 0, grad == 0, temporal == 0
    let perfect_loss = compute_depixy_loss(&targets, &targets, &masks, &cfg);
    let m_val: f32 = perfect_loss.masked.into_scalar().elem();
    let u_val: f32 = perfect_loss.unmasked.into_scalar().elem();
    let g_val: f32 = perfect_loss.grad.into_scalar().elem();
    let t_val: f32 = perfect_loss.temporal.into_scalar().elem();
    assert!((m_val - cfg.charbonnier_eps).abs() < 1e-4, "masked={m_val}");
    assert!(u_val < 1e-6, "unmasked={u_val}");
    assert!(g_val < 1e-6, "grad={g_val}");
    assert!(t_val < 1e-6, "temporal={t_val}");

    // Case 2: Error only inside mask (`inputs` has error only inside mask)
    let masked_only_loss = compute_depixy_loss(&inputs, &targets, &masks, &cfg);
    let m2: f32 = masked_only_loss.masked.clone().into_scalar().elem();
    let u2: f32 = masked_only_loss.unmasked.clone().into_scalar().elem();
    let g2: f32 = masked_only_loss.grad.clone().into_scalar().elem();
    let tot2: f32 = masked_only_loss.total.clone().into_scalar().elem();
    let t2: f32 = masked_only_loss.temporal.clone().into_scalar().elem();
    assert!(m2 > 0.05, "expected positive masked loss, got {m2}");
    assert!(u2 < 1e-6, "expected zero unmasked loss, got {u2}");
    assert!(g2 > 0.01, "expected positive grad loss, got {g2}");
    let expected_tot =
        cfg.w_masked * m2 + cfg.w_unmasked * u2 + cfg.w_grad * g2 + cfg.w_temporal * t2;
    assert!(
        (tot2 - expected_tot).abs() < 1e-5,
        "total={tot2} != weighted sum={expected_tot}"
    );

    // Case 3: Metrics check on improved prediction vs degraded input
    let improved = inputs.clone() * 0.3 + targets.clone() * 0.7;
    let metrics = compute_depixy_metrics(&improved, &inputs, &targets, &masks);
    assert!(
        metrics.psnr_masked_pred > metrics.psnr_masked_input,
        "expected pred PSNR ({}) > input PSNR ({})",
        metrics.psnr_masked_pred,
        metrics.psnr_masked_input
    );
    assert!(metrics.psnr_masked_gain > 0.0);
    assert!(metrics.l1_masked_pred < metrics.l1_masked_input);
    assert!(metrics.psnr_unmasked_pred > 80.0);
    assert!(metrics.temporal_consistency_error < 0.05);

    // Case 4: Flickering prediction degrades temporal consistency error & flicker ratio
    let flicker_offset = Tensor::<CpuBackend, 5>::from_data(
        TensorData::new(
            (0..b * t * 3 * h * w)
                .map(|i| {
                    let ti = (i / (3 * h * w)) % t;
                    if ti % 2 == 0 { 0.2 } else { -0.2 }
                })
                .collect::<Vec<f32>>(),
            [b, t, 3, h, w],
        ),
        &device,
    );
    let flickering = (targets.clone() + flicker_offset).clamp(0.0, 1.0);
    let flicker_metrics = compute_depixy_metrics(&flickering, &inputs, &targets, &masks);
    assert!(
        flicker_metrics.temporal_consistency_error > 0.2,
        "expected large temporal error, got {}",
        flicker_metrics.temporal_consistency_error
    );
    assert!(
        flicker_metrics.temporal_flicker_ratio > 2.0,
        "expected flicker ratio > 2, got {}",
        flicker_metrics.temporal_flicker_ratio
    );
}

#[test]
fn cpu_autodiff_gradient_flow_all_stages() {
    let device = Default::default();
    CpuAutodiffBackend::seed(&device, 123);

    let cfg = DepixyModelConfig::new().with_base_channels(16);
    let loss_cfg = DepixyLossConfig::default();
    let model = DepixyNet::<CpuAutodiffBackend>::new(&cfg, &device);

    let (inputs, targets, masks) =
        make_synthetic_batch::<CpuAutodiffBackend>(1, 3, 32, 32, &device);
    let out = model.forward(inputs, masks.clone());
    let loss = compute_depixy_loss(&out.raw_reconstructed, &targets, &masks, &loss_cfg);

    let loss_scalar: f32 = loss.total.clone().into_scalar().elem();
    assert!(loss_scalar.is_finite() && loss_scalar > 0.0);

    let grads = loss.total.backward();

    // Verify gradient flow through every stage of the U-Net
    assert_grad_finite_nonzero("stem_conv.weight", &model.stem_conv.weight, &grads);
    assert_grad_finite_nonzero(
        "enc1_res1.conv1.weight",
        &model.enc1_res1.conv1.weight,
        &grads,
    );
    assert_grad_finite_nonzero("enc2_se.fc1.weight", &model.enc2_se.fc1.weight, &grads);
    assert_grad_finite_nonzero("down3.conv.weight", &model.down3.conv.weight, &grads);
    assert_grad_finite_nonzero(
        "temporal_blocks[0].spatial_res.conv1.weight",
        &model.temporal_blocks[0].spatial_res.conv1.weight,
        &grads,
    );
    assert_grad_finite_nonzero(
        "temporal_blocks[0].qkv.weight",
        &model.temporal_blocks[0].qkv.weight,
        &grads,
    );
    assert_grad_finite_nonzero(
        "temporal_blocks[1].proj.weight",
        &model.temporal_blocks[1].proj.weight,
        &grads,
    );
    assert_grad_finite_nonzero("up3.conv.weight", &model.up3.conv.weight, &grads);
    assert_grad_finite_nonzero("dec3_attn.qkv.weight", &model.dec3_attn.qkv.weight, &grads);
    assert_grad_finite_nonzero("dec2_fuse.weight", &model.dec2_fuse.weight, &grads);
    assert_grad_finite_nonzero(
        "dec1_res2.conv2.weight",
        &model.dec1_res2.conv2.weight,
        &grads,
    );
    assert_grad_finite_nonzero("head_conv.weight", &model.head_conv.weight, &grads);
    if let Some(bias) = &model.head_conv.bias {
        assert_grad_finite_nonzero("head_conv.bias", bias, &grads);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_forward_loss_backward_and_metrics() {
    use burn::backend::{Cuda, cuda::CudaDevice};

    type CudaAutodiff = Autodiff<Cuda>;

    let device = CudaDevice::default();
    CudaAutodiff::seed(&device, 77);

    let cfg = DepixyModelConfig::default(); // full base_channels=32, C3=192
    let loss_cfg = DepixyLossConfig::default();
    let model = DepixyNet::<CudaAutodiff>::new(&cfg, &device).with_amp_f16(true);

    let (b, t, h, w) = (2, 5, 64, 64);
    let (inputs, targets, masks) = make_synthetic_batch::<CudaAutodiff>(b, t, h, w, &device);

    let out = model.forward(inputs.clone(), masks.clone());
    assert_eq!(out.raw_reconstructed.dims(), [b, t, 3, h, w]);
    assert_eq!(out.reconstructed.dims(), [b, t, 3, h, w]);
    assert_eq!(out.blended.dims(), [b, t, 3, h, w]);

    let init_delta = (out.raw_reconstructed.clone() - inputs.clone()).abs();
    let mean_init_delta: f32 = init_delta.clone().mean().into_scalar().elem();
    let inv_masks_init = masks.clone().neg().add_scalar(1.0);
    let unmasked_init_delta: f32 = ((init_delta * inv_masks_init.clone()).sum()
        / inv_masks_init.sum().mul_scalar(3.0).add_scalar(1e-6))
    .into_scalar()
    .elem();
    assert!(
        mean_init_delta < 0.01,
        "expected CUDA mean initial residual delta < 0.01, got {mean_init_delta}"
    );
    assert!(
        unmasked_init_delta < 0.01,
        "expected CUDA unmasked mean initial residual delta < 0.01, got {unmasked_init_delta}"
    );

    let loss = compute_depixy_loss(&out.raw_reconstructed, &targets, &masks, &loss_cfg);
    let total_val: f32 = loss.total.clone().into_scalar().elem();
    assert!(
        total_val.is_finite() && total_val > 0.0,
        "unexpected CUDA total loss: {total_val}"
    );

    let grads = loss.total.mul_scalar(4096.0).backward();

    assert_grad_finite_nonzero("cuda stem_conv.weight", &model.stem_conv.weight, &grads);
    assert_grad_finite_nonzero(
        "cuda enc2_res1.conv1.weight",
        &model.enc2_res1.conv1.weight,
        &grads,
    );
    assert_grad_finite_nonzero(
        "cuda temporal_blocks[0].spatial_res.conv1.weight",
        &model.temporal_blocks[0].spatial_res.conv1.weight,
        &grads,
    );
    assert_grad_finite_nonzero(
        "cuda temporal_blocks[0].qkv.weight",
        &model.temporal_blocks[0].qkv.weight,
        &grads,
    );
    assert_grad_finite_nonzero(
        "cuda temporal_blocks[1].proj.weight",
        &model.temporal_blocks[1].proj.weight,
        &grads,
    );
    assert_grad_finite_nonzero("cuda up3.conv.weight", &model.up3.conv.weight, &grads);
    assert_grad_finite_nonzero(
        "cuda dec3_attn.qkv.weight",
        &model.dec3_attn.qkv.weight,
        &grads,
    );
    assert_grad_finite_nonzero("cuda up1.conv.weight", &model.up1.conv.weight, &grads);
    assert_grad_finite_nonzero("cuda head_conv.weight", &model.head_conv.weight, &grads);

    let metrics = compute_depixy_metrics(&out.reconstructed, &inputs, &targets, &masks);
    assert!(metrics.psnr_masked_pred.is_finite());
    assert!(metrics.psnr_unmasked_pred.is_finite());
    assert!(metrics.temporal_consistency_error.is_finite());
    assert!(metrics.temporal_flicker_ratio.is_finite());
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_patch_discriminator_amp_forward_backward() {
    use burn::backend::{Cuda, cuda::CudaDevice};

    type CudaAutodiff = Autodiff<Cuda>;

    let device = CudaDevice::default();
    CudaAutodiff::seed(&device, 88);

    let disc = PatchDiscriminator::<CudaAutodiff>::new(&device).with_amp_f16(true);
    let (real, _, masks) = make_synthetic_batch::<CudaAutodiff>(2, 3, 64, 64, &device);
    let (fake, _, _) = make_synthetic_batch::<CudaAutodiff>(2, 3, 64, 64, &device);

    let (real_logits, real_feats) = disc.forward_features(real, masks.clone());
    let (fake_logits, fake_feats) = disc.forward_features(fake, masks.clone());
    assert_eq!(real_logits.dims(), [6, 1, 8, 8]);
    assert_eq!(fake_feats.len(), 4);

    let d_loss = compute_discriminator_lsgan_loss(&real_logits, &fake_logits, &masks);
    let fm_loss = compute_feature_matching_loss(&fake_feats, &real_feats);
    let loss = d_loss.mul_scalar(65536.0) + fm_loss.mul_scalar(65536.0);
    let loss_val: f32 = loss.clone().into_scalar().elem();
    assert!(
        loss_val.is_finite(),
        "non-finite cuda disc loss: {loss_val}"
    );

    let grads = loss.backward();
    assert_grad_finite_nonzero("cuda disc.stem.weight", &disc.stem.weight, &grads);
    assert_grad_finite_nonzero("cuda disc.s1.conv.weight", &disc.s1.conv.weight, &grads);
    assert_grad_finite_nonzero("cuda disc.s2.conv.weight", &disc.s2.conv.weight, &grads);
    assert_grad_finite_nonzero("cuda disc.s3.conv.weight", &disc.s3.conv.weight, &grads);
    assert_grad_finite_nonzero("cuda disc.s4.conv.weight", &disc.s4.conv.weight, &grads);
    assert_grad_finite_nonzero("cuda disc.head.weight", &disc.head.weight, &grads);
}

#[test]
fn spatiotemporal_window_partition_roundtrip_and_non_div4() {
    let device = Default::default();
    for (hb, wb, expected_ws) in [(8usize, 8usize, 4usize), (6, 6, 2), (5, 5, 1)] {
        assert_eq!(select_window_size(hb, wb), expected_ws);
        let (b, t, c) = (2, 3, 12);
        let total = b * t * c * hb * wb;
        let vals: Vec<f32> = (0..total).map(|i| i as f32).collect();
        let x = Tensor::<CpuBackend, 5>::from_data(
            TensorData::new(vals.clone(), [b, t, c, hb, wb]),
            &device,
        );
        let (tokens, meta) = partition_spatiotemporal_windows(x);
        assert_eq!(
            tokens.dims(),
            [
                b * (hb / expected_ws) * (wb / expected_ws),
                t * expected_ws * expected_ws,
                c
            ]
        );
        let restored = unpartition_spatiotemporal_windows(tokens, meta);
        assert_eq!(restored.dims(), [b, t, c, hb, wb]);
        let restored_vals = restored
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(restored_vals, vals, "roundtrip mismatch for {hb}x{wb}");
    }

    // Verify DepixyNet works for h=40, w=40 (hb=5, wb=5 -> ws=1 fallback)
    let cfg = DepixyModelConfig::new().with_base_channels(16);
    let model = DepixyNet::<CpuBackend>::new(&cfg, &device);
    let (inputs, _targets, masks) = make_synthetic_batch::<CpuBackend>(1, 2, 40, 40, &device);
    let out = model.forward(inputs, masks);
    assert_eq!(out.reconstructed.dims(), [1, 2, 3, 40, 40]);
}

#[test]
fn temporal_shift_replicate_boundary_and_t1_identity() {
    let device = Default::default();
    let x1 = Tensor::<CpuBackend, 5>::from_data(
        TensorData::new(
            (0..16).map(|v| v as f32).collect::<Vec<_>>(),
            [1, 1, 16, 1, 1],
        ),
        &device,
    );
    let y1 = temporal_shift_5d(x1.clone());
    assert_eq!(
        y1.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
        x1.into_data().convert::<f32>().to_vec::<f32>().unwrap()
    );

    // [1, 3, 16, 1, 1], value at frame t and channel c is (t * 100 + c)
    let mut vals = Vec::with_capacity(3 * 16);
    for t in 0..3 {
        for c in 0..16 {
            vals.push((t * 100 + c) as f32);
        }
    }
    let x3 = Tensor::<CpuBackend, 5>::from_data(TensorData::new(vals, [1, 3, 16, 1, 1]), &device);
    let y3 = temporal_shift_5d(x3)
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap();

    // fold = 16 / 8 = 2: channels 0..2 from prev frame (t=0 replicated), 2..4 from next frame (t=2 replicated), 4..16 unchanged
    for t in 0..3usize {
        let prev_t = t.saturating_sub(1);
        let next_t = (t + 1).min(2);
        for c in 0..16 {
            let expected_t = if c < 2 {
                prev_t
            } else if c < 4 {
                next_t
            } else {
                t
            };
            let actual = y3[t * 16 + c];
            let expected = (expected_t * 100 + c) as f32;
            assert!(
                (actual - expected).abs() < 1e-6,
                "t={t} c={c}: expected {expected}, got {actual}"
            );
        }
    }
}

#[test]
fn cpu_patch_discriminator_lsgan_fm_and_laplacian_grad_flow() {
    let device = Default::default();
    CpuAutodiffBackend::seed(&device, 123);

    let disc = PatchDiscriminator::<CpuAutodiffBackend>::new(&device);
    // Check both H=40 and H=64 patch output dimensions
    let (in40, _, m40) = make_synthetic_batch::<CpuAutodiffBackend>(1, 2, 40, 40, &device);
    assert_eq!(disc.forward_logits(in40, m40).dims(), [2, 1, 5, 5]);

    let (inputs, targets, masks) =
        make_synthetic_batch::<CpuAutodiffBackend>(2, 2, 64, 64, &device);
    let (real_logits, real_feats) = disc.forward_features(targets.clone(), masks.clone());
    let (fake_logits, fake_feats) = disc.forward_features(inputs.clone(), masks.clone());
    assert_eq!(real_logits.dims(), [4, 1, 8, 8]);
    assert_eq!(fake_feats.len(), 4);

    let g_adv = compute_generator_lsgan_loss(&fake_logits, &masks);
    let d_ls = compute_discriminator_lsgan_loss(&real_logits, &fake_logits, &masks);
    let fm = compute_feature_matching_loss(&fake_feats, &real_feats);
    let g_adv_v: f32 = g_adv.clone().into_scalar().elem();
    let d_ls_v: f32 = d_ls.clone().into_scalar().elem();
    let fm_v: f32 = fm.clone().into_scalar().elem();
    assert!(g_adv_v.is_finite() && g_adv_v >= 0.0);
    assert!(d_ls_v.is_finite() && d_ls_v >= 0.0);
    assert!(fm_v.is_finite() && fm_v > 0.0);

    let grads = (d_ls + fm).backward();
    assert_grad_finite_nonzero("disc.stem.weight", &disc.stem.weight, &grads);
    assert_grad_finite_nonzero("disc.s1.conv.weight", &disc.s1.conv.weight, &grads);
    assert_grad_finite_nonzero("disc.s2.conv.weight", &disc.s2.conv.weight, &grads);
    assert_grad_finite_nonzero("disc.s3.conv.weight", &disc.s3.conv.weight, &grads);
    assert_grad_finite_nonzero("disc.s4.conv.weight", &disc.s4.conv.weight, &grads);
    assert_grad_finite_nonzero("disc.head.weight", &disc.head.weight, &grads);

    // Check w_laplacian=0 vs w_laplacian=0.15 on compute_depixy_loss
    let loss_no_lap = compute_depixy_loss(&inputs, &targets, &masks, &DepixyLossConfig::default());
    let lap_cfg = DepixyLossConfig::default().with_w_laplacian(0.15);
    let loss_with_lap = compute_depixy_loss(&inputs, &targets, &masks, &lap_cfg);
    let z_lap: f32 = loss_no_lap.laplacian.into_scalar().elem();
    let nz_lap: f32 = loss_with_lap.laplacian.into_scalar().elem();
    let t0: f32 = loss_no_lap.total.into_scalar().elem();
    let t1: f32 = loss_with_lap.total.into_scalar().elem();
    assert!(z_lap.abs() < 1e-6);
    assert!(nz_lap > 0.01);
    assert!(((t1 - t0) - 0.15 * nz_lap).abs() < 1e-5);
}
