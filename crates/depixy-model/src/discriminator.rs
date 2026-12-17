use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{GroupNorm, GroupNormConfig, LeakyRelu, LeakyReluConfig, PaddingConfig2d};
use burn::tensor::Tensor;
use burn::tensor::backend::Backend;

use crate::blocks::{SpaceToDepthDownsample, conv2d_amp, effective_num_groups};

/// Single discriminator stage with optional lossless `SpaceToDepth` 2x downsampling.
#[derive(Module, Debug)]
pub struct DiscStage<B: Backend> {
    pub down: Option<SpaceToDepthDownsample<B>>,
    pub conv: Conv2d<B>,
    pub norm: GroupNorm<B>,
    pub act: LeakyRelu,
}

impl<B: Backend> DiscStage<B> {
    fn new(
        in_channels: usize,
        out_channels: usize,
        downsample: bool,
        slope: f64,
        device: &B::Device,
    ) -> Self {
        let down =
            downsample.then(|| SpaceToDepthDownsample::new(in_channels, out_channels, device));
        let conv_in = if downsample {
            out_channels
        } else {
            in_channels
        };
        let conv = Conv2dConfig::new([conv_in, out_channels], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .init(device);
        let norm =
            GroupNormConfig::new(effective_num_groups(out_channels, 8), out_channels).init(device);
        let act = LeakyReluConfig::new().with_negative_slope(slope).init();
        Self {
            down,
            conv,
            norm,
            act,
        }
    }

    fn forward_amp(&self, x: Tensor<B, 4>, amp_f16: bool) -> Tensor<B, 4> {
        let h = match &self.down {
            Some(down) => down.forward_amp(x, amp_f16),
            None => x,
        };
        let h = conv2d_amp(&self.conv, h, amp_f16);
        self.act.forward(self.norm.forward(h))
    }
}

/// Turing-WMMA-safe multi-scale `H/8` PatchGAN discriminator operating on frame+mask inputs.
///
/// Uses `SpaceToDepthDownsample` instead of `stride = 2` convolutions so all intermediate
/// forward/backward paths remain on CUDA `Cmma` Tensor Core kernels under AMP `F16`.
#[derive(Module, Debug)]
pub struct PatchDiscriminator<B: Backend> {
    pub stem: Conv2d<B>,
    pub stem_act: LeakyRelu,
    pub s1: DiscStage<B>,
    pub s2: DiscStage<B>,
    pub s3: DiscStage<B>,
    pub s4: DiscStage<B>,
    pub head: Conv2d<B>,
    pub amp_f16: bool,
}

impl<B: Backend> PatchDiscriminator<B> {
    pub fn new(device: &B::Device) -> Self {
        let slope = 0.2;
        let stem = Conv2dConfig::new([4, 32], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .init(device);
        let stem_act = LeakyReluConfig::new().with_negative_slope(slope).init();

        let s1 = DiscStage::new(32, 64, true, slope, device);
        let s2 = DiscStage::new(64, 128, true, slope, device);
        let s3 = DiscStage::new(128, 192, true, slope, device);
        let s4 = DiscStage::new(192, 256, false, slope, device);
        let head = Conv2dConfig::new([256, 1], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .init(device);

        Self {
            stem,
            stem_act,
            s1,
            s2,
            s3,
            s4,
            head,
            amp_f16: false,
        }
    }

    pub fn with_amp_f16(mut self, enabled: bool) -> Self {
        self.amp_f16 = enabled;
        self
    }

    /// Return patch logits `[B*T, 1, H/8, W/8]` and multi-scale intermediate feature maps `[f1, f2, f3, f4]`.
    pub fn forward_features(
        &self,
        frames: Tensor<B, 5>,
        masks: Tensor<B, 5>,
    ) -> (Tensor<B, 4>, Vec<Tensor<B, 4>>) {
        let [b, t, _, h, w] = frames.dims();
        debug_assert_eq!(h % 8, 0, "height {h} must be divisible by 8");
        debug_assert_eq!(w % 8, 0, "width {w} must be divisible by 8");
        let amp = self.amp_f16;

        let x = Tensor::cat(vec![frames, masks], 2).reshape([b * t, 4, h, w]);
        // Keep boundary stem & head in F32 for AMP precision stability.
        let h0 = self.stem_act.forward(self.stem.forward(x));
        let f1 = self.s1.forward_amp(h0, amp);
        let f2 = self.s2.forward_amp(f1.clone(), amp);
        let f3 = self.s3.forward_amp(f2.clone(), amp);
        let f4 = self.s4.forward_amp(f3.clone(), amp);
        let logits = self.head.forward(f4.clone());

        (logits, vec![f1, f2, f3, f4])
    }

    /// Return patch logits `[B*T, 1, H/8, W/8]`.
    pub fn forward_logits(&self, frames: Tensor<B, 5>, masks: Tensor<B, 5>) -> Tensor<B, 4> {
        self.forward_features(frames, masks).0
    }
}

/// Downsample `[B, T, 1, H, W]` mask 8x spatially via 3 pure rank-<=5 2x2 average pools -> `[B*T, 1, H/8, W/8]`.
pub fn downsample_mask_x8<B: Backend>(masks: &Tensor<B, 5>) -> Tensor<B, 4> {
    let [b, t, c, mut h, mut w] = masks.dims();
    debug_assert_eq!(h % 8, 0, "height {h} must be divisible by 8");
    debug_assert_eq!(w % 8, 0, "width {w} must be divisible by 8");
    let bt = b * t;
    let mut x = masks.clone().reshape([bt, c, h, w]);
    for _ in 0..3 {
        let nh = h / 2;
        let nw = w / 2;
        x = x
            .reshape([bt * c, nh, 2, nw, 2])
            .mean_dim(4)
            .mean_dim(2)
            .reshape([bt, c, nh, nw]);
        h = nh;
        w = nw;
    }
    x
}

fn patch_weights_from_masks<B: Backend>(masks: &Tensor<B, 5>) -> Tensor<B, 4> {
    downsample_mask_x8(masks).mul_scalar(0.8).add_scalar(0.2)
}

/// Mask-weighted LSGAN generator loss `0.5 * mean_w((fake_logits - 1)^2)`.
pub fn compute_generator_lsgan_loss<B: Backend>(
    fake_logits: &Tensor<B, 4>,
    masks: &Tensor<B, 5>,
) -> Tensor<B, 1> {
    let weights = patch_weights_from_masks(masks);
    let diff = fake_logits.clone().sub_scalar(1.0);
    let denom = weights.clone().sum().add_scalar(1e-6);
    ((diff.clone() * diff) * weights).sum().mul_scalar(0.5) / denom
}

/// Mask-weighted LSGAN discriminator loss `0.5 * mean_w((real_logits - 1)^2 + fake_logits^2)`.
pub fn compute_discriminator_lsgan_loss<B: Backend>(
    real_logits: &Tensor<B, 4>,
    fake_logits: &Tensor<B, 4>,
    masks: &Tensor<B, 5>,
) -> Tensor<B, 1> {
    let weights = patch_weights_from_masks(masks);
    let real_err = real_logits.clone().sub_scalar(1.0);
    let err = real_err.clone() * real_err + fake_logits.clone() * fake_logits.clone();
    let denom = weights.clone().sum().add_scalar(1e-6);
    (err * weights).sum().mul_scalar(0.5) / denom
}

/// Multi-scale L1 feature matching loss across discriminator intermediate feature maps.
pub fn compute_feature_matching_loss<B: Backend>(
    fake_feats: &[Tensor<B, 4>],
    real_feats: &[Tensor<B, 4>],
) -> Tensor<B, 1> {
    assert!(!fake_feats.is_empty(), "feature list must not be empty");
    assert_eq!(fake_feats.len(), real_feats.len(), "feature depth mismatch");

    let mut total: Option<Tensor<B, 1>> = None;
    for (fake_f, real_f) in fake_feats.iter().zip(real_feats.iter()) {
        let diff_mean = (fake_f.clone() - real_f.clone()).abs().mean();
        total = Some(match total {
            Some(acc) => acc + diff_mean,
            None => diff_mean,
        });
    }
    total
        .expect("non-empty features")
        .div_scalar(fake_feats.len() as f32)
}
