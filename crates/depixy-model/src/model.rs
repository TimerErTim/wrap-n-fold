use burn::module::{Initializer, Module};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{LeakyRelu, LeakyReluConfig, PaddingConfig2d};
use burn::tensor::Tensor;
use burn::tensor::backend::Backend;

use crate::blocks::{
    ChannelSE, NearestConvUpsample, ResBlock2d, SpaceToDepthDownsample, SpatioTemporalWindowBlock,
    conv2d_amp,
};
use crate::config::DepixyModelConfig;

/// Output tensors produced by `DepixyNet::forward`.
#[derive(Debug, Clone)]
pub struct DepixyOutput<B: Backend> {
    /// Unclamped `inputs + delta` (`[B, T, 3, H, W]`), used directly for training loss
    /// so gradients do not vanish at `[0.0, 1.0]` boundaries.
    pub raw_reconstructed: Tensor<B, 5>,
    /// Clamped reconstruction (`raw_reconstructed.clamp(0.0, 1.0)`), used for metrics and visualization.
    pub reconstructed: Tensor<B, 5>,
    /// Hard-preserved composite `masks * reconstructed + (1 - masks) * inputs`.
    pub blended: Tensor<B, 5>,
}

/// Spatio-Temporal Residual U-Net with Channel Attention & 3D Temporal Fusion.
#[derive(Module, Debug)]
pub struct DepixyNet<B: Backend> {
    // Stem
    pub stem_conv: Conv2d<B>,
    pub stem_act: LeakyRelu,
    pub stem_res: ResBlock2d<B>,

    // Encoder level 1 (H x W, C0)
    pub enc1_res1: ResBlock2d<B>,
    pub enc1_res2: ResBlock2d<B>,
    pub enc1_se: ChannelSE<B>,

    // Downsample 1 + Encoder level 2 (H/2 x W/2, C1 = 2*C0)
    pub down1: SpaceToDepthDownsample<B>,
    pub enc2_res1: ResBlock2d<B>,
    pub enc2_res2: ResBlock2d<B>,
    pub enc2_se: ChannelSE<B>,

    // Downsample 2 + Encoder level 3 (H/4 x W/4, C2 = 4*C0)
    pub down2: SpaceToDepthDownsample<B>,
    pub enc3_res1: ResBlock2d<B>,
    pub enc3_res2: ResBlock2d<B>,
    pub enc3_se: ChannelSE<B>,

    // Downsample 3 -> Bottleneck (H/8 x W/8, C3 = 6*C0)
    pub down3: SpaceToDepthDownsample<B>,
    pub temporal_blocks: Vec<SpatioTemporalWindowBlock<B>>,

    // Decoder level 3 -> 2 (H/4 x W/4, C2)
    pub up3: NearestConvUpsample<B>,
    pub dec3_fuse: Conv2d<B>,
    pub dec3_res1: ResBlock2d<B>,
    pub dec3_res2: ResBlock2d<B>,
    pub dec3_se: ChannelSE<B>,
    pub dec3_attn: SpatioTemporalWindowBlock<B>,

    // Decoder level 2 -> 1 (H/2 x W/2, C1)
    pub up2: NearestConvUpsample<B>,
    pub dec2_fuse: Conv2d<B>,
    pub dec2_res1: ResBlock2d<B>,
    pub dec2_res2: ResBlock2d<B>,
    pub dec2_se: ChannelSE<B>,

    // Decoder level 1 -> 0 (H x W, C0)
    pub up1: NearestConvUpsample<B>,
    pub dec1_fuse: Conv2d<B>,
    pub dec1_res1: ResBlock2d<B>,
    pub dec1_res2: ResBlock2d<B>,

    // Residual RGB head
    pub head_conv: Conv2d<B>,

    /// Run Conv2d/Linear/attention matmuls in F16 while keeping F32 master weights, norms, and loss.
    pub amp_f16: bool,
}

impl<B: Backend> DepixyNet<B> {
    pub fn new(cfg: &DepixyModelConfig, device: &B::Device) -> Self {
        let c0 = cfg.base_channels;
        let c1 = c0 * 2;
        let c2 = c0 * 4;
        let c3 = c0 * 6;
        let g = cfg.num_groups;
        let slope = cfg.leaky_relu_slope;
        let se_red = cfg.se_reduction;

        // Stem: [inputs(3), masks(1)] -> C0
        let stem_conv = Conv2dConfig::new([4, c0], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .init(device);
        let stem_act = LeakyReluConfig::new().with_negative_slope(slope).init();
        let stem_res = ResBlock2d::new(c0, g, slope, device);

        // Encoder Level 1 (C0)
        let enc1_res1 = ResBlock2d::new(c0, g, slope, device);
        let enc1_res2 = ResBlock2d::new(c0, g, slope, device);
        let enc1_se = ChannelSE::new(c0, se_red, slope, device);

        // Downsample 1 + Encoder Level 2 (C1)
        let down1 = SpaceToDepthDownsample::new(c0, c1, device);
        let enc2_res1 = ResBlock2d::new(c1, g, slope, device);
        let enc2_res2 = ResBlock2d::new(c1, g, slope, device);
        let enc2_se = ChannelSE::new(c1, se_red, slope, device);

        // Downsample 2 + Encoder Level 3 (C2)
        let down2 = SpaceToDepthDownsample::new(c1, c2, device);
        let enc3_res1 = ResBlock2d::new(c2, g, slope, device);
        let enc3_res2 = ResBlock2d::new(c2, g, slope, device);
        let enc3_se = ChannelSE::new(c2, se_red, slope, device);

        // Downsample 3 + Spatio-Temporal Bottleneck (C3)
        let down3 = SpaceToDepthDownsample::new(c2, c3, device);
        let temporal_blocks = (0..cfg.num_temporal_blocks.max(1))
            .map(|idx| {
                SpatioTemporalWindowBlock::new_with_shift(c3, g, slope, idx % 2 == 1, device)
            })
            .collect();

        // Decoder 3 -> 2 (C2)
        let up3 = NearestConvUpsample::new(c3, c2, device);
        let dec3_fuse = Conv2dConfig::new([c2 * 2, c2], [1, 1])
            .with_padding(PaddingConfig2d::Valid)
            .init(device);
        let dec3_res1 = ResBlock2d::new(c2, g, slope, device);
        let dec3_res2 = ResBlock2d::new(c2, g, slope, device);
        let dec3_se = ChannelSE::new(c2, se_red, slope, device);
        let dec3_attn = SpatioTemporalWindowBlock::new_with_shift(c2, g, slope, false, device);

        // Decoder 2 -> 1 (C1)
        let up2 = NearestConvUpsample::new(c2, c1, device);
        let dec2_fuse = Conv2dConfig::new([c1 * 2, c1], [1, 1])
            .with_padding(PaddingConfig2d::Valid)
            .init(device);
        let dec2_res1 = ResBlock2d::new(c1, g, slope, device);
        let dec2_res2 = ResBlock2d::new(c1, g, slope, device);
        let dec2_se = ChannelSE::new(c1, se_red, slope, device);

        // Decoder 1 -> 0 (C0)
        let up1 = NearestConvUpsample::new(c1, c0, device);
        let dec1_fuse = Conv2dConfig::new([c0 * 2, c0], [1, 1])
            .with_padding(PaddingConfig2d::Valid)
            .init(device);
        let dec1_res1 = ResBlock2d::new(c0, g, slope, device);
        let dec1_res2 = ResBlock2d::new(c0, g, slope, device);

        // Small output head init keeps initial output near identity while giving 2x early gradient flow
        let head_conv = Conv2dConfig::new([c0, 3], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .with_bias(false)
            .with_initializer(Initializer::Normal {
                mean: 0.0,
                std: 4e-4,
            })
            .init(device);

        Self {
            stem_conv,
            stem_act,
            stem_res,
            enc1_res1,
            enc1_res2,
            enc1_se,
            down1,
            enc2_res1,
            enc2_res2,
            enc2_se,
            down2,
            enc3_res1,
            enc3_res2,
            enc3_se,
            down3,
            temporal_blocks,
            up3,
            dec3_fuse,
            dec3_res1,
            dec3_res2,
            dec3_se,
            dec3_attn,
            up2,
            dec2_fuse,
            dec2_res1,
            dec2_res2,
            dec2_se,
            up1,
            dec1_fuse,
            dec1_res1,
            dec1_res2,
            head_conv,
            amp_f16: false,
        }
    }

    pub fn with_amp_f16(mut self, enabled: bool) -> Self {
        self.amp_f16 = enabled;
        self
    }

    /// Runs the spatio-temporal depixelizer forward pass.
    ///
    /// - `inputs`: `[B, T, 3, H, W]` in `[0.0, 1.0]`
    /// - `masks`: `[B, T, 1, H, W]` in `[0.0, 1.0]`
    /// - `H` and `W` must be divisible by 8.
    pub fn forward(&self, inputs: Tensor<B, 5>, masks: Tensor<B, 5>) -> DepixyOutput<B> {
        let [b, t, _, h, w] = inputs.dims();
        debug_assert_eq!(h % 8, 0, "height {h} must be divisible by 8");
        debug_assert_eq!(w % 8, 0, "width {w} must be divisible by 8");
        let amp = self.amp_f16;

        // Concatenate inputs and masks along channel dim -> [B*T, 4, H, W]
        let x = Tensor::cat(vec![inputs.clone(), masks.clone()], 2).reshape([b * t, 4, h, w]);

        // Stem (kept in F32)
        let x = self.stem_act.forward(self.stem_conv.forward(x));
        let x = self.stem_res.forward_amp(x, amp);

        // Encoder Level 1
        let skip0 = self.enc1_se.forward_amp(
            self.enc1_res2
                .forward_amp(self.enc1_res1.forward_amp(x, amp), amp),
            amp,
        );

        // Encoder Level 2 (H/2): Residual TSM inside enc2_res1
        let e2 = self.down1.forward_amp(skip0.clone(), amp);
        let skip1 = self.enc2_se.forward_amp(
            self.enc2_res2
                .forward_amp(self.enc2_res1.forward_amp_tsm(e2, b, t, amp), amp),
            amp,
        );

        // Encoder Level 3 (H/4): Residual TSM inside enc3_res1
        let e3 = self.down2.forward_amp(skip1.clone(), amp);
        let skip2 = self.enc3_se.forward_amp(
            self.enc3_res2
                .forward_amp(self.enc3_res1.forward_amp_tsm(e3, b, t, amp), amp),
            amp,
        );

        // Downsample 3 -> Spatio-Temporal Bottleneck: [B, T, C3, H/8, W/8]
        let bneck_2d = self.down3.forward_amp(skip2.clone(), amp);
        let [_, c3, hb, wb] = bneck_2d.dims();
        let mut bneck_5d = bneck_2d.reshape([b, t, c3, hb, wb]);
        for block in &self.temporal_blocks {
            bneck_5d = block.forward_amp(bneck_5d, amp);
        }
        let bneck_2d = bneck_5d.reshape([b * t, c3, hb, wb]);

        // Decoder 3 -> 2 (H/4): Residual TSM inside dec3_res1 + H/4 windowed attention
        let d3 = self.up3.forward_amp(bneck_2d, amp);
        let d3 = conv2d_amp(&self.dec3_fuse, Tensor::cat(vec![d3, skip2], 1), amp);
        let d3 = self.dec3_se.forward_amp(
            self.dec3_res2
                .forward_amp(self.dec3_res1.forward_amp_tsm(d3, b, t, amp), amp),
            amp,
        );
        let [_, c2, h4, w4] = d3.dims();
        let d3 = self
            .dec3_attn
            .forward_amp(d3.reshape([b, t, c2, h4, w4]), amp)
            .reshape([b * t, c2, h4, w4]);

        // Decoder 2 -> 1 (H/2): Residual TSM inside dec2_res1
        let d2 = self.up2.forward_amp(d3, amp);
        let d2 = conv2d_amp(&self.dec2_fuse, Tensor::cat(vec![d2, skip1], 1), amp);
        let d2 = self.dec2_se.forward_amp(
            self.dec2_res2
                .forward_amp(self.dec2_res1.forward_amp_tsm(d2, b, t, amp), amp),
            amp,
        );

        // Decoder 1 -> 0 (H x W): pure 2D spatial refinement
        let d1 = self.up1.forward_amp(d2, amp);
        let d1 = conv2d_amp(&self.dec1_fuse, Tensor::cat(vec![d1, skip0], 1), amp);
        let d1 = self
            .dec1_res2
            .forward_amp(self.dec1_res1.forward_amp(d1, amp), amp);

        // Residual delta head (kept in F32) -> [B, T, 3, H, W]
        let delta = self.head_conv.forward(d1).reshape([b, t, 3, h, w]);
        let raw_reconstructed = inputs.clone() + delta;
        let reconstructed = raw_reconstructed.clone().clamp(0.0, 1.0);
        let inv_masks = masks.clone().neg().add_scalar(1.0);
        let blended = masks * reconstructed.clone() + inv_masks * inputs;

        DepixyOutput {
            raw_reconstructed,
            reconstructed,
            blended,
        }
    }
}
