use burn::module::{Initializer, Module, ModuleMapper, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::interpolate::{Interpolate2d, Interpolate2dConfig, InterpolateMode};
use burn::nn::{
    GroupNorm, GroupNormConfig, LayerNorm, LayerNormConfig, LeakyRelu, LeakyReluConfig, Linear,
    LinearConfig, PaddingConfig2d,
};
use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::backend::Backend;
use burn::tensor::{FloatDType, Tensor};

struct AmpF16Mapper;

impl<B: Backend> ModuleMapper<B> for AmpF16Mapper {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| t.cast(FloatDType::F16))
    }
}

/// Run `Conv2d` in `F16` when `amp_f16` is enabled, keeping `F32` inputs/outputs/master weights.
pub fn conv2d_amp<B: Backend>(
    layer: &Conv2d<B>,
    input: Tensor<B, 4>,
    amp_f16: bool,
) -> Tensor<B, 4> {
    if !amp_f16 {
        return layer.forward(input);
    }
    // Materialize lazy Params before cloning so `layer_f16` references the exact tracked Tensors.
    let _ = layer.weight.val();
    if let Some(bias) = &layer.bias {
        let _ = bias.val();
    }
    let layer_f16 = layer.clone().map(&mut AmpF16Mapper);
    layer_f16
        .forward(input.cast(FloatDType::F16))
        .cast(FloatDType::F32)
}

/// Run `Linear` in `F16` when `amp_f16` is enabled, keeping `F32` inputs/outputs/master weights.
pub fn linear_amp<B: Backend, const D: usize>(
    layer: &Linear<B>,
    input: Tensor<B, D>,
    amp_f16: bool,
) -> Tensor<B, D> {
    if !amp_f16 {
        return layer.forward(input);
    }
    // Materialize lazy Params before cloning so `layer_f16` references the exact tracked Tensors.
    let _ = layer.weight.val();
    if let Some(bias) = &layer.bias {
        let _ = bias.val();
    }
    let layer_f16 = layer.clone().map(&mut AmpF16Mapper);
    layer_f16
        .forward(input.cast(FloatDType::F16))
        .cast(FloatDType::F32)
}

/// Computes the largest divisor of `channels` not exceeding `requested_groups`.
pub fn effective_num_groups(channels: usize, requested_groups: usize) -> usize {
    let target = requested_groups.max(1).min(channels.max(1));
    for g in (1..=target).rev() {
        if channels.is_multiple_of(g) {
            return g;
        }
    }
    1
}

/// 2D Pre-activation residual block: `GroupNorm -> LeakyRelu -> Conv2d(3x3) -> GroupNorm -> LeakyRelu -> Conv2d(3x3) + skip`.
#[derive(Module, Debug)]
pub struct ResBlock2d<B: Backend> {
    pub norm1: GroupNorm<B>,
    pub act1: LeakyRelu,
    pub conv1: Conv2d<B>,
    pub norm2: GroupNorm<B>,
    pub act2: LeakyRelu,
    pub conv2: Conv2d<B>,
}

impl<B: Backend> ResBlock2d<B> {
    pub fn new(
        channels: usize,
        num_groups: usize,
        leaky_relu_slope: f64,
        device: &B::Device,
    ) -> Self {
        let groups = effective_num_groups(channels, num_groups);
        let norm1 = GroupNormConfig::new(groups, channels).init(device);
        let act1 = LeakyReluConfig::new()
            .with_negative_slope(leaky_relu_slope)
            .init();
        let conv1 = Conv2dConfig::new([channels, channels], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .init(device);
        let norm2 = GroupNormConfig::new(groups, channels).init(device);
        let act2 = LeakyReluConfig::new()
            .with_negative_slope(leaky_relu_slope)
            .init();
        let conv2 = Conv2dConfig::new([channels, channels], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .init(device);

        Self {
            norm1,
            act1,
            conv1,
            norm2,
            act2,
            conv2,
        }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        self.forward_amp(x, false)
    }

    pub fn forward_amp(&self, x: Tensor<B, 4>, amp_f16: bool) -> Tensor<B, 4> {
        let h = self.norm1.forward(x.clone());
        let h = self.act1.forward(h);
        let h = conv2d_amp(&self.conv1, h, amp_f16);
        let h = self.norm2.forward(h);
        let h = self.act2.forward(h);
        let h = conv2d_amp(&self.conv2, h, amp_f16);
        x + h
    }

    /// Residual Temporal Shift forward pass: shifts 1/8 prev + 1/8 next strictly inside the
    /// residual conv branch (after `norm1 -> act1`), preserving the exact current-frame skip `x`.
    pub fn forward_amp_tsm(
        &self,
        x: Tensor<B, 4>,
        b: usize,
        t: usize,
        amp_f16: bool,
    ) -> Tensor<B, 4> {
        let h = self.norm1.forward(x.clone());
        let h = self.act1.forward(h);
        let h = if t > 1 {
            let [_, c, hh, ww] = h.dims();
            temporal_shift_5d(h.reshape([b, t, c, hh, ww])).reshape([b * t, c, hh, ww])
        } else {
            h
        };
        let h = conv2d_amp(&self.conv1, h, amp_f16);
        let h = self.norm2.forward(h);
        let h = self.act2.forward(h);
        let h = conv2d_amp(&self.conv2, h, amp_f16);
        x + h
    }
}

/// Squeeze-and-Excitation channel attention block over `[N, C, H, W]`.
#[derive(Module, Debug)]
pub struct ChannelSE<B: Backend> {
    pub fc1: Linear<B>,
    pub act: LeakyRelu,
    pub fc2: Linear<B>,
}

impl<B: Backend> ChannelSE<B> {
    pub fn new(
        channels: usize,
        reduction: usize,
        leaky_relu_slope: f64,
        device: &B::Device,
    ) -> Self {
        let hidden = (channels / reduction.max(1)).max(4);
        let fc1 = LinearConfig::new(channels, hidden).init(device);
        let act = LeakyReluConfig::new()
            .with_negative_slope(leaky_relu_slope)
            .init();
        let fc2 = LinearConfig::new(hidden, channels).init(device);
        Self { fc1, act, fc2 }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        self.forward_amp(x, false)
    }

    pub fn forward_amp(&self, x: Tensor<B, 4>, _amp_f16: bool) -> Tensor<B, 4> {
        let [n, c, _, _] = x.dims();
        let pooled = x.clone().mean_dims(&[2, 3]).reshape([n, c]);
        let h = self.act.forward(self.fc1.forward(pooled));
        let scale = sigmoid(self.fc2.forward(h)).reshape([n, c, 1, 1]);
        x * scale
    }
}

/// Lossless 2x spatial downsampling via Space-to-Depth (pixel unshuffle) followed by `Conv2d(1x1)`.
///
/// Avoids `Conv2d` with `stride = [2, 2]`, which triggers `conv_transpose2d` fallback during
/// `dgrad` in Burn 0.21 CubeCL.
#[derive(Module, Debug)]
pub struct SpaceToDepthDownsample<B: Backend> {
    pub conv: Conv2d<B>,
}

impl<B: Backend> SpaceToDepthDownsample<B> {
    pub fn new(in_channels: usize, out_channels: usize, device: &B::Device) -> Self {
        let conv = Conv2dConfig::new([in_channels * 4, out_channels], [1, 1])
            .with_padding(PaddingConfig2d::Valid)
            .init(device);
        Self { conv }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        self.forward_amp(x, false)
    }

    pub fn forward_amp(&self, x: Tensor<B, 4>, amp_f16: bool) -> Tensor<B, 4> {
        let [n, c, h, w] = x.dims();
        debug_assert_eq!(h % 2, 0, "height {h} must be divisible by 2");
        debug_assert_eq!(w % 2, 0, "width {w} must be divisible by 2");
        let hh = h / 2;
        let ww = w / 2;
        let unshuffled = x
            .reshape([n * c, hh, 2, ww, 2])
            .permute([0, 2, 4, 1, 3])
            .reshape([n, c * 4, hh, ww]);
        conv2d_amp(&self.conv, unshuffled, amp_f16)
    }
}

/// Choose largest spatial window side in `{4, 2, 1}` dividing both `hb` and `wb`.
pub fn select_window_size(hb: usize, wb: usize) -> usize {
    if hb >= 4 && wb >= 4 && hb.is_multiple_of(4) && wb.is_multiple_of(4) {
        4
    } else if hb >= 2 && wb >= 2 && hb.is_multiple_of(2) && wb.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Partition `[B, T, C, H, W]` into `[B * n_h * n_w, T * ws * ws, C]` spatio-temporal windows
/// using only rank <= 5 tensor operations.
pub fn partition_spatiotemporal_windows<B: Backend>(x: Tensor<B, 5>) -> (Tensor<B, 3>, [usize; 6]) {
    let [b, t, c, hb, wb] = x.dims();
    let ws = select_window_size(hb, wb);
    let n_h = hb / ws;
    let n_w = wb / ws;
    let n_win = b * n_h * n_w;
    let s = t * ws * ws;

    let tokens = x
        .permute([0, 1, 3, 4, 2]) // [b, t, hb, wb, c]
        .reshape([b * t * n_h, ws, n_w, ws, c])
        .permute([0, 2, 1, 3, 4]) // [b*t*n_h, n_w, ws_h, ws_w, c]
        .reshape([b, t, n_h * n_w, ws * ws, c])
        .permute([0, 2, 1, 3, 4]) // [b, n_h*n_w, t, ws*ws, c]
        .reshape([n_win, s, c]);

    (tokens, [b, t, c, hb, wb, ws])
}

/// Inverse of [`partition_spatiotemporal_windows`], restoring `[B, T, C, H, W]`.
pub fn unpartition_spatiotemporal_windows<B: Backend>(
    tokens: Tensor<B, 3>,
    meta: [usize; 6],
) -> Tensor<B, 5> {
    let [b, t, c, hb, wb, ws] = meta;
    let n_h = hb / ws;
    let n_w = wb / ws;

    tokens
        .reshape([b, n_h * n_w, t, ws * ws, c])
        .permute([0, 2, 1, 3, 4]) // [b, t, n_h*n_w, ws*ws, c]
        .reshape([b * t * n_h, n_w, ws, ws, c])
        .permute([0, 2, 1, 3, 4]) // [b*t*n_h, ws_h, n_w, ws_w, c]
        .reshape([b, t, hb, wb, c])
        .permute([0, 1, 4, 2, 3]) // [b, t, c, hb, wb]
}

fn compute_num_heads(channels: usize) -> usize {
    let preferred = (channels / 32).clamp(1, 8);
    for h in (1..=preferred).rev() {
        if channels.is_multiple_of(h) {
            return h;
        }
    }
    1
}

/// Bidirectional Temporal Shift Module (TSM) over `[B, T, C, H, W]` with replicate edge padding.
pub fn temporal_shift_5d<B: Backend>(x: Tensor<B, 5>) -> Tensor<B, 5> {
    let [_, t, c, _, _] = x.dims();
    let fold = c / 8;
    if t <= 1 || fold == 0 || 2 * fold > c {
        return x;
    }
    let ch_prev = x.clone().slice_dim(2, 0..fold);
    let prev = Tensor::cat(
        vec![
            ch_prev.clone().slice_dim(1, 0..1),
            ch_prev.slice_dim(1, 0..t - 1),
        ],
        1,
    );
    let ch_next = x.clone().slice_dim(2, fold..2 * fold);
    let next = Tensor::cat(
        vec![
            ch_next.clone().slice_dim(1, 1..t),
            ch_next.slice_dim(1, t - 1..t),
        ],
        1,
    );
    if 2 * fold == c {
        return Tensor::cat(vec![prev, next], 2);
    }
    let keep = x.slice_dim(2, 2 * fold..c);
    Tensor::cat(vec![prev, next, keep], 2)
}

fn cyclic_shift_5d<B: Backend>(
    mut x: Tensor<B, 5>,
    shift_h: usize,
    shift_w: usize,
    reverse: bool,
) -> Tensor<B, 5> {
    let [_, _, _, h, w] = x.dims();
    let sh = shift_h % h.max(1);
    if sh > 0 {
        let split = if reverse { h - sh } else { sh };
        let top = x.clone().slice_dim(3, 0..split);
        let bot = x.slice_dim(3, split..h);
        x = Tensor::cat(vec![bot, top], 3);
    }
    let sw = shift_w % w.max(1);
    if sw > 0 {
        let split = if reverse { w - sw } else { sw };
        let left = x.clone().slice_dim(4, 0..split);
        let right = x.slice_dim(4, split..w);
        x = Tensor::cat(vec![right, left], 4);
    }
    x
}

/// Spatio-temporal bottleneck block combining 2D residual spatial mixing (bridging window borders)
/// with windowed multi-head spatio-temporal self-attention over `[B, T, C, H, W]`.
///
/// Replaces `Conv3d` (which executes a slow scalar loop on Burn 0.21 CUDA) with Tensor-Core-friendly
/// `Conv2d` + batched `matmul` attention, supporting Swin-style half-window shifts across blocks.
#[derive(Module, Debug)]
pub struct SpatioTemporalWindowBlock<B: Backend> {
    pub spatial_res: ResBlock2d<B>,
    pub attn_norm: LayerNorm<B>,
    pub qkv: Linear<B>,
    pub proj: Linear<B>,
    pub num_heads: usize,
    pub shift_window: bool,
}

impl<B: Backend> SpatioTemporalWindowBlock<B> {
    pub fn new(
        channels: usize,
        num_groups: usize,
        leaky_relu_slope: f64,
        device: &B::Device,
    ) -> Self {
        Self::new_with_shift(channels, num_groups, leaky_relu_slope, false, device)
    }

    pub fn new_with_shift(
        channels: usize,
        num_groups: usize,
        leaky_relu_slope: f64,
        shift_window: bool,
        device: &B::Device,
    ) -> Self {
        let spatial_res = ResBlock2d::new(channels, num_groups, leaky_relu_slope, device);
        let attn_norm = LayerNormConfig::new(channels).init(device);
        let qkv = LinearConfig::new(channels, channels * 3).init(device);
        let proj = LinearConfig::new(channels, channels)
            .with_initializer(Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            })
            .init(device);
        let num_heads = compute_num_heads(channels);
        Self {
            spatial_res,
            attn_norm,
            qkv,
            proj,
            num_heads,
            shift_window,
        }
    }

    pub fn forward(&self, x: Tensor<B, 5>) -> Tensor<B, 5> {
        self.forward_amp(x, false)
    }

    pub fn forward_amp(&self, x: Tensor<B, 5>, amp_f16: bool) -> Tensor<B, 5> {
        let [b, t, c, hb, wb] = x.dims();
        let nh = self.num_heads;
        let dh = c / nh;

        // 2D spatial residual mixes features across window boundaries
        let mut x_5d = self
            .spatial_res
            .forward_amp(x.reshape([b * t, c, hb, wb]), amp_f16)
            .reshape([b, t, c, hb, wb]);

        let ws = select_window_size(hb, wb);
        let do_shift = self.shift_window && ws > 1;
        let shift = ws / 2;
        if do_shift {
            x_5d = cyclic_shift_5d(x_5d, shift, shift, false);
        }

        let (tokens, meta) = partition_spatiotemporal_windows(x_5d);
        let [n_win, s, _] = tokens.dims();

        let h = self.attn_norm.forward(tokens.clone());
        let qkv = linear_amp(&self.qkv, h, amp_f16).reshape([n_win, s, 3, nh, dh]);

        let q = qkv
            .clone()
            .slice_dim(2, 0..1)
            .reshape([n_win, s, nh, dh])
            .permute([0, 2, 1, 3]);
        let k = qkv
            .clone()
            .slice_dim(2, 1..2)
            .reshape([n_win, s, nh, dh])
            .permute([0, 2, 1, 3]);
        let v = qkv
            .slice_dim(2, 2..3)
            .reshape([n_win, s, nh, dh])
            .permute([0, 2, 1, 3]);

        // RMS-normalize Q and K along head dim in F32 before F16 matmul to prevent
        // attention logit explosion and softmax collapse in deep AMP training.
        let q_rms = (q.clone() * q.clone()).mean_dim(3).add_scalar(1e-6).sqrt();
        let k_rms = (k.clone() * k.clone()).mean_dim(3).add_scalar(1e-6).sqrt();
        let scale_half = (dh as f32).powf(-0.25);
        let q = (q / q_rms).mul_scalar(scale_half);
        let k = (k / k_rms).mul_scalar(scale_half);

        let scores = if amp_f16 {
            q.cast(FloatDType::F16)
                .matmul(k.swap_dims(2, 3).cast(FloatDType::F16))
                .cast(FloatDType::F32)
        } else {
            q.matmul(k.swap_dims(2, 3))
        };
        let attn = softmax(scores, 3);
        let ctx_raw = if amp_f16 {
            attn.cast(FloatDType::F16)
                .matmul(v.cast(FloatDType::F16))
                .cast(FloatDType::F32)
        } else {
            attn.matmul(v)
        };
        let ctx = ctx_raw.permute([0, 2, 1, 3]).reshape([n_win, s, c]);

        let tokens_out = tokens + linear_amp(&self.proj, ctx, amp_f16);
        let out = unpartition_spatiotemporal_windows(tokens_out, meta);
        if do_shift {
            cyclic_shift_5d(out, shift, shift, true)
        } else {
            out
        }
    }
}

/// 2x spatial upsampling block using `InterpolateMode::Nearest` followed by `Conv2d(3x3, Same)`.
///
/// Burn 0.21.0 `burn-cubecl` `interpolate_backward` panics for `Bilinear`/`Bicubic`/`Lanczos3`;
/// only `InterpolateMode::Nearest` supports autodiff backward on CUDA.
#[derive(Module, Debug)]
pub struct NearestConvUpsample<B: Backend> {
    pub interp: Interpolate2d,
    pub conv: Conv2d<B>,
}

impl<B: Backend> NearestConvUpsample<B> {
    pub fn new(in_channels: usize, out_channels: usize, device: &B::Device) -> Self {
        let interp = Interpolate2dConfig::new()
            .with_scale_factor(Some([2.0, 2.0]))
            .with_mode(InterpolateMode::Nearest)
            .init();
        let conv = Conv2dConfig::new([in_channels, out_channels], [3, 3])
            .with_padding(PaddingConfig2d::Same)
            .init(device);
        Self { interp, conv }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        self.forward_amp(x, false)
    }

    pub fn forward_amp(&self, x: Tensor<B, 4>, amp_f16: bool) -> Tensor<B, 4> {
        let up = self.interp.forward(x);
        conv2d_amp(&self.conv, up, amp_f16)
    }
}
