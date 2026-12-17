use burn::config::Config;

/// Configuration for the spatio-temporal depixelizer U-Net (`DepixyNet`).
#[derive(Config, Debug)]
pub struct DepixyModelConfig {
    /// Base channel count C0 at full spatial resolution (levels use C0, 2*C0, 4*C0, 6*C0).
    #[config(default = 32)]
    pub base_channels: usize,
    /// Number of groups for `GroupNorm` inside residual blocks.
    #[config(default = 8)]
    pub num_groups: usize,
    /// Negative slope for `LeakyRelu` activations.
    #[config(default = 0.1)]
    pub leaky_relu_slope: f64,
    /// Channel reduction factor for `ChannelSE` squeeze-and-excitation blocks.
    #[config(default = 4)]
    pub se_reduction: usize,
    /// Number of 3D temporal-spatial residual blocks in the bottleneck.
    #[config(default = 2)]
    pub num_temporal_blocks: usize,
}

impl Default for DepixyModelConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Configuration for the composite spatio-temporal depixelizer loss.
#[derive(Config, Debug)]
pub struct DepixyLossConfig {
    /// Weight for masked Charbonnier reconstruction loss inside pixelated regions.
    #[config(default = 1.0)]
    pub w_masked: f32,
    /// Weight for unmasked L1 identity preservation loss outside pixelated regions.
    #[config(default = 0.25)]
    pub w_unmasked: f32,
    /// Weight for finite-difference spatial gradient/edge loss inside masked regions.
    #[config(default = 0.20)]
    pub w_grad: f32,
    /// Weight for temporal consistency loss across consecutive frames.
    #[config(default = 0.35)]
    pub w_temporal: f32,
    /// Charbonnier smoothing epsilon (`sqrt(diff^2 + eps^2)`).
    #[config(default = 1e-3)]
    pub charbonnier_eps: f32,
    /// Weight for 2nd-order 4-neighbor Laplacian edge/detail loss inside & around masks (Stage 2).
    #[config(default = 0.0)]
    pub w_laplacian: f32,
}

impl Default for DepixyLossConfig {
    fn default() -> Self {
        Self::new()
    }
}
