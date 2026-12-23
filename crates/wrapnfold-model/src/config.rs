use burn::config::Config;

/// Configuration for the hybrid xLSTM + Transformer flow-matching backbone model (`WrapnfoldModel`).
///
/// Defaults define the hardcoded ~250M-parameter production architecture.
#[derive(Config, Debug)]
pub struct WrapnfoldModelConfig {
    /// Hidden embedding width shared by attention, xLSTM, and feed-forward layers.
    #[config(default = 1024)]
    pub d_model: usize,
    /// Number of parallel attention / mLSTM heads (must divide `d_model`).
    #[config(default = 16)]
    pub num_heads: usize,
    /// Number of interleaved `(MLstmBlock, TransformerEncoder)` stages.
    #[config(default = 9)]
    pub num_layers: usize,
    /// Inner hidden width of each Transformer block's feed-forward network.
    #[config(default = 4096)]
    pub d_ff: usize,
    /// Inner hidden width of each xLSTM block's SwiGLU feed-forward network.
    #[config(default = 3072)]
    pub xlstm_d_ff: usize,
    /// Kernel size for the depthwise local motif convolution inside each xLSTM block.
    #[config(default = 5)]
    pub xlstm_conv_kernel: usize,
    /// Maximum sequence length supported by Burn's sinusoidal `PositionalEncoding`.
    #[config(default = 2048)]
    pub max_seq_len: usize,
    /// Dropout probability applied inside attention, xLSTM, and feed-forward blocks.
    #[config(default = 0.1)]
    pub dropout: f64,
}

impl Default for WrapnfoldModelConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Hardcoded default ~250M-parameter configuration for `WrapnfoldModel`.
pub fn default_model_config() -> WrapnfoldModelConfig {
    WrapnfoldModelConfig::default()
}

/// Configuration for the composite backbone flow-matching loss.
#[derive(Config, Debug)]
pub struct LossConfig {
    /// Weight for the implied clean-angle geodesic torsion loss (relative to velocity MSE = 1.0).
    #[config(default = 0.5)]
    pub geodesic_lambda: f32,
    /// Exponent `p` for wrapped angular error `|Δθ|^p` in the geodesic torsion loss.
    #[config(default = 2.0)]
    pub geodesic_p: f32,
    /// Centrality weighting exponent `α` emphasizing interior residues over chain termini.
    #[config(default = 0.5)]
    pub geodesic_alpha: f32,
    /// Weight for the pairwise backbone Euclidean distogram Huber loss.
    #[config(default = 0.5)]
    pub distogram_lambda: f32,
    /// Transition delta (in Å) between quadratic and linear regimes of the distogram Huber loss.
    #[config(default = 1.0)]
    pub distogram_huber_delta: f32,
    /// Upper clamp (in Å) applied symmetrically to predicted and target distances before differencing.
    #[config(default = 20.0)]
    pub distogram_distance_clamp: f32,
    /// Weight for the non-bonded steric clash penalty (`|i - j| > 3`).
    #[config(default = 1.0)]
    pub clash_lambda: f32,
    /// Minimum allowed non-bonded atom distance (in Å) before incurring a clash penalty.
    #[config(default = 2.0)]
    pub clash_threshold: f32,
}

impl Default for LossConfig {
    fn default() -> Self {
        Self::new()
    }
}
