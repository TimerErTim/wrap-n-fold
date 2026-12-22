use burn::config::Config;

/// Configuration for the sequence-guided flow-matching backbone Transformer (`WrapnfoldModel`).
#[derive(Config, Debug)]
pub struct WrapnfoldModelConfig {
    /// Hidden embedding width shared by attention and feed-forward layers.
    #[config(default = 128)]
    pub d_model: usize,
    /// Number of parallel attention heads (must divide `d_model`).
    #[config(default = 4)]
    pub num_heads: usize,
    /// Number of stacked Pre-LN Transformer blocks.
    #[config(default = 4)]
    pub num_layers: usize,
    /// Inner hidden width of each block's feed-forward network.
    #[config(default = 256)]
    pub d_ff: usize,
    /// Dropout probability applied inside attention and feed-forward blocks.
    #[config(default = 0.1)]
    pub dropout: f64,
}

impl Default for WrapnfoldModelConfig {
    fn default() -> Self {
        Self::new()
    }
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
    #[config(default = 0.1)]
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
