use burn::config::Config;

#[derive(Config, Debug)]
pub struct WrapnfoldModelConfig {
    #[config(default = 128)]
    pub d_model: usize,
    #[config(default = 4)]
    pub num_heads: usize,
    #[config(default = 4)]
    pub num_layers: usize,
    #[config(default = 256)]
    pub d_ff: usize,
    #[config(default = 0.1)]
    pub dropout: f64,
    #[config(default = 0.1)]
    pub cfg_dropout_prob: f64,
}

impl Default for WrapnfoldModelConfig {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Config, Debug)]
pub struct LossConfig {
    #[config(default = 2.0)]
    pub geodesic_p: f32,
    #[config(default = 0.5)]
    pub geodesic_alpha: f32,
    #[config(default = 0.5)]
    pub distogram_lambda: f32,
    #[config(default = 1.0)]
    pub distogram_huber_delta: f32,
    #[config(default = 20.0)]
    pub distogram_distance_clamp: f32,
    #[config(default = 0.1)]
    pub clash_lambda: f32,
    #[config(default = 2.0)]
    pub clash_threshold: f32,
}

impl Default for LossConfig {
    fn default() -> Self {
        Self::new()
    }
}
