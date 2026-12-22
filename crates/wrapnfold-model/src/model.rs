use std::f32::consts::PI;

use burn::{
    Tensor,
    module::{Module, Param, ParamId},
    nn::{
        Dropout, DropoutConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    },
    tensor::{Bool, Device, Int, TensorData, activation::softmax, s},
};
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::{
    config::WrapnfoldModelConfig,
    domain::NUM_AMINO_ACIDS,
    proteinchains::{
        AminoAcidDistribution, DihedralAngleChain, DihedralSincosChain, lengths_tensor_to_mask,
    },
};

const INPUT_DIM: usize = 4 + 4 + NUM_AMINO_ACIDS;
const OUTPUT_DIM: usize = 2;

#[derive(Debug, Module)]
struct MultiHeadSelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    dropout: Dropout,
    num_heads: usize,
    head_dim: usize,
}

impl MultiHeadSelfAttention {
    fn new(d_model: usize, num_heads: usize, dropout: f64, device: &Device) -> Self {
        assert!(
            d_model.is_multiple_of(num_heads),
            "d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        );
        Self {
            q_proj: LinearConfig::new(d_model, d_model).init(device),
            k_proj: LinearConfig::new(d_model, d_model).init(device),
            v_proj: LinearConfig::new(d_model, d_model).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            dropout: DropoutConfig::new(dropout).init(),
            num_heads,
            head_dim: d_model / num_heads,
        }
    }

    fn forward(&self, x: Tensor<3>, key_padding_mask: Option<&Tensor<2, Bool>>) -> Tensor<3> {
        let [b, l, d] = x.dims();
        let scale = (self.head_dim as f64).sqrt();

        let q = self
            .q_proj
            .forward(x.clone())
            .reshape([b, l, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = self
            .k_proj
            .forward(x.clone())
            .reshape([b, l, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(x)
            .reshape([b, l, self.num_heads, self.head_dim])
            .swap_dims(1, 2);

        let mut scores = q.matmul(k.transpose()) / scale;

        if let Some(valid_mask) = key_padding_mask {
            let pad_mask = valid_mask
                .clone()
                .bool_not()
                .unsqueeze_dim::<3>(1)
                .unsqueeze_dim::<4>(2)
                .repeat_dim(1, self.num_heads)
                .repeat_dim(2, l);
            scores = scores.mask_fill(pad_mask, -1e9);
        }

        let attn = self.dropout.forward(softmax(scores, 3));
        let out = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, l, d]);
        self.out_proj.forward(out)
    }
}

#[derive(Debug, Module)]
struct TransformerBlock {
    norm1: LayerNorm,
    attn: MultiHeadSelfAttention,
    norm2: LayerNorm,
    ff1: Linear,
    ff2: Linear,
    dropout: Dropout,
    activation: Gelu,
}

impl TransformerBlock {
    fn new(d_model: usize, num_heads: usize, d_ff: usize, dropout: f64, device: &Device) -> Self {
        Self {
            norm1: LayerNormConfig::new(d_model).init(device),
            attn: MultiHeadSelfAttention::new(d_model, num_heads, dropout, device),
            norm2: LayerNormConfig::new(d_model).init(device),
            ff1: LinearConfig::new(d_model, d_ff).init(device),
            ff2: LinearConfig::new(d_ff, d_model).init(device),
            dropout: DropoutConfig::new(dropout).init(),
            activation: Gelu::new(),
        }
    }

    fn forward(&self, x: Tensor<3>, key_padding_mask: Option<&Tensor<2, Bool>>) -> Tensor<3> {
        let h = self.attn.forward(self.norm1.forward(x.clone()), key_padding_mask);
        let x = x + self.dropout.forward(h);
        let ff = self
            .ff2
            .forward(self.dropout.forward(self.activation.forward(self.ff1.forward(self.norm2.forward(x.clone())))));
        x + self.dropout.forward(ff)
    }
}

#[derive(Debug, Module)]
pub struct WrapnfoldModel {
    input_proj: Linear,
    time_proj1: Linear,
    time_proj2: Linear,
    scale_proj: Linear,
    blocks: Vec<TransformerBlock>,
    out_norm: LayerNorm,
    out_proj: Linear,
    activation: Gelu,
    #[module(skip)]
    d_model: usize,
    train_step: Param<Tensor<1, Int>>,
}

impl WrapnfoldModel {
    /// Coarse-to-fine downsampling factors; multiplied total is 16 (`L/16 -> L/4 -> L/1`).
    pub const GOARSITY_FACTORS: [usize; 3] = [4, 4, 1];

    /// Ordered refinement scales from coarsest to finest: `[16, 4, 1]`.
    pub fn coarsity_schedule() -> [usize; 3] {
        let total: usize = Self::GOARSITY_FACTORS.iter().product();
        let mut scales = [1usize; 3];
        let mut current = total;
        for (i, slot) in scales.iter_mut().enumerate() {
            *slot = current;
            current /= Self::GOARSITY_FACTORS[i];
        }
        scales
    }

    pub fn new(config: &WrapnfoldModelConfig, device: &Device) -> Self {
        let d = config.d_model;
        let blocks = (0..config.num_layers)
            .map(|_| {
                TransformerBlock::new(d, config.num_heads, config.d_ff, config.dropout, device)
            })
            .collect();

        Self {
            input_proj: LinearConfig::new(INPUT_DIM, d).init(device),
            time_proj1: LinearConfig::new(d, d).init(device),
            time_proj2: LinearConfig::new(d, d).init(device),
            scale_proj: LinearConfig::new(1, d).init(device),
            blocks,
            out_norm: LayerNormConfig::new(d).init(device),
            out_proj: LinearConfig::new(d, OUTPUT_DIM).init(device),
            activation: Gelu::new(),
            d_model: d,
            train_step: Param::initialized(ParamId::new(), Tensor::<1, Int>::zeros([1], device)),
        }
    }

    fn device(&self) -> Device {
        self.out_proj.weight.device()
    }

    /// Returns the persisted global optimizer step count stored in the model.
    pub fn train_step(&self) -> usize {
        self.train_step.val().into_scalar::<i64>().max(0) as usize
    }

    /// Increments the persisted global optimizer step count and returns the new value.
    pub fn increment_train_step(&mut self) -> usize {
        let next = self.train_step.val().add_scalar(1);
        let val = next.clone().into_scalar::<i64>().max(0) as usize;
        self.train_step = Param::initialized(self.train_step.id, next);
        val
    }

    /// Predicts wrapped angular flow velocity `v_θ ∈ [-π, π)` as a `DihedralAngleChain`
    /// given noised `x_t`, coarser `previous`, amino acid distribution, timestep `t ∈ [0, 1]`,
    /// and coarsity scale `k`.
    pub fn step(
        &self,
        noised: DihedralSincosChain,
        previous: DihedralSincosChain,
        amino_acid_distribution: &AminoAcidDistribution,
        t: Tensor<1>,
        k: Tensor<1, Int>,
        length_mask: Option<&Tensor<2, Bool>>,
    ) -> DihedralAngleChain {
        let [b, l, _] = noised.vectors.dims();
        let x_in = Tensor::cat(
            vec![
                noised.vectors,
                previous.vectors,
                amino_acid_distribution.probabilities.clone(),
            ],
            2,
        );
        let mut h = self.input_proj.forward(x_in);

        // Positional encoding along sequence dimension
        let pos = sinusoidal_encoding(l, self.d_model, &self.device()).unsqueeze_dim::<3>(0);
        h = h + pos;

        // Timestep conditioning [B, 1, D]
        let t_emb = self.time_embedding(t, b).unsqueeze_dim::<3>(1);
        h = h + t_emb;

        // Log-coarsity conditioning [B, 1, D]
        let k_feat = (k.clone().float() + 1.0).log().unsqueeze_dim::<2>(1);
        let k_emb = self.scale_proj.forward(k_feat).unsqueeze_dim::<3>(1);
        h = h + k_emb;

        for block in &self.blocks {
            h = block.forward(h, length_mask);
        }

        let out = self.out_proj.forward(self.out_norm.forward(h));
        let owned_mask;
        let mask_ref = match length_mask {
            Some(m) => m,
            None => {
                owned_mask = Tensor::<2, Bool>::from_data(
                    TensorData::new(vec![true; b * l], [b, l]),
                    &self.device(),
                );
                &owned_mask
            }
        };
        DihedralAngleChain::new(out, mask_ref, k)
    }

    /// Classifier-free guided velocity step blending unconditional and conditioned predictions
    /// in tangent space: `v_cfg = v_uncond + cfg_scale * (v_cond - v_uncond)`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_cfg(
        &self,
        noised: DihedralSincosChain,
        previous: DihedralSincosChain,
        amino_acid_distribution: &AminoAcidDistribution,
        t: Tensor<1>,
        k: Tensor<1, Int>,
        length_mask: Option<&Tensor<2, Bool>>,
        cfg_scale: f64,
    ) -> DihedralAngleChain {
        let [b, l, _] = noised.vectors.dims();
        let cond = self.step(
            noised.clone(),
            previous.clone(),
            amino_acid_distribution,
            t.clone(),
            k.clone(),
            length_mask,
        );
        if (cfg_scale - 1.0).abs() < 1e-6 {
            return cond;
        }
        let uncond_aa = AminoAcidDistribution::zeros(
            amino_acid_distribution.batch_size(),
            amino_acid_distribution.chain_length(),
            &self.device(),
        );
        let uncond = self.step(noised, previous, &uncond_aa, t, k.clone(), length_mask);
        let blended = uncond.angles.clone() + (cond.angles - uncond.angles) * cfg_scale;
        let owned_mask;
        let mask_ref = match length_mask {
            Some(m) => m,
            None => {
                owned_mask = Tensor::<2, Bool>::from_data(
                    TensorData::new(vec![true; b * l], [b, l]),
                    &self.device(),
                );
                &owned_mask
            }
        };
        DihedralAngleChain::new(blended, mask_ref, k)
    }

    /// Runs coarse-to-fine flow-matching generation across scales `[16, 4, 1]` using `seed`
    /// for all initial noise sampling.
    pub fn run(
        &self,
        amino_acid_distribution: &AminoAcidDistribution,
        steps: usize,
        cfg_scale: f64,
        seed: u64,
    ) -> DihedralAngleChain {
        assert!(steps >= 1, "steps must be >= 1");
        let b = amino_acid_distribution.batch_size();
        let full_len = amino_acid_distribution.chain_length();
        let schedule = Self::coarsity_schedule();
        let mut rng = StdRng::seed_from_u64(seed);

        let dev = self.device();
        let init_len = full_len.div_ceil(schedule[0]);
        let mut previous = DihedralAngleChain::zeroes(b, init_len, &dev);

        for (stage, &scale) in schedule.iter().enumerate() {
            let stage_len = full_len.div_ceil(scale);
            let down_aa = amino_acid_distribution.downsample(scale);
            let stage_mask = lengths_tensor_to_mask(&down_aa.lengths, stage_len, &dev);
            let prev_aligned = previous.slice_length(stage_len);
            let previous_sincos = prev_aligned.sincos();
            let k_tensor = Tensor::<1, Int>::full([b], scale as i64, &dev);

            let noise: Vec<Vec<(f32, f32)>> = (0..b)
                .map(|_| {
                    (0..stage_len)
                        .map(|_| (rng.random_range(-PI..PI), rng.random_range(-PI..PI)))
                        .collect()
                })
                .collect();
            let mut x_t = DihedralAngleChain::from_dihedrals_vec(noise, stage_len, &dev);

            let dt = 1.0 / steps as f64;
            for i in 0..steps {
                let t_val = i as f64 * dt;
                let t_tensor = Tensor::<1>::full([b], t_val, &dev);
                let v_pred = self.step_cfg(
                    x_t.clone().sincos(),
                    previous_sincos.clone(),
                    &down_aa,
                    t_tensor,
                    k_tensor.clone(),
                    Some(&stage_mask),
                    cfg_scale,
                );
                x_t = DihedralAngleChain::new(
                    x_t.angles + v_pred.angles * dt,
                    &stage_mask,
                    x_t.goarsity,
                );
            }

            if stage + 1 < schedule.len() {
                let next_scale = schedule[stage + 1];
                let factor = scale / next_scale;
                previous = x_t.upsample(factor);
            } else {
                previous = x_t.slice_length(full_len);
            }
        }

        previous
    }

    fn time_embedding(&self, t: Tensor<1>, batch_size: usize) -> Tensor<2> {
        let dev = self.device();
        let half = self.d_model / 2;
        let freqs: Vec<f32> = (0..half)
            .map(|i| (-((i as f32) / (half.max(1) as f32)) * 10_000.0_f32.ln()).exp())
            .collect();
        let freq_t = Tensor::<1>::from_data(freqs.as_slice(), &dev).unsqueeze_dim::<2>(0);
        let args = t.unsqueeze_dim::<2>(1) * freq_t;
        let mut emb = Tensor::cat(vec![args.clone().sin(), args.cos()], 1);
        if emb.dims()[1] < self.d_model {
            let pad = Tensor::zeros([batch_size, self.d_model - emb.dims()[1]], &dev);
            emb = Tensor::cat(vec![emb, pad], 1);
        } else if emb.dims()[1] > self.d_model {
            emb = emb.slice(s![.., ..self.d_model]);
        }
        let h = self.activation.forward(self.time_proj1.forward(emb));
        self.time_proj2.forward(h)
    }
}

fn sinusoidal_encoding(seq_len: usize, d_model: usize, device: &Device) -> Tensor<2> {
    let mut data = vec![0.0f32; seq_len * d_model];
    for pos in 0..seq_len {
        for i in 0..(d_model / 2) {
            let div = (10_000.0_f32).powf((2 * i) as f32 / d_model as f32);
            let angle = pos as f32 / div;
            data[pos * d_model + 2 * i] = angle.sin();
            if 2 * i + 1 < d_model {
                data[pos * d_model + 2 * i + 1] = angle.cos();
            }
        }
    }
    Tensor::<1>::from_data(data.as_slice(), device).reshape([seq_len, d_model])
}
