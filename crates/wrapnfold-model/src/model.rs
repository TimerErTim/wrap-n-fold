use std::f32::consts::PI;

use burn::{
    Tensor,
    module::{Module, Param, ParamId},
    nn::{
        Dropout, DropoutConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig,
        PaddingConfig1d, PositionalEncoding, PositionalEncodingConfig, SwiGlu, SwiGluConfig,
        conv::{Conv1d, Conv1dConfig},
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    },
    tensor::{
        Bool, Device, Int, TensorData,
        activation::{log_sigmoid, sigmoid, silu, softmax},
        s,
    },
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

/// Bidirectional parallel Matrix-memory xLSTM (`mLSTM`) block reusing `burn::nn` modules:
/// depthwise `Conv1d` local motif mixing, stabilized exponential input/forget gating over
/// multi-head matrix memory, output gating, and a `SwiGlu` feed-forward sub-layer.
#[derive(Debug, Module)]
struct MLstmBlock {
    norm1: LayerNorm,
    local_conv: Conv1d,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    i_gate: Linear,
    f_gate: Linear,
    o_gate: Linear,
    mem_norm: LayerNorm,
    out_proj: Linear,
    norm2: LayerNorm,
    swiglu: SwiGlu,
    ff_down: Linear,
    dropout: Dropout,
    num_heads: usize,
    head_dim: usize,
}

impl MLstmBlock {
    fn new(
        d_model: usize,
        num_heads: usize,
        xlstm_d_ff: usize,
        conv_kernel: usize,
        dropout: f64,
        device: &Device,
    ) -> Self {
        assert!(
            d_model.is_multiple_of(num_heads),
            "d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        );
        Self {
            norm1: LayerNormConfig::new(d_model).init(device),
            local_conv: Conv1dConfig::new(d_model, d_model, conv_kernel)
                .with_padding(PaddingConfig1d::Same)
                .with_groups(d_model)
                .init(device),
            q_proj: LinearConfig::new(d_model, d_model).init(device),
            k_proj: LinearConfig::new(d_model, d_model).init(device),
            v_proj: LinearConfig::new(d_model, d_model).init(device),
            i_gate: LinearConfig::new(d_model, num_heads).init(device),
            f_gate: LinearConfig::new(d_model, num_heads).init(device),
            o_gate: LinearConfig::new(d_model, d_model).init(device),
            mem_norm: LayerNormConfig::new(d_model).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            norm2: LayerNormConfig::new(d_model).init(device),
            swiglu: SwiGluConfig::new(d_model, xlstm_d_ff).init(device),
            ff_down: LinearConfig::new(xlstm_d_ff, d_model).init(device),
            dropout: DropoutConfig::new(dropout).init(),
            num_heads,
            head_dim: d_model / num_heads,
        }
    }

    fn forward(&self, x: Tensor<3>, valid_mask: Option<&Tensor<2, Bool>>) -> Tensor<3> {
        let [b, l, d] = x.dims();
        let scale = (self.head_dim as f64).sqrt();

        let h = self.norm1.forward(x.clone());
        let h_conv = silu(self.local_conv.forward(h.clone().swap_dims(1, 2))).swap_dims(1, 2);

        let q = self
            .q_proj
            .forward(h_conv.clone())
            .reshape([b, l, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = self
            .k_proj
            .forward(h_conv.clone())
            .reshape([b, l, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(h.clone())
            .reshape([b, l, self.num_heads, self.head_dim])
            .swap_dims(1, 2);

        // Stabilized log-space input and bidirectional decay gates per head: [B, H, L]
        let i_log = (self.i_gate.forward(h.clone()) / 4.0).tanh() * 4.0;
        let i_log = i_log.swap_dims(1, 2);
        let f_log = log_sigmoid(self.f_gate.forward(h.clone())).swap_dims(1, 2);

        // Additive log-gate bias onto parallel matrix-memory logits (avoids exp overflow).
        let mut logits = q.matmul(k.transpose()) / scale;
        let i_bias = i_log.unsqueeze_dim::<4>(2); // [B, H, 1, L]
        let f_bias = f_log.unsqueeze_dim::<4>(3); // [B, H, L, 1]
        logits = logits + i_bias + f_bias;

        if let Some(mask) = valid_mask {
            let pad_mask = mask
                .clone()
                .bool_not()
                .reshape([b, 1, 1, l]);
            logits = logits.mask_fill(pad_mask, -1e9);
        }

        let weights = self.dropout.forward(softmax(logits, 3));
        let mem = weights.matmul(v).swap_dims(1, 2).reshape([b, l, d]);
        let gated = self.mem_norm.forward(mem) * sigmoid(self.o_gate.forward(h));
        let x = x + self.dropout.forward(self.out_proj.forward(gated));

        let ff = self.ff_down.forward(
            self.dropout
                .forward(self.swiglu.forward(self.norm2.forward(x.clone()))),
        );
        x + self.dropout.forward(ff)
    }
}

/// One interleaved hybrid stage combining local-memory `MLstmBlock` and global `TransformerEncoder`.
#[derive(Debug, Module)]
struct HybridStage {
    xlstm: MLstmBlock,
    transformer: TransformerEncoder,
}

impl HybridStage {
    fn new(config: &WrapnfoldModelConfig, device: &Device) -> Self {
        let xlstm = MLstmBlock::new(
            config.d_model,
            config.num_heads,
            config.xlstm_d_ff,
            config.xlstm_conv_kernel,
            config.dropout,
            device,
        );
        let transformer = TransformerEncoderConfig::new(
            config.d_model,
            config.d_ff,
            config.num_heads,
            1,
        )
        .with_dropout(config.dropout)
        .with_norm_first(true)
        .init(device);

        Self { xlstm, transformer }
    }

    fn forward(&self, x: Tensor<3>, valid_mask: Option<&Tensor<2, Bool>>) -> Tensor<3> {
        let h = self.xlstm.forward(x, valid_mask);
        let mut input = TransformerEncoderInput::new(h);
        if let Some(mask) = valid_mask {
            // Burn's TransformerEncoder expects true = masked/padding position.
            input = input.mask_pad(mask.clone().bool_not());
        }
        self.transformer.forward(input)
    }
}

#[derive(Debug, Module)]
pub struct WrapnfoldModel {
    input_proj: Linear,
    aa_down_k16: Conv1d,
    pos_enc: PositionalEncoding,
    time_proj1: Linear,
    time_proj2: Linear,
    scale_proj: Linear,
    stages: Vec<HybridStage>,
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
        let stages = (0..config.num_layers)
            .map(|_| HybridStage::new(config, device))
            .collect();

        Self {
            input_proj: LinearConfig::new(INPUT_DIM, d).init(device),
            aa_down_k16: Conv1dConfig::new(NUM_AMINO_ACIDS, NUM_AMINO_ACIDS, 16)
                .with_stride(16)
                .with_padding(PaddingConfig1d::Valid)
                .init(device),
            pos_enc: PositionalEncodingConfig::new(d)
                .with_max_sequence_size(config.max_seq_len)
                .init(device),
            time_proj1: LinearConfig::new(d, d).init(device),
            time_proj2: LinearConfig::new(d, d).init(device),
            scale_proj: LinearConfig::new(1, d).init(device),
            stages,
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
        let mut h = self.pos_enc.forward(self.input_proj.forward(x_in));

        // Timestep conditioning [B, 1, D]
        let t_emb = self.time_embedding(t, b).unsqueeze_dim::<3>(1);
        h = h + t_emb;

        // Log-coarsity conditioning [B, 1, D]
        let k_feat = (k.clone().float() + 1.0).log().unsqueeze_dim::<2>(1);
        let k_emb = self.scale_proj.forward(k_feat).unsqueeze_dim::<3>(1);
        h = h + k_emb;

        for stage in &self.stages {
            h = stage.forward(h, length_mask);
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

    /// Downsamples a full-resolution amino acid distribution by 16x using a learned strided
    /// `Conv1d` that preserves residue order inside each 16-residue window.
    pub fn downsample_aa_k16(&self, raw_aa: &AminoAcidDistribution) -> AminoAcidDistribution {
        let [b, l, c] = raw_aa.probabilities.dims();
        let dev = self.device();
        let chunks = l.div_ceil(16);
        let padded_len = chunks * 16;
        let probs = if padded_len > l {
            let pad = Tensor::zeros([b, padded_len - l, c], &dev);
            Tensor::cat(vec![raw_aa.probabilities.clone(), pad], 1)
        } else {
            raw_aa.probabilities.clone()
        };
        let down = self
            .aa_down_k16
            .forward(probs.swap_dims(1, 2))
            .swap_dims(1, 2);
        let lengths = raw_aa.lengths.clone().add_scalar(15).div_scalar(16);
        AminoAcidDistribution {
            probabilities: down,
            goarsity: raw_aa.goarsity.clone().mul_scalar(16),
            lengths,
        }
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
            let down_aa = if scale == 16 {
                self.downsample_aa_k16(amino_acid_distribution)
            } else {
                amino_acid_distribution.downsample(scale)
            };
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
