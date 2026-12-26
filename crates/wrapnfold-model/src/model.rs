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

const AA_STEM_DIM: usize = 128;
const INPUT_DIM: usize = 4 + AA_STEM_DIM;
const OUTPUT_DIM: usize = 2;

/// Multi-scale residual 1D-CNN stem for local protein sequence motif extraction at full resolution.
///
/// Combines parallel `k = 3, 7, 15` convolutions (turns, helix turns, longer motifs) followed by
/// two dilated depthwise-separable residual blocks (`dilation = 1, 2`).
#[derive(Debug, Module)]
struct AaMotifEncoder {
    in_proj: Linear,
    branch_k3: Conv1d,
    branch_k7: Conv1d,
    branch_k15: Conv1d,
    fuse: Linear,
    fuse_norm: LayerNorm,
    res_dw1: Conv1d,
    res_pw1: Linear,
    res_norm1: LayerNorm,
    res_dw2: Conv1d,
    res_pw2: Linear,
    res_norm2: LayerNorm,
    dropout: Dropout,
}

impl AaMotifEncoder {
    fn new(in_dim: usize, hidden_dim: usize, dropout: f64, device: &Device) -> Self {
        let branch_dim = hidden_dim / 2;
        Self {
            in_proj: LinearConfig::new(in_dim, hidden_dim).init(device),
            branch_k3: Conv1dConfig::new(hidden_dim, branch_dim, 3)
                .with_padding(PaddingConfig1d::Same)
                .init(device),
            branch_k7: Conv1dConfig::new(hidden_dim, branch_dim, 7)
                .with_padding(PaddingConfig1d::Same)
                .init(device),
            branch_k15: Conv1dConfig::new(hidden_dim, branch_dim, 15)
                .with_padding(PaddingConfig1d::Same)
                .init(device),
            fuse: LinearConfig::new(branch_dim * 3, hidden_dim).init(device),
            fuse_norm: LayerNormConfig::new(hidden_dim).init(device),
            res_dw1: Conv1dConfig::new(hidden_dim, hidden_dim, 5)
                .with_padding(PaddingConfig1d::Same)
                .with_groups(hidden_dim)
                .with_dilation(1)
                .init(device),
            res_pw1: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            res_norm1: LayerNormConfig::new(hidden_dim).init(device),
            res_dw2: Conv1dConfig::new(hidden_dim, hidden_dim, 5)
                .with_padding(PaddingConfig1d::Explicit(4, 4))
                .with_groups(hidden_dim)
                .with_dilation(2)
                .init(device),
            res_pw2: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            res_norm2: LayerNormConfig::new(hidden_dim).init(device),
            dropout: DropoutConfig::new(dropout).init(),
        }
    }

    fn forward(&self, probs: Tensor<3>) -> Tensor<3> {
        let x0 = silu(self.in_proj.forward(probs));
        let xc = x0.clone().swap_dims(1, 2);

        let b3 = silu(self.branch_k3.forward(xc.clone())).swap_dims(1, 2);
        let b7 = silu(self.branch_k7.forward(xc.clone())).swap_dims(1, 2);
        let b15 = silu(self.branch_k15.forward(xc)).swap_dims(1, 2);
        let fused = self
            .fuse_norm
            .forward(self.fuse.forward(Tensor::cat(vec![b3, b7, b15], 2)));
        let h = x0 + self.dropout.forward(silu(fused));

        let r1 = silu(
            self.res_dw1
                .forward(self.res_norm1.forward(h.clone()).swap_dims(1, 2)),
        )
        .swap_dims(1, 2);
        let h = h + self.dropout.forward(self.res_pw1.forward(r1));

        let r2 = silu(
            self.res_dw2
                .forward(self.res_norm2.forward(h.clone()).swap_dims(1, 2)),
        )
        .swap_dims(1, 2);
        h + self.dropout.forward(self.res_pw2.forward(r2))
    }
}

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
    aa_encoder: AaMotifEncoder,
    pos_enc: PositionalEncoding,
    time_proj1: Linear,
    time_proj2: Linear,
    stages: Vec<HybridStage>,
    out_norm: LayerNorm,
    out_proj: Linear,
    activation: Gelu,
    #[module(skip)]
    d_model: usize,
    train_step: Param<Tensor<1, Int>>,
}

impl WrapnfoldModel {
    pub fn new(config: &WrapnfoldModelConfig, device: &Device) -> Self {
        let d = config.d_model;
        let stages = (0..config.num_layers)
            .map(|_| HybridStage::new(config, device))
            .collect();

        Self {
            input_proj: LinearConfig::new(INPUT_DIM, d).init(device),
            aa_encoder: AaMotifEncoder::new(NUM_AMINO_ACIDS, AA_STEM_DIM, config.dropout, device),
            pos_enc: PositionalEncodingConfig::new(d)
                .with_max_sequence_size(config.max_seq_len)
                .init(device),
            time_proj1: LinearConfig::new(d, d).init(device),
            time_proj2: LinearConfig::new(d, d).init(device),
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
    /// given noised `x_t`, amino acid distribution (aggregated via local `Conv1d`), and
    /// timestep `t ∈ [0, 1]`.
    pub fn step(
        &self,
        noised: DihedralSincosChain,
        amino_acid_distribution: &AminoAcidDistribution,
        t: Tensor<1>,
        length_mask: Option<&Tensor<2, Bool>>,
    ) -> DihedralAngleChain {
        let [b, l, _] = noised.vectors.dims();
        let aa_feats = self
            .aa_encoder
            .forward(amino_acid_distribution.probabilities.clone());
        let x_in = Tensor::cat(vec![noised.vectors, aa_feats], 2);
        let mut h = self.pos_enc.forward(self.input_proj.forward(x_in));

        // Timestep conditioning [B, 1, D]
        let t_emb = self.time_embedding(t, b).unsqueeze_dim::<3>(1);
        h = h + t_emb;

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
        DihedralAngleChain::new(out, mask_ref)
    }

    /// Classifier-free guided velocity step blending unconditional and conditioned predictions
    /// in tangent space: `v_cfg = v_uncond + cfg_scale * (v_cond - v_uncond)`.
    pub fn step_cfg(
        &self,
        noised: DihedralSincosChain,
        amino_acid_distribution: &AminoAcidDistribution,
        t: Tensor<1>,
        length_mask: Option<&Tensor<2, Bool>>,
        cfg_scale: f64,
    ) -> DihedralAngleChain {
        let [b, l, _] = noised.vectors.dims();
        let cond = self.step(
            noised.clone(),
            amino_acid_distribution,
            t.clone(),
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
        let uncond = self.step(noised, &uncond_aa, t, length_mask);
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
        DihedralAngleChain::new(blended, mask_ref)
    }

    /// Runs full-resolution Euler flow-matching generation using `seed` for initial noise.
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
        let mut rng = StdRng::seed_from_u64(seed);
        let dev = self.device();
        let mask = lengths_tensor_to_mask(&amino_acid_distribution.lengths, full_len, &dev);

        let noise: Vec<Vec<(f32, f32)>> = (0..b)
            .map(|_| {
                (0..full_len)
                    .map(|_| (rng.random_range(-PI..PI), rng.random_range(-PI..PI)))
                    .collect()
            })
            .collect();
        let mut x_t = DihedralAngleChain::from_dihedrals_vec(noise, full_len, &dev);

        let dt = 1.0 / steps as f64;
        for i in 0..steps {
            let t_val = i as f64 * dt;
            let t_tensor = Tensor::<1>::full([b], t_val, &dev);
            let v_pred = self.step_cfg(
                x_t.clone().sincos(),
                amino_acid_distribution,
                t_tensor,
                Some(&mask),
                cfg_scale,
            );
            x_t = DihedralAngleChain::new(x_t.angles + v_pred.angles * dt, &mask);
        }

        x_t.slice_length(full_len)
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
