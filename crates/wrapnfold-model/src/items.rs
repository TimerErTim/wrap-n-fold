use burn::{Tensor, tensor::Bool};

use crate::proteinchains::{AminoAcidDistribution, ChainBackboneDistances, DihedralAngleChain, DihedralSincosChain};

pub struct InferenceBatch {
    pub amino_acid_distribution: AminoAcidDistribution,
    pub previous: DihedralAngleChain,
    pub noised: DihedralAngleChain,
    pub t: f64,
    pub k: u32,
}

#[derive(Debug, Clone)]
pub struct TrainBatch {
    // Inputs
    pub aa_distr: AminoAcidDistribution,
    pub x_t: DihedralSincosChain,
    /// Already upscaled to the same scale as x_t
    pub x_k_pred: DihedralSincosChain,
    pub t: Tensor<1>,
    pub k: Tensor<1>,

    // Targets
    pub x_angles: DihedralAngleChain,
    pub x_selfdistances: ChainBackboneDistances,

    // Metadata
    pub length_mask: Tensor<2, Bool>,
    pub batch_size: usize,
    pub chain_length: usize,
}
