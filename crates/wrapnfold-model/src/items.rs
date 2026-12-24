use burn::{Tensor, tensor::Bool};

use crate::proteinchains::{
    AminoAcidDistribution, ChainBackboneDistances, DihedralAngleChain, DihedralSincosChain,
};

#[derive(Debug, Clone)]
pub struct InferenceBatch {
    pub aa_distr: AminoAcidDistribution,
    pub target_angles: DihedralAngleChain,
    pub target_selfdistance: ChainBackboneDistances,

    pub length_mask: Tensor<2, Bool>,
    pub batch_size: usize,
    pub chain_length: usize,
}

#[derive(Debug, Clone)]
pub struct TrainBatch {
    pub aa_distr: AminoAcidDistribution,
    pub raw_aa_distr: AminoAcidDistribution,
    pub x_t: DihedralSincosChain,
    pub x_k_pred: DihedralSincosChain,
    pub t: Tensor<1>,
    pub k: Tensor<1>,

    pub target_angles: DihedralAngleChain,
    pub target_velocity: Tensor<3>,
    pub target_selfdistance: ChainBackboneDistances,

    pub length_mask: Tensor<2, Bool>,
    pub batch_size: usize,
    pub chain_length: usize,
}
