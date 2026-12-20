use burn::Tensor;

use crate::proteinchains::{AminoAcidDistribution, TorsionAngledChain};

pub struct InferenceBatch {
    pub amino_acid_distribution: AminoAcidDistribution,
    pub previous: TorsionAngledChain,
    pub noised: TorsionAngledChain,
    pub t: f64,
    pub k: u32,
}

pub struct TrainingBatch {
    pub pooled_aa_distr: AminoAcidDistribution,
    pub noised_x_t: TorsionAngledChain,
    pub target_x: TorsionAngledChain,
    pub goarser_x_pred: TorsionAngledChain,
    pub batch_size: usize,
    pub chain_length: usize,
    pub t: Tensor<1>,
    pub k: Tensor<1>,
}
