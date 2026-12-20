use std::ops::Mul;

use burn::{Tensor, module::Module, tensor::{Device, Int}};

use crate::{domain::AminoAcid, proteinchains::{AminoAcidDistribution, DihedralAngleChain, DihedralSincosChain}};


#[derive(Debug, Module)]
pub struct WrapnfoldModel {
    #[module(skip)]
    device: Device,
}

impl WrapnfoldModel {
    pub const GOARSITY_FACTORS: [usize; 3] = [4, 4, 1];

    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
        }
    }

    pub fn step(&self, noised: DihedralSincosChain, previous: DihedralSincosChain, amino_acid_distribution: &AminoAcidDistribution, t: Tensor<1>, k: Tensor<1, Int>) -> DihedralAngleChain {
        unimplemented!()
    }

    pub fn run(&self, amino_acid_distribution: &AminoAcidDistribution, steps: usize) -> DihedralAngleChain {
        let d_t = Tensor::from_data([1.0 / (steps as f64)], &self.device);
        
        let mut current_goarsity = Self::GOARSITY_FACTORS.clone().into_iter().reduce(Mul::mul).unwrap();
        
        let mut previous = DihedralAngleChain::zeroes(amino_acid_distribution.batch_size(), amino_acid_distribution.chain_length() / current_goarsity, &self.device);
        for k in Self::GOARSITY_FACTORS.iter().rev() {
            let downsampled_amino_acid_distribution = amino_acid_distribution.clone().downsample(current_goarsity as u32);
            let current_goarsity_tensor = Tensor::from_data([current_goarsity as i32], &self.device);
            
            let mut noised = DihedralAngleChain::random_uniform(amino_acid_distribution.batch_size(), amino_acid_distribution.chain_length() / current_goarsity, &self.device);
            let previous_sincos = previous.sincos();
            // Refine this layers random noise
            for i in 0..steps {
                let t = d_t.clone() * i as f64;
                noised = self.step(noised.sincos(), previous_sincos.clone(), &downsampled_amino_acid_distribution, t, current_goarsity_tensor.clone());
            }

            previous = noised.upsample(*k as u32);
            current_goarsity /= *k;
        }

        return previous;
    }
}
