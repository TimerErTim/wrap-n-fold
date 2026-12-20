use burn::{Tensor, tensor::Device};

use crate::{domain::AminoAcid, proteinchains::{AminoAcidDistribution, TorsionAngledChain, TorsionSincosChain}};


pub struct WrapnfoldModel {

}

impl WrapnfoldModel {
    pub fn new(device: &Device) -> Self {
        Self {
            device,
        }
    }

    pub fn step(&self, noised: TorsionSincosChain, previous: TorsionSincosChain, amino_acid_distribution: &AminoAcidDistribution, t: Tensor<1>, k: Tensor<1>) -> TorsionAngledChain {
        
    }

    pub fn run(&self, amino_acid_distribution: &AminoAcidDistribution, steps: usize) -> TorsionAngledChain {
        let d_t = Tensor::from_data([1 / (steps as f64)], self.device);
        
        let goarsity_factors = [4, 4, 1];
        let mut current_goarsity = *goarsity_factors.iter().reduce(i32::mul).unwrap();
        
        let mut previous = TorsionAngledChain::zeroes(amino_acid_distribution.batch_size, amino_acid_distribution.chain_length / current_goarsity, self.device);
        for k in goarsity_factors.iter().rev() {
            let downsampled_amino_acid_distribution = amino_acid_distribution.clone().downsample(current_goarsity);
            let current_goarsity_tensor = Tensor::from_data([current_goarsity as i32], self.device);
            
            let mut noised = TorsionAngledChain::random_uniform(amino_acid_distribution.batch_size, amino_acid_distribution.chain_length / current_goarsity, self.device);
            let previous_sincos = previous.sincos();
            // Refine this layers random noise
            for i in 0..steps {
                let t = d_t * i as f64;
                noised = self.step(noised.sincos(), previous_sincos.clone(), &downsampled_amino_acid_distribution, t, current_goarsity_tensor);
            }

            previous = noised.upsample(*k);
            current_goarsity /= *k;
        }

        return previous;
    }
}
