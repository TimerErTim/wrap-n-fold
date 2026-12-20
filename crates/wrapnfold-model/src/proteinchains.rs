use std::{f64::consts::PI, ops::Sub};

use burn::{
    Tensor, tensor::{Bool, Device, Distribution, Int, TensorData, s},
};

use crate::domain::{AminoAcid, L_C_N, L_CA_C, L_N_CA, THETA_C_N_CA, THETA_CA_C_N, THETA_N_CA_C, angular_difference};

/// Torsion angles for an amino acid chain. Measured in radians.
#[derive(Debug, Clone)]
pub struct DihedralAngleChain {
    /// Shape: [B, L, 2 (phi, psi)]
    pub angles: Tensor<3>,
    pub goarsity: Tensor<1, Int>,
    pub lengths: Vec<usize>,
}

impl DihedralAngleChain {
    pub fn random_uniform(batch_size: usize, chain_length: usize, device: &Device) -> Self {
        Self {
            angles: Tensor::random(
                [batch_size, chain_length, 2],
                Distribution::Uniform(-PI, PI),
                device,
            ),
            goarsity: Tensor::ones([batch_size], device),
            lengths: vec![chain_length; batch_size],
        }
    }

    pub fn from_dihedrals_vec(dihedrals: Vec<Vec<(f32, f32)>>, chain_length: usize, device: &Device) -> Self {
        let batch_size = dihedrals.len();
        let lengths = dihedrals.iter().map(|chain| chain.len()).collect::<Vec<_>>();
        let data = dihedrals.into_iter().flat_map(|chain| {
            chain.into_iter().chain(std::iter::repeat((0.0, 0.0))).take(chain_length).flat_map(|dihedral| [dihedral.0, dihedral.1])
        }).collect::<Vec<_>>();
            
        let tensor_dihedrals = Tensor::<2>::from_data(data.as_slice(), device).reshape([batch_size, chain_length, 2]);
        Self { angles: tensor_dihedrals, goarsity: Tensor::ones([batch_size], device), lengths }
    }

    pub fn zeroes(batch_size: usize, chain_length: usize, device: &Device) -> Self {
        Self {
            angles: Tensor::zeros([batch_size, chain_length, 2], device),
            goarsity: Tensor::ones([batch_size], device),
            lengths: vec![chain_length; batch_size],
        }
    }

    pub fn sincos(self) -> DihedralSincosChain {
        self.into()
    }

    pub fn downsample(self, goarsity_factors: Tensor<1, Int>) -> Self {
        let goarsity = self.goarsity * goarsity_factors;
        unimplemented!();

        // // 1. Project angles to unit vectors: each has shape [B, L, 2]
        // let sin = self.angles.clone().sin();
        // let cos = self.angles.cos();

        // // 2. Unfold along sequence dim (axis 1) -> shape [B, num_chunks, 2, w]
        // //    Then average across the window axis (-1 / axis 3) -> shape [B, num_chunks, 2, 1]
        // let mean_sin = sin.unfold::<4, _>(1, w, w).mean_dim(3).squeeze_dim::<3>(3);
        // let mean_cos = cos.unfold::<4, _>(1, w, w).mean_dim(3).squeeze_dim::<3>(3);

        // // 3. Convert averaged unit vectors back to radians via atan2(y=sin, x=cos)
        // let angles = mean_sin.atan2(mean_cos);

        // Self { angles, goarsity, lengths: self.lengths }
    }

    pub fn upsample(self, scale: u32) -> Self {
        return unimplemented!();
        // Self {
        //     angles: self.angles.repeat_dim(-2, scale as usize),
        //     scale: self.scale / scale,
        // }
    }

    pub fn to_device(self, device: &Device) -> Self {
        Self {
            angles: self.angles.to_device(device),
            goarsity: self.goarsity.to_device(device),
            lengths: self.lengths.clone(),
        }
    }
}

impl Sub<DihedralAngleChain> for DihedralAngleChain {
    type Output = Tensor<3>;
    fn sub(self, other: DihedralAngleChain) -> Self::Output {
        assert_eq!(self.angles.dims(), other.angles.dims());
        angular_difference(self.angles, other.angles)
    }
}

impl Sub<&DihedralAngleChain> for &DihedralAngleChain {
    type Output = Tensor<3>;
    fn sub(self, other: &DihedralAngleChain) -> Self::Output {
        assert_eq!(self.angles.dims(), other.angles.dims());
        angular_difference(self.angles.clone(), other.angles.clone())
    }
}

/// Torsion vectors for an amino acid chain. Measured as coordinates on the unit circle.
#[derive(Debug, Clone)]
pub struct DihedralSincosChain {
    /// Shape: [B, L, 4 (sin(phi), cos(phi), sin(psi), cos(psi))]
    pub vectors: Tensor<3>,
    pub goarsity: Tensor<1, Int>,
    pub lengths: Tensor<1, Int>,
}

impl From<DihedralAngleChain> for DihedralSincosChain {
    fn from(chain: DihedralAngleChain) -> Self {
        unimplemented!();
        // let angles = chain.angles;
        // let [b, l, _] = angles.dims();
        // let sin = angles.clone().sin(); // [L, 2]
        // let cos = angles.cos(); // [L, 2]

        // // Stack along a new trailing axis -> [B, L, 2, 2], then flatten last two dims -> [B, L, 4]
        // let vectors = Tensor::stack::<4>(vec![sin, cos], 3).reshape([b, l, 4]);

        // Self { vectors, goarsity: chain.goarsity, lengths: chain.lengths }
    }
    
}

impl DihedralSincosChain {
    pub fn to_device(self, device: &Device) -> Self {
        Self {
            vectors: self.vectors.to_device(device),
            goarsity: self.goarsity.to_device(device),
            lengths: self.lengths.to_device(device),
        }
    }
}

/// One-hot encoding of [AminoAcid]. [AminoAcid::Unknown] is represented as all zeroes.
#[derive(Debug, Clone)]
pub struct AminoAcidDistribution {
    /// Shape: [B, L, 19]
    pub probabilities: Tensor<3>,
    pub goarsity: Tensor<1, Int>,
    pub lengths: Tensor<1, Int>,
}

impl AminoAcidDistribution {
    // Requires that all chains have the same length
    pub fn from_vec(amino_acids: Vec<Vec<AminoAcid>>, chain_length: usize, device: &Device) -> Self {
        let batch_size = amino_acids.len();
        let data = amino_acids.into_iter().flat_map(|chain| chain.into_iter().chain(std::iter::repeat(AminoAcid::Unknown)).take(chain_length).map(|acid| acid as u8)).collect::<Vec<_>>();
        let tensor_acids = Tensor::<2>::from_data(data.as_slice(), device).reshape([batch_size, chain_length, 1]);
        let probabilities = Tensor::one_hot(tensor_acids, 20);
        let probabilities = probabilities.slice(s![.., .., ..20]);

        Self {
            probabilities,
            goarsity: Tensor::ones([batch_size], device),
            lengths: Tensor::full([batch_size], chain_length as i64, device),
        }
    }

    pub fn to_device(self, device: &Device) -> Self {
        Self {
            probabilities: self.probabilities.to_device(device),
            goarsity: self.goarsity.to_device(device),
            lengths: self.lengths.to_device(device),
        }
    }

    pub fn batch_size(&self) -> usize {
        self.probabilities.dims()[0]
    }

    pub fn chain_length(&self) -> usize {
        self.probabilities.dims()[1]
    }

    pub fn downsample(self, window: u32) -> Self {
        return unimplemented!();
        // if window <= 1 {
        //     return self;
        // }

        // let goarsity = self.goarsity * window;
        // let probabilities = self
        //     .probabilities
        //     .unfold::<4, _>(-2, window as usize, window as usize) // [B, W = L/k, 19, k]
        //     .mean_dim(-1)
        //     .squeeze(); // [B, W, 19]
        // Self {
        //     probabilities,
        //     goarsity,
        // }
    }
}

pub struct ChainBackboneCoordinates {
    /// Shape: [B, L * 3, 3]
    pub coordinates: Tensor<3>,
}

impl ChainBackboneCoordinates {
    pub fn from_xyz_vec(coordinates: Vec<Vec<(f32, f32, f32)>>, chain_length: usize, device: &Device) -> Self {
        let batch_size = coordinates.len();
        let data = coordinates.into_iter().flat_map(|chain| chain.into_iter().chain(std::iter::repeat((0.0, 0.0, 0.0))).take(chain_length).flat_map(|coord| [coord.0, coord.1, coord.2])).collect::<Vec<_>>();
        let tensor_coordinates = Tensor::<2>::from_data(data.as_slice(), device).reshape([batch_size, chain_length, 3]);
        Self { coordinates: tensor_coordinates }
    }

    pub fn from_torsion_angled_chain(chain: DihedralAngleChain) -> Self {
        let [batch_size, num_res, _] = chain.angles.dims();
        let num_atoms = num_res * 3;
        let device = chain.angles.device();

        // 1. Assemble [Batch, NumResidues, 3] tensors for L, theta, and chi
        // Atom order per residue i: (N_i, CA_i, C_i)
        // - N_i uses (l_c_n, theta_ca_c_n, psi_{i-1})
        // - CA_i uses (l_n_ca, theta_c_n_ca, omega = PI)
        // - C_i uses (l_ca_c, theta_n_ca_c, phi_i)

        let phi = chain.angles.clone().slice(s![.., .., 0..1]); // [B, N, 1]
        let psi = chain.angles.slice(s![.., .., 1..2]); // [B, N, 1]

        // Shift psi right by 1 residue so residue i gets psi_{i-1} (pad residue 0 with 0.0)
        let psi_pad = Tensor::<3>::zeros([batch_size, 1, 1], &device);
        let psi_shifted = if num_res > 1 {
            Tensor::cat(
                vec![psi_pad, psi.slice([0..batch_size, 0..(num_res - 1), 0..1])],
                1,
            )
        } else {
            psi_pad
        };

        let omega = Tensor::<3>::full([batch_size, num_res, 1], PI, &device);

        // Interleave torsions into [B, N, 3] -> flatten to [B, 3N]
        let chi = Tensor::cat(vec![psi_shifted, omega, phi], 2).reshape([batch_size, num_atoms]);

        // Broadcast constant bond lengths and angles across [B, N, 3] -> [B, 3N]
        let l_vec = Tensor::<1>::from_floats([L_C_N, L_N_CA, L_CA_C], &device)
            .reshape([1, 1, 3])
            .repeat_dim(0, batch_size)
            .repeat_dim(1, num_res)
            .reshape([batch_size, num_atoms]);

        let theta_vec =
            Tensor::<1>::from_floats([THETA_CA_C_N, THETA_C_N_CA, THETA_N_CA_C], &device)
                .reshape([1, 1, 3])
                .repeat_dim(0, batch_size)
                .repeat_dim(1, num_res)
                .reshape([batch_size, num_atoms]);

        // 2. Vectorized construction of local 4x4 transformation matrices [B, 3N, 4, 4]
        let sin_t = theta_vec.clone().sin();
        let cos_t = theta_vec.cos();
        let sin_c = chi.clone().sin();
        let cos_c = chi.cos();

        let zeros = Tensor::<2>::zeros([batch_size, num_atoms], &device);
        let ones = Tensor::<2>::ones([batch_size, num_atoms], &device);

        // Row 0: [-cos_t, -sin_t * cos_c, sin_t * sin_c, -L * cos_t]
        let r0c0 = -cos_t.clone();
        let r0c1 = -sin_t.clone() * cos_c.clone();
        let r0c2 = sin_t.clone() * sin_c.clone();
        let r0c3 = -l_vec.clone() * cos_t.clone();

        // Row 1: [sin_t, -cos_t * cos_c, cos_t * sin_c, L * sin_t]
        let r1c0 = sin_t.clone();
        let r1c1 = -cos_t.clone() * cos_c.clone();
        let r1c2 = cos_t * sin_c.clone();
        let r1c3 = l_vec * sin_t;

        // Row 2: [0, sin_c, cos_c, 0]
        let r2c0 = zeros.clone();
        let r2c1 = sin_c;
        let r2c2 = cos_c;
        let r2c3 = zeros.clone();

        // Row 3: [0, 0, 0, 1]
        let r3c0 = zeros.clone();
        let r3c1 = zeros.clone();
        let r3c2 = zeros;
        let r3c3 = ones;

        // Stack into [B, 3N, 16] and reshape to [B, 3N, 4, 4]
        let transforms = Tensor::stack::<4>(
            vec![
                r0c0, r0c1, r0c2, r0c3, r1c0, r1c1, r1c2, r1c3, r2c0, r2c1, r2c2, r2c3, r3c0, r3c1,
                r3c2, r3c3,
            ],
            2,
        )
        .reshape([batch_size, num_atoms, 4, 4]);

        // 3. Parallel Associative Scan (Hillis-Steele) along dim 1 (num_atoms)
        // Computes cumulative product: G_k = T_0 * T_1 * ... * T_k
        let mut cumulative = transforms;
        let mut offset = 1;
        while offset < num_atoms {
            let left =
                cumulative
                    .clone()
                    .slice([0..batch_size, 0..(num_atoms - offset), 0..4, 0..4]);
            let right = cumulative
                .clone()
                .slice([0..batch_size, offset..num_atoms, 0..4, 0..4]);

            // Batched 4x4 matrix multiplication: [B, num_atoms - offset, 4, 4]
            let prod = left.matmul(right);

            let unchanged = cumulative.slice([0..batch_size, 0..offset, 0..4, 0..4]);
            cumulative = Tensor::cat(vec![unchanged, prod], 1);

            offset *= 2;
        }

        // 4. Extract 3D translation vectors from the last column: cumulative[:, :, 0..3, 3]
        let coords = cumulative
            .slice([0..batch_size, 0..num_atoms, 0..3, 3..4])
            .squeeze_dim(3);
        Self {
            coordinates: coords,
        }
    }

    pub fn squared_pairwise_distances(self) -> ChainBackboneDistances {
        self.into()
    }
}

#[derive(Debug, Clone)]
pub struct ChainBackboneDistances {
    /// Shape: [B, L * 3, L * 3]
    pub distances: Tensor<3>,
}

impl From<ChainBackboneCoordinates> for ChainBackboneDistances {
    fn from(coordinates: ChainBackboneCoordinates) -> Self {
        let x = coordinates.coordinates;

        let sq_norm = x.clone().powf_scalar(2.0).sum_dim(2);

        // 2. Dot products via 3D matmul: [B, L, D] @ [B, D, L] -> [B, L, L]
        let x_t = x.clone().transpose(); // swaps last two dims: [B, D, L]
        let dot_product = x.matmul(x_t);

        // 3. Combine: [B, L, 1] + [B, 1, L] - 2 * [B, L, L] -> [B, L, L]
        let sq_dist = sq_norm.clone() + sq_norm.transpose() - dot_product * 2.0;

        // 4. Clamp small negative floating-point errors before sqrt
        //    (use clamp_min(1e-12) instead of 0.0 if differentiating through sqrt)
        let distances = sq_dist.clamp_min(1e-12);
        Self { distances }
    }
}

impl ChainBackboneDistances {
    pub fn to_device(self, device: &Device) -> Self {
        Self {
            distances: self.distances.to_device(device),
        }
    }
}

/// Returns a `[B, max_len]` boolean mask where `true` = valid residue, `false` = padding.
pub fn lengths_to_mask(lengths: &[usize], max_len: usize, device: &Device) -> Tensor<2, Bool> {
    let batch_size = lengths.len();

    // [1, max_len]: [[0, 1, 2, ..., max_len - 1]]
    let positions = Tensor::<1, Int>::arange(0..max_len as i64, device)
        .unsqueeze_dim::<2>(0);

    // [B, 1]: [[len_0], [len_1], ...]
    let lens_i64: Vec<i64> = lengths.iter().map(|&l| l as i64).collect();
    let lens = Tensor::<1, Int>::from_data(TensorData::new(lens_i64, [batch_size]), device)
        .unsqueeze_dim::<2>(1);

    // Broadcast [1, max_len] < [B, 1] -> [B, max_len] Bool
    positions.lower(lens)
}
