use std::{f64::consts::PI, ops::Sub};

use burn::{
    Tensor,
    tensor::{Bool, Device, Distribution, Int, TensorData, s},
};

use crate::domain::{
    AminoAcid, L_C_N, L_CA_C, L_N_CA, NUM_AMINO_ACIDS, THETA_C_N_CA, THETA_CA_C_N, THETA_N_CA_C,
    angular_difference, wrap_torus,
};

/// Backbone torsion angles `(phi, psi)` in radians, shape `[B, L, 2]`.
#[derive(Debug, Clone)]
pub struct DihedralAngleChain {
    pub angles: Tensor<3>,
    pub goarsity: Tensor<1, Int>,
    pub lengths: Tensor<1, Int>,
}

impl DihedralAngleChain {
    /// Creates a chain from raw angles wrapped onto `[-π, π)` using `length_mask` for valid lengths.
    pub fn new(
        angles: Tensor<3>,
        length_mask: &Tensor<2, Bool>,
        goarsity: Tensor<1, Int>,
    ) -> Self {
        let lengths = length_mask.clone().int().sum_dim(1).squeeze_dim::<1>(1);
        Self {
            angles: wrap_torus(angles),
            goarsity,
            lengths,
        }
    }

    pub fn random_uniform(batch_size: usize, chain_length: usize, device: &Device) -> Self {
        Self {
            angles: Tensor::random(
                [batch_size, chain_length, 2],
                Distribution::Uniform(-PI, PI),
                device,
            ),
            goarsity: Tensor::ones([batch_size], device),
            lengths: Tensor::full([batch_size], chain_length as i64, device),
        }
    }

    pub fn from_dihedrals_vec(
        dihedrals: Vec<Vec<(f32, f32)>>,
        chain_length: usize,
        device: &Device,
    ) -> Self {
        let batch_size = dihedrals.len();
        let lengths_vec: Vec<i64> = dihedrals
            .iter()
            .map(|chain| chain.len().min(chain_length) as i64)
            .collect();
        let data: Vec<f32> = dihedrals
            .into_iter()
            .flat_map(|chain| {
                chain
                    .into_iter()
                    .chain(std::iter::repeat((0.0, 0.0)))
                    .take(chain_length)
                    .flat_map(|(phi, psi)| [phi, psi])
            })
            .collect();

        let angles = Tensor::<1>::from_data(data.as_slice(), device)
            .reshape([batch_size, chain_length, 2]);
        let lengths = Tensor::<1, Int>::from_data(TensorData::new(lengths_vec, [batch_size]), device);
        Self {
            angles,
            goarsity: Tensor::ones([batch_size], device),
            lengths,
        }
    }

    pub fn zeroes(batch_size: usize, chain_length: usize, device: &Device) -> Self {
        Self {
            angles: Tensor::zeros([batch_size, chain_length, 2], device),
            goarsity: Tensor::ones([batch_size], device),
            lengths: Tensor::full([batch_size], chain_length as i64, device),
        }
    }

    pub fn sincos(self) -> DihedralSincosChain {
        self.into()
    }

    pub fn downsample(&self, window: usize) -> Self {
        if window <= 1 {
            return self.clone();
        }
        let [b, l, c] = self.angles.dims();
        let device = self.angles.device();
        let chunks = l.div_ceil(window);
        let padded_len = chunks * window;

        let mask = lengths_tensor_to_mask(&self.lengths, l, &device)
            .float()
            .unsqueeze_dim::<3>(2);

        let (angles, mask) = if padded_len > l {
            let angle_pad = Tensor::zeros([b, padded_len - l, c], &device);
            let mask_pad = Tensor::zeros([b, padded_len - l, 1], &device);
            (
                Tensor::cat(vec![self.angles.clone(), angle_pad], 1),
                Tensor::cat(vec![mask, mask_pad], 1),
            )
        } else {
            (self.angles.clone(), mask)
        };

        let angles_chunked = angles.reshape([b, chunks, window, c]);
        let mask_chunked = mask.reshape([b, chunks, window, 1]);
        let valid_counts = mask_chunked.clone().sum_dim(2).clamp_min(1.0);

        let mean_sin = ((angles_chunked.clone().sin() * mask_chunked.clone()).sum_dim(2)
            / valid_counts.clone())
        .squeeze_dim::<3>(2);
        let mean_cos = ((angles_chunked.cos() * mask_chunked).sum_dim(2) / valid_counts)
            .squeeze_dim::<3>(2);

        let down_angles = mean_sin.atan2(mean_cos);
        let goarsity = self.goarsity.clone().mul_scalar(window as i64);
        let lengths = self
            .lengths
            .clone()
            .add_scalar((window - 1) as i64)
            .div_scalar(window as i64);
        Self {
            angles: down_angles,
            goarsity,
            lengths,
        }
    }

    pub fn upsample(&self, scale: usize) -> Self {
        if scale <= 1 {
            return self.clone();
        }
        let [b, l, c] = self.angles.dims();
        let angles = self
            .angles
            .clone()
            .unsqueeze_dim::<4>(2)
            .repeat_dim(2, scale)
            .reshape([b, l * scale, c]);
        let goarsity = self.goarsity.clone().div_scalar(scale as i64);
        let lengths = self.lengths.clone().mul_scalar(scale as i64);
        Self {
            angles,
            goarsity,
            lengths,
        }
    }

    pub fn slice_length(&self, target_len: usize) -> Self {
        let [b, l, _] = self.angles.dims();
        if l == target_len {
            return self.clone();
        }
        let angles = if l > target_len {
            self.angles.clone().slice(s![.., ..target_len, ..])
        } else {
            let pad = Tensor::zeros([b, target_len - l, 2], &self.angles.device());
            Tensor::cat(vec![self.angles.clone(), pad], 1)
        };
        let lengths = self.lengths.clone().clamp_max(target_len as i64);
        Self {
            angles,
            goarsity: self.goarsity.clone(),
            lengths,
        }
    }

    pub fn to_device(self, device: &Device) -> Self {
        Self {
            angles: self.angles.to_device(device),
            goarsity: self.goarsity.to_device(device),
            lengths: self.lengths.to_device(device),
        }
    }

    /// Reconstructs `(N, CA, C)` backbone coordinates and formats each batch item as a PDB string
    /// suitable for visualization in PyMOL. Uses `"ALA"` when `amino_acids` is `None` or masked.
    pub fn to_pdb_strings(
        &self,
        amino_acids: Option<&AminoAcidDistribution>,
        chain_id: char,
    ) -> Vec<String> {
        let [batch_size, seq_len, _] = self.angles.dims();
        let coords: Vec<f32> = ChainBackboneCoordinates::from_torsion_angled_chain(self.clone())
            .coordinates
            .to_data()
            .try_to_vec()
            .unwrap_or_default();
        let lengths: Vec<usize> = self
            .lengths
            .to_data()
            .iter::<i64>()
            .map(|v| v.max(0) as usize)
            .collect();
        let aa_probs: Option<Vec<f32>> = amino_acids.map(|aa| {
            aa.probabilities
                .to_data()
                .try_to_vec()
                .unwrap_or_default()
        });
        let aa_seq_len = amino_acids.map(|aa| aa.chain_length()).unwrap_or(0);

        let atoms = [(" N  ", "N"), (" CA ", "C"), (" C  ", "C")];
        let mut pdbs = Vec::with_capacity(batch_size);

        for b in 0..batch_size {
            let valid_len = lengths.get(b).copied().unwrap_or(seq_len).min(seq_len);
            let mut out = String::with_capacity(valid_len * 3 * 81 + 16);
            let coord_base = b * seq_len * 3 * 3;
            let mut serial = 1usize;
            let mut last_res_name = "ALA";

            for i in 0..valid_len {
                let res_name = aa_probs
                    .as_ref()
                    .and_then(|probs| {
                        if i >= aa_seq_len {
                            return None;
                        }
                        let start = (b * aa_seq_len + i) * NUM_AMINO_ACIDS;
                        let slice = probs.get(start..start + NUM_AMINO_ACIDS)?;
                        let (max_idx, &max_val) = slice
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))?;
                        (max_val > 0.0).then(|| AminoAcid::from_index(max_idx).three_letter())
                    })
                    .unwrap_or("ALA");
                last_res_name = res_name;
                let res_seq = (i + 1) % 10000;

                for (atom_idx, &(atom_name, element)) in atoms.iter().enumerate() {
                    let base = coord_base + (i * 3 + atom_idx) * 3;
                    let (x, y, z) = (coords[base], coords[base + 1], coords[base + 2]);
                    let line = format!(
                        "ATOM  {:>5} {:<4} {:>3} {}{:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00  0.00          {:>2}\n",
                        serial % 100000,
                        atom_name,
                        res_name,
                        chain_id,
                        res_seq,
                        x,
                        y,
                        z,
                        element
                    );
                    out.push_str(&line);
                    serial += 1;
                }
            }

            if valid_len > 0 {
                out.push_str(&format!(
                    "TER   {:>5}      {:>3} {}{:>4}\n",
                    serial % 100000,
                    last_res_name,
                    chain_id,
                    valid_len % 10000
                ));
            }
            out.push_str("END\n");
            pdbs.push(out);
        }

        pdbs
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

/// Unit-circle torsion vectors `[sin(phi), cos(phi), sin(psi), cos(psi)]`, shape `[B, L, 4]`.
#[derive(Debug, Clone)]
pub struct DihedralSincosChain {
    pub vectors: Tensor<3>,
    pub goarsity: Tensor<1, Int>,
    pub lengths: Tensor<1, Int>,
}

impl From<DihedralAngleChain> for DihedralSincosChain {
    fn from(chain: DihedralAngleChain) -> Self {
        let angles = chain.angles;
        let [b, l, _] = angles.dims();
        let sin = angles.clone().sin();
        let cos = angles.cos();
        let vectors = Tensor::stack::<4>(vec![sin, cos], 3).reshape([b, l, 4]);

        Self {
            vectors,
            goarsity: chain.goarsity,
            lengths: chain.lengths,
        }
    }
}

impl DihedralSincosChain {
    pub fn to_angle_chain(&self) -> DihedralAngleChain {
        let [b, l, _] = self.vectors.dims();
        let pairs = self.vectors.clone().reshape([b, l, 2, 2]);
        let sin = pairs.clone().slice(s![.., .., .., 0..1]).squeeze_dim::<3>(3);
        let cos = pairs.slice(s![.., .., .., 1..2]).squeeze_dim::<3>(3);
        let angles = sin.atan2(cos);
        DihedralAngleChain {
            angles,
            goarsity: self.goarsity.clone(),
            lengths: self.lengths.clone(),
        }
    }

    pub fn to_device(self, device: &Device) -> Self {
        Self {
            vectors: self.vectors.to_device(device),
            goarsity: self.goarsity.to_device(device),
            lengths: self.lengths.to_device(device),
        }
    }
}

/// One-hot / soft amino acid distribution, shape `[B, L, 20]`.
/// `AminoAcid::Unknown` is represented as an all-zero vector.
#[derive(Debug, Clone)]
pub struct AminoAcidDistribution {
    pub probabilities: Tensor<3>,
    pub goarsity: Tensor<1, Int>,
    pub lengths: Tensor<1, Int>,
}

impl AminoAcidDistribution {
    pub fn from_vec(amino_acids: Vec<Vec<AminoAcid>>, chain_length: usize, device: &Device) -> Self {
        let batch_size = amino_acids.len();
        let lengths_vec: Vec<i64> = amino_acids
            .iter()
            .map(|chain| chain.len().min(chain_length) as i64)
            .collect();
        let data: Vec<f32> = amino_acids
            .into_iter()
            .flat_map(|chain| {
                chain
                    .into_iter()
                    .chain(std::iter::repeat(AminoAcid::Unknown))
                    .take(chain_length)
                    .flat_map(|acid| {
                        let idx = acid as usize;
                        let mut one_hot = [0.0f32; NUM_AMINO_ACIDS];
                        if idx < NUM_AMINO_ACIDS {
                            one_hot[idx] = 1.0;
                        }
                        one_hot
                    })
            })
            .collect();

        let probabilities = Tensor::<1>::from_data(data.as_slice(), device)
            .reshape([batch_size, chain_length, NUM_AMINO_ACIDS]);
        let lengths = Tensor::<1, Int>::from_data(TensorData::new(lengths_vec, [batch_size]), device);

        Self {
            probabilities,
            goarsity: Tensor::ones([batch_size], device),
            lengths,
        }
    }

    pub fn zeros(batch_size: usize, chain_length: usize, device: &Device) -> Self {
        Self {
            probabilities: Tensor::zeros([batch_size, chain_length, NUM_AMINO_ACIDS], device),
            goarsity: Tensor::ones([batch_size], device),
            lengths: Tensor::full([batch_size], chain_length as i64, device),
        }
    }

    /// Zeros out AA probabilities for samples where `drop_mask` is `true` (for CFG dropout).
    pub fn apply_cfg_dropout(&self, drop_mask: &Tensor<1, Bool>) -> Self {
        let keep = drop_mask
            .clone()
            .bool_not()
            .float()
            .unsqueeze_dim::<2>(1)
            .unsqueeze_dim::<3>(2);
        Self {
            probabilities: self.probabilities.clone() * keep,
            goarsity: self.goarsity.clone(),
            lengths: self.lengths.clone(),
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

    pub fn downsample(&self, window: usize) -> Self {
        if window <= 1 {
            return self.clone();
        }
        let [b, l, c] = self.probabilities.dims();
        let device = self.probabilities.device();
        let chunks = l.div_ceil(window);
        let padded_len = chunks * window;

        let mask = lengths_tensor_to_mask(&self.lengths, l, &device)
            .float()
            .unsqueeze_dim::<3>(2);

        let (probs, mask) = if padded_len > l {
            let prob_pad = Tensor::zeros([b, padded_len - l, c], &device);
            let mask_pad = Tensor::zeros([b, padded_len - l, 1], &device);
            (
                Tensor::cat(vec![self.probabilities.clone(), prob_pad], 1),
                Tensor::cat(vec![mask, mask_pad], 1),
            )
        } else {
            (self.probabilities.clone(), mask)
        };

        let probs_chunked = probs.reshape([b, chunks, window, c]);
        let mask_chunked = mask.reshape([b, chunks, window, 1]);
        let valid_counts = mask_chunked.clone().sum_dim(2).clamp_min(1.0);
        let probabilities = ((probs_chunked * mask_chunked).sum_dim(2) / valid_counts)
            .squeeze_dim::<3>(2);
        let goarsity = self.goarsity.clone().mul_scalar(window as i64);
        let lengths = self
            .lengths
            .clone()
            .add_scalar((window - 1) as i64)
            .div_scalar(window as i64);
        Self {
            probabilities,
            goarsity,
            lengths,
        }
    }
}

/// Backbone atom coordinates `(N, CA, C)` per residue, shape `[B, L * 3, 3]`.
#[derive(Debug, Clone)]
pub struct ChainBackboneCoordinates {
    pub coordinates: Tensor<3>,
}

impl ChainBackboneCoordinates {
    /// Builds `[B, num_residues * 3, 3]` from per-chain flattened `(N, CA, C)` coordinates.
    pub fn from_xyz_vec(
        coordinates: Vec<Vec<(f32, f32, f32)>>,
        num_residues: usize,
        device: &Device,
    ) -> Self {
        let batch_size = coordinates.len();
        let num_atoms = num_residues * 3;
        let data: Vec<f32> = coordinates
            .into_iter()
            .flat_map(|chain| {
                chain
                    .into_iter()
                    .chain(std::iter::repeat((0.0, 0.0, 0.0)))
                    .take(num_atoms)
                    .flat_map(|(x, y, z)| [x, y, z])
            })
            .collect();
        let tensor_coordinates =
            Tensor::<1>::from_data(data.as_slice(), device).reshape([batch_size, num_atoms, 3]);
        Self {
            coordinates: tensor_coordinates,
        }
    }

    pub fn from_torsion_angled_chain(chain: DihedralAngleChain) -> Self {
        let [batch_size, num_res, _] = chain.angles.dims();
        let num_atoms = num_res * 3;
        let device = chain.angles.device();

        let phi = chain.angles.clone().slice(s![.., .., 0..1]);
        let psi = chain.angles.slice(s![.., .., 1..2]);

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
        let chi = Tensor::cat(vec![psi_shifted, omega, phi], 2).reshape([batch_size, num_atoms]);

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

        let sin_t = theta_vec.clone().sin();
        let cos_t = theta_vec.cos();
        let sin_c = chi.clone().sin();
        let cos_c = chi.cos();

        let zeros = Tensor::<2>::zeros([batch_size, num_atoms], &device);
        let ones = Tensor::<2>::ones([batch_size, num_atoms], &device);

        // Local frame transform: R_x(chi) * R_z(pi - theta) * Trans(l, 0, 0)
        let r0c0 = -cos_t.clone();
        let r0c1 = -sin_t.clone();
        let r0c2 = zeros.clone();
        let r0c3 = -l_vec.clone() * cos_t.clone();

        let r1c0 = sin_t.clone() * cos_c.clone();
        let r1c1 = -cos_t.clone() * cos_c.clone();
        let r1c2 = -sin_c.clone();
        let r1c3 = l_vec.clone() * sin_t.clone() * cos_c.clone();

        let r2c0 = sin_t.clone() * sin_c.clone();
        let r2c1 = -cos_t * sin_c.clone();
        let r2c2 = cos_c;
        let r2c3 = l_vec * sin_t * sin_c;

        let r3c0 = zeros.clone();
        let r3c1 = zeros.clone();
        let r3c2 = zeros;
        let r3c3 = ones;

        let transforms = Tensor::stack::<4>(
            vec![
                r0c0, r0c1, r0c2, r0c3, r1c0, r1c1, r1c2, r1c3, r2c0, r2c1, r2c2, r2c3, r3c0, r3c1,
                r3c2, r3c3,
            ],
            2,
        )
        .reshape([batch_size, num_atoms, 4, 4]);

        // Hillis-Steele associative scan for cumulative rigid transforms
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
            let prod = left.matmul(right);
            let unchanged = cumulative.slice([0..batch_size, 0..offset, 0..4, 0..4]);
            cumulative = Tensor::cat(vec![unchanged, prod], 1);
            offset *= 2;
        }

        let coords = cumulative
            .slice([0..batch_size, 0..num_atoms, 0..3, 3..4])
            .squeeze_dim(3);
        Self {
            coordinates: coords,
        }
    }

    pub fn squared_pairwise_distances(self) -> ChainBackboneDistances {
        let x = self.coordinates;
        let sq_norm = x.clone().powf_scalar(2.0).sum_dim(2);
        let dot_product = x.clone().matmul(x.transpose());
        let sq_dist = (sq_norm.clone() + sq_norm.transpose() - dot_product * 2.0).clamp_min(1e-12);
        ChainBackboneDistances { distances: sq_dist }
    }

    pub fn pairwise_distances(self) -> ChainBackboneDistances {
        let sq = self.squared_pairwise_distances();
        ChainBackboneDistances {
            distances: sq.distances.sqrt(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChainBackboneDistances {
    /// Shape: `[B, L * 3, L * 3]`
    pub distances: Tensor<3>,
}

impl From<ChainBackboneCoordinates> for ChainBackboneDistances {
    fn from(coordinates: ChainBackboneCoordinates) -> Self {
        coordinates.pairwise_distances()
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
pub fn lengths_tensor_to_mask(
    lengths: &Tensor<1, Int>,
    max_len: usize,
    device: &Device,
) -> Tensor<2, Bool> {
    let positions = Tensor::<1, Int>::arange(0..max_len as i64, device).unsqueeze_dim::<2>(0);
    positions.lower(lengths.clone().unsqueeze_dim::<2>(1))
}

/// Returns a `[B, max_len]` boolean mask where `true` = valid residue, `false` = padding.
pub fn lengths_to_mask(lengths: &[usize], max_len: usize, device: &Device) -> Tensor<2, Bool> {
    let batch_size = lengths.len();
    let lens_i64: Vec<i64> = lengths.iter().map(|&l| l as i64).collect();
    let lens = Tensor::<1, Int>::from_data(TensorData::new(lens_i64, [batch_size]), device);
    lengths_tensor_to_mask(&lens, max_len, device)
}

/// Expands a `[B, L]` residue mask into a `[B, 3*L, 3*L]` atom pair validity float mask.
pub fn atom_pair_mask_from_residue_mask(residue_mask: &Tensor<2, Bool>) -> Tensor<3> {
    let [b, l] = residue_mask.dims();
    let atom_mask = residue_mask
        .clone()
        .float()
        .unsqueeze_dim::<3>(2)
        .repeat_dim(2, 3)
        .reshape([b, l * 3]);
    let row = atom_mask.clone().unsqueeze_dim::<3>(2);
    let col = atom_mask.unsqueeze_dim::<3>(1);
    row * col
}
