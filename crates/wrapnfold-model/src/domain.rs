use std::f64::consts::PI;

use burn::Tensor;

pub const NUM_AMINO_ACIDS: usize = 20;

/// Wraps angles onto the principal torus interval `[-π, π)`.
pub fn wrap_torus<const D: usize>(angles: Tensor<D>) -> Tensor<D> {
    let two_pi = 2.0 * PI;
    let shifted = angles + PI;
    shifted.clone() - (shifted / two_pi).floor() * two_pi - PI
}

/// Signed shortest angular difference `left - right` wrapped to `[-π, π)`.
pub fn angular_difference<const D: usize>(left: Tensor<D>, right: Tensor<D>) -> Tensor<D> {
    wrap_torus(left - right)
}

/// Geodesic linear interpolation on the torus from `x0` (t=0) to `x1` (t=1).
pub fn interpolate_torus<const D: usize>(x0: Tensor<D>, x1: Tensor<D>, t: f64) -> Tensor<D> {
    wrap_torus(x0.clone() + t * angular_difference(x1, x0))
}

/// Per-sample geodesic interpolation from `x0` to `x1` with broadcastable `t`.
pub fn interpolate_torus_tensor<const D: usize>(
    x0: Tensor<D>,
    x1: Tensor<D>,
    t: Tensor<D>,
) -> Tensor<D> {
    wrap_torus(x0.clone() + t * angular_difference(x1, x0))
}

/// Target tangent velocity from `x0` toward `x1` along the shortest torus geodesic.
#[inline(always)]
pub fn target_velocity<const D: usize>(x0: Tensor<D>, x1: Tensor<D>) -> Tensor<D> {
    angular_difference(x1, x0)
}

/// Computes implied clean torsion angles `wrap(x_t + (1 - t) * v_pred)` from predicted velocity.
#[inline(always)]
pub fn implied_clean_angles(x_t: Tensor<3>, v_pred: Tensor<3>, t: Tensor<1>) -> Tensor<3> {
    let one_minus_t = t
        .neg()
        .add_scalar(1.0)
        .unsqueeze_dim::<2>(1)
        .unsqueeze_dim::<3>(2);
    wrap_torus(x_t + one_minus_t * v_pred)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AminoAcid {
    Ala = 0,
    Arg = 1,
    Asn = 2,
    Asp = 3,
    Cys = 4,
    Gln = 5,
    Glu = 6,
    Gly = 7,
    His = 8,
    Ile = 9,
    Leu = 10,
    Lys = 11,
    Met = 12,
    Phe = 13,
    Pro = 14,
    Ser = 15,
    Thr = 16,
    Trp = 17,
    Tyr = 18,
    Val = 19,
    Unknown = 20,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RamaClass {
    General,
    Glycine,
    Proline,
    PreProline,
}

impl AminoAcid {
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Ala,
            1 => Self::Arg,
            2 => Self::Asn,
            3 => Self::Asp,
            4 => Self::Cys,
            5 => Self::Gln,
            6 => Self::Glu,
            7 => Self::Gly,
            8 => Self::His,
            9 => Self::Ile,
            10 => Self::Leu,
            11 => Self::Lys,
            12 => Self::Met,
            13 => Self::Phe,
            14 => Self::Pro,
            15 => Self::Ser,
            16 => Self::Thr,
            17 => Self::Trp,
            18 => Self::Tyr,
            19 => Self::Val,
            _ => Self::Unknown,
        }
    }

    /// Parses a 3-letter amino acid code case-insensitively.
    pub fn from_three_letter(code: &str) -> Self {
        let bytes = code.as_bytes();
        if bytes.len() != 3 {
            return Self::Unknown;
        }
        let upper = [
            bytes[0].to_ascii_uppercase(),
            bytes[1].to_ascii_uppercase(),
            bytes[2].to_ascii_uppercase(),
        ];
        match &upper {
            b"ALA" => Self::Ala,
            b"ARG" => Self::Arg,
            b"ASN" => Self::Asn,
            b"ASP" => Self::Asp,
            b"CYS" => Self::Cys,
            b"GLN" => Self::Gln,
            b"GLU" => Self::Glu,
            b"GLY" => Self::Gly,
            b"HIS" => Self::His,
            b"ILE" => Self::Ile,
            b"LEU" => Self::Leu,
            b"LYS" => Self::Lys,
            b"MET" => Self::Met,
            b"PHE" => Self::Phe,
            b"PRO" => Self::Pro,
            b"SER" => Self::Ser,
            b"THR" => Self::Thr,
            b"TRP" => Self::Trp,
            b"TYR" => Self::Tyr,
            b"VAL" => Self::Val,
            _ => Self::Unknown,
        }
    }

    pub fn three_letter(self) -> &'static str {
        match self {
            Self::Ala => "ALA",
            Self::Arg => "ARG",
            Self::Asn => "ASN",
            Self::Asp => "ASP",
            Self::Cys => "CYS",
            Self::Gln => "GLN",
            Self::Glu => "GLU",
            Self::Gly => "GLY",
            Self::His => "HIS",
            Self::Ile => "ILE",
            Self::Leu => "LEU",
            Self::Lys => "LYS",
            Self::Met => "MET",
            Self::Phe => "PHE",
            Self::Pro => "PRO",
            Self::Ser => "SER",
            Self::Thr => "THR",
            Self::Trp => "TRP",
            Self::Tyr => "TYR",
            Self::Val => "VAL",
            Self::Unknown => "UNK",
        }
    }

    pub fn rama_class(self, next: Option<AminoAcid>) -> RamaClass {
        match self {
            Self::Gly => RamaClass::Glycine,
            Self::Pro => RamaClass::Proline,
            _ if next == Some(Self::Pro) => RamaClass::PreProline,
            _ => RamaClass::General,
        }
    }
}

pub const L_N_CA: f32 = 1.458_f32;
pub const L_CA_C: f32 = 1.525_f32;
pub const L_C_N: f32 = 1.329_f32;

pub const THETA_N_CA_C: f32 = 111.2_f32.to_radians();
pub const THETA_CA_C_N: f32 = 116.2_f32.to_radians();
pub const THETA_C_N_CA: f32 = 121.7_f32.to_radians();
