use std::f32::consts::PI;

use serde::{Deserialize, Serialize};
pub use structscope_features::ramachandran::RamachandranClass;
use structscope_features::ramachandran::classify as structscope_rama_classify;

use crate::domain::{AminoAcid, RamaClass};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RamaStats {
    pub favored_pct: f32,
    pub allowed_pct: f32,
    pub outlier_pct: f32,
    pub total: usize,
    pub rama_z: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructureMetrics {
    pub ca_rmsd: f32,
    pub backbone_rmsd: f32,
    pub tm_score: f32,
    pub lddt: f32,
    pub angular_mae_deg: f32,
    pub angular_rmse_deg: f32,
    pub clash_rate: f32,
    pub ramachandran: RamaStats,
}

fn wrap_rad(angle: f32) -> f32 {
    let two_pi = 2.0 * PI;
    let shifted = angle + PI;
    shifted - (shifted / two_pi).floor() * two_pi - PI
}

fn wrap_deg(angle: f32) -> f32 {
    let shifted = angle + 180.0;
    shifted - (shifted / 360.0).floor() * 360.0 - 180.0
}

/// Evaluates a 2D periodic Gaussian log-density score for `(phi_deg, psi_deg)`.
fn gaussian_score(phi: f32, psi: f32, mu_phi: f32, mu_psi: f32, s_phi: f32, s_psi: f32) -> f32 {
    let dp = wrap_deg(phi - mu_phi) / s_phi;
    let ds = wrap_deg(psi - mu_psi) / s_psi;
    (-0.5 * (dp * dp + ds * ds)).exp()
}

/// Simplified class-aware Ramachandran basin density in `[0, 1]` covering canonical
/// alpha-helix, beta-sheet, PPII, and left-handed helix regions.
fn rama_density(phi_deg: f32, psi_deg: f32, class: RamaClass) -> f32 {
    match class {
        RamaClass::General => {
            let alpha = gaussian_score(phi_deg, psi_deg, -63.0, -43.0, 18.0, 18.0);
            let beta = gaussian_score(phi_deg, psi_deg, -120.0, 130.0, 30.0, 30.0);
            let ppii = gaussian_score(phi_deg, psi_deg, -70.0, 145.0, 22.0, 22.0);
            let l_alpha = 0.25 * gaussian_score(phi_deg, psi_deg, 57.0, 47.0, 20.0, 20.0);
            alpha.max(beta).max(ppii).max(l_alpha)
        }
        RamaClass::Glycine => {
            let alpha = gaussian_score(phi_deg, psi_deg, -65.0, -40.0, 28.0, 28.0);
            let beta = gaussian_score(phi_deg, psi_deg, -115.0, 135.0, 40.0, 40.0);
            let l_alpha = gaussian_score(phi_deg, psi_deg, 75.0, 25.0, 32.0, 32.0);
            let l_beta = gaussian_score(phi_deg, psi_deg, 115.0, -140.0, 40.0, 40.0);
            alpha.max(beta).max(l_alpha).max(l_beta)
        }
        RamaClass::Proline => {
            let ppii = gaussian_score(phi_deg, psi_deg, -65.0, 145.0, 15.0, 22.0);
            let alpha = gaussian_score(phi_deg, psi_deg, -65.0, -35.0, 15.0, 20.0);
            ppii.max(alpha)
        }
        RamaClass::PreProline => {
            let beta = gaussian_score(phi_deg, psi_deg, -115.0, 135.0, 28.0, 28.0);
            let ppii = gaussian_score(phi_deg, psi_deg, -65.0, 145.0, 20.0, 20.0);
            let alpha = 0.6 * gaussian_score(phi_deg, psi_deg, -63.0, -40.0, 18.0, 18.0);
            beta.max(ppii).max(alpha)
        }
    }
}

pub fn classify_ramachandran(phi_rad: f32, psi_rad: f32, aa: AminoAcid) -> RamachandranClass {
    structscope_rama_classify(
        (phi_rad.to_degrees()) as f64,
        (psi_rad.to_degrees()) as f64,
        aa.three_letter(),
    )
}

/// Computes Ramachandran favored/allowed/outlier percentages via `structscope-features`
/// and an empirical class-aware Rama-Z score.
pub fn ramachandran_stats(angles: &[(f32, f32)], aa: &[AminoAcid]) -> RamaStats {
    let n = angles.len().min(aa.len());
    if n == 0 {
        return RamaStats {
            favored_pct: 0.0,
            allowed_pct: 0.0,
            outlier_pct: 0.0,
            total: 0,
            rama_z: 0.0,
        };
    }

    let mut favored = 0usize;
    let mut allowed = 0usize;
    let mut outlier = 0usize;
    let mut z_sum = 0.0f32;

    for i in 0..n {
        let next = if i + 1 < n { Some(aa[i + 1]) } else { None };
        let class = aa[i].rama_class(next);
        let (phi, psi) = angles[i];
        match classify_ramachandran(phi, psi, aa[i]) {
            RamachandranClass::Favored => favored += 1,
            RamachandranClass::Allowed => allowed += 1,
            RamachandranClass::Outlier => outlier += 1,
        }
        let d = rama_density(phi.to_degrees(), psi.to_degrees(), class);
        let ll = (d.max(1e-6)).ln();
        let (mu, sigma) = match class {
            RamaClass::General => (-0.85, 1.15),
            RamaClass::Glycine => (-1.05, 1.25),
            RamaClass::Proline => (-0.70, 1.05),
            RamaClass::PreProline => (-0.95, 1.20),
        };
        z_sum += (ll - mu) / sigma;
    }

    let denom = n as f32;
    RamaStats {
        favored_pct: 100.0 * favored as f32 / denom,
        allowed_pct: 100.0 * allowed as f32 / denom,
        outlier_pct: 100.0 * outlier as f32 / denom,
        total: n,
        rama_z: z_sum / denom,
    }
}

pub fn angular_mae_rmse_deg(pred: &[(f32, f32)], target: &[(f32, f32)]) -> (f32, f32) {
    let n = pred.len().min(target.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut abs_sum = 0.0f32;
    let mut sq_sum = 0.0f32;
    for i in 0..n {
        let d_phi = wrap_rad(pred[i].0 - target[i].0).abs();
        let d_psi = wrap_rad(pred[i].1 - target[i].1).abs();
        abs_sum += d_phi + d_psi;
        sq_sum += d_phi * d_phi + d_psi * d_psi;
    }
    let count = (2 * n) as f32;
    ((abs_sum / count).to_degrees(), (sq_sum / count).sqrt().to_degrees())
}

fn centroid(pts: &[[f32; 3]]) -> [f32; 3] {
    let n = pts.len().max(1) as f32;
    let mut c = [0.0f32; 3];
    for p in pts {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    [c[0] / n, c[1] / n, c[2] / n]
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn mat3_transpose(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

fn mat3_det(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Jacobi eigendecomposition for a symmetric 3x3 matrix. Returns `(eigenvalues, eigenvectors_as_columns)`.
fn jacobi_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let mut p = 0;
        let mut q = 1;
        let mut max_val = a[0][1].abs();
        if a[0][2].abs() > max_val {
            p = 0;
            q = 2;
            max_val = a[0][2].abs();
        }
        if a[1][2].abs() > max_val {
            p = 1;
            q = 2;
            max_val = a[1][2].abs();
        }
        if max_val < 1e-12 {
            break;
        }
        let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let c = theta.cos();
        let s = theta.sin();

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// Computes optimal proper rotation `R` aligning centered `pred` onto centered `target`.
fn kabsch_rotation(pred_c: &[[f64; 3]], target_c: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let mut h = [[0.0f64; 3]; 3];
    for (p, t) in pred_c.iter().zip(target_c.iter()) {
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += p[i] * t[j];
            }
        }
    }

    let hth = mat3_mul(mat3_transpose(h), h);
    let (eigvals, v) = jacobi_eigen_3x3(hth);

    // Sort indices by descending eigenvalue
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eigvals[b].partial_cmp(&eigvals[a]).unwrap_or(std::cmp::Ordering::Equal));

    let mut v_sorted = [[0.0f64; 3]; 3];
    let mut u_sorted = [[0.0f64; 3]; 3];
    for (col_idx, &orig) in order.iter().enumerate() {
        let sigma = eigvals[orig].max(0.0).sqrt();
        for r in 0..3 {
            v_sorted[r][col_idx] = v[r][orig];
        }
        if sigma > 1e-12 {
            for r in 0..3 {
                u_sorted[r][col_idx] =
                    (h[r][0] * v[0][orig] + h[r][1] * v[1][orig] + h[r][2] * v[2][orig]) / sigma;
            }
        }
    }

    // Complete orthonormal basis if rank < 3
    if eigvals[order[1]] <= 1e-12 {
        let u0 = [u_sorted[0][0], u_sorted[1][0], u_sorted[2][0]];
        let ref_v = if u0[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let c = [
            u0[1] * ref_v[2] - u0[2] * ref_v[1],
            u0[2] * ref_v[0] - u0[0] * ref_v[2],
            u0[0] * ref_v[1] - u0[1] * ref_v[0],
        ];
        let norm = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-12);
        for r in 0..3 {
            u_sorted[r][1] = c[r] / norm;
        }
    }
    if eigvals[order[2]] <= 1e-12 {
        let u0 = [u_sorted[0][0], u_sorted[1][0], u_sorted[2][0]];
        let u1 = [u_sorted[0][1], u_sorted[1][1], u_sorted[2][1]];
        let u2 = [
            u0[1] * u1[2] - u0[2] * u1[1],
            u0[2] * u1[0] - u0[0] * u1[2],
            u0[0] * u1[1] - u0[1] * u1[0],
        ];
        for r in 0..3 {
            u_sorted[r][2] = u2[r];
        }
    }

    let mut r = mat3_mul(v_sorted, mat3_transpose(u_sorted));
    if mat3_det(r) < 0.0 {
        for row in &mut u_sorted {
            row[2] = -row[2];
        }
        r = mat3_mul(v_sorted, mat3_transpose(u_sorted));
    }
    r
}

fn aligned_pairs(pred: &[[f32; 3]], target: &[[f32; 3]]) -> Vec<([f64; 3], [f64; 3])> {
    let n = pred.len().min(target.len());
    if n == 0 {
        return Vec::new();
    }
    let cp = centroid(&pred[..n]);
    let ct = centroid(&target[..n]);
    let pred_c: Vec<[f64; 3]> = pred[..n]
        .iter()
        .map(|p| [(p[0] - cp[0]) as f64, (p[1] - cp[1]) as f64, (p[2] - cp[2]) as f64])
        .collect();
    let target_c: Vec<[f64; 3]> = target[..n]
        .iter()
        .map(|t| [(t[0] - ct[0]) as f64, (t[1] - ct[1]) as f64, (t[2] - ct[2]) as f64])
        .collect();
    let rot = kabsch_rotation(&pred_c, &target_c);

    pred_c
        .into_iter()
        .zip(target_c)
        .map(|(p, t)| {
            let rp = [
                rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2],
                rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2],
                rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2],
            ];
            (rp, t)
        })
        .collect()
}

/// Kabsch-aligns `pred` onto centered `target`, returning `(aligned_pred, centered_target)`.
pub fn align_coords(pred: &[[f32; 3]], target: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let pairs = aligned_pairs(pred, target);
    let mut aligned_pred = Vec::with_capacity(pairs.len());
    let mut centered_target = Vec::with_capacity(pairs.len());
    for (p, t) in pairs {
        aligned_pred.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        centered_target.push([t[0] as f32, t[1] as f32, t[2] as f32]);
    }
    (aligned_pred, centered_target)
}

/// Returns orthonormal principal axes `[pc1, pc2, pc3]` ordered by descending variance.
pub fn principal_axes(pts: &[[f32; 3]]) -> [[f32; 3]; 3] {
    if pts.len() < 3 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let c = centroid(pts);
    let mut cov = [[0.0f64; 3]; 3];
    for p in pts {
        let d = [
            (p[0] - c[0]) as f64,
            (p[1] - c[1]) as f64,
            (p[2] - c[2]) as f64,
        ];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }
    let (eigvals, v) = jacobi_eigen_3x3(cov);
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eigvals[b].partial_cmp(&eigvals[a]).unwrap_or(std::cmp::Ordering::Equal));
    [
        [
            v[0][order[0]] as f32,
            v[1][order[0]] as f32,
            v[2][order[0]] as f32,
        ],
        [
            v[0][order[1]] as f32,
            v[1][order[1]] as f32,
            v[2][order[1]] as f32,
        ],
        [
            v[0][order[2]] as f32,
            v[1][order[2]] as f32,
            v[2][order[2]] as f32,
        ],
    ]
}

pub fn kabsch_rmsd(pred: &[[f32; 3]], target: &[[f32; 3]]) -> f32 {
    let pairs = aligned_pairs(pred, target);
    if pairs.is_empty() {
        return 0.0;
    }
    let sq_sum: f64 = pairs
        .iter()
        .map(|(p, t)| {
            let dx = p[0] - t[0];
            let dy = p[1] - t[1];
            let dz = p[2] - t[2];
            dx * dx + dy * dy + dz * dz
        })
        .sum();
    (sq_sum / pairs.len() as f64).sqrt() as f32
}

/// Computes TM-score after Kabsch superposition (0 = unrelated, 1 = identical).
pub fn tm_score(pred: &[[f32; 3]], target: &[[f32; 3]]) -> f32 {
    let pairs = aligned_pairs(pred, target);
    let n = pairs.len();
    if n == 0 {
        return 0.0;
    }
    let d0 = if n > 15 {
        (1.24 * ((n - 15) as f64).cbrt() - 1.8).max(0.5)
    } else {
        0.5
    };
    let d0_sq = d0 * d0;
    let sum: f64 = pairs
        .iter()
        .map(|(p, t)| {
            let dx = p[0] - t[0];
            let dy = p[1] - t[1];
            let dz = p[2] - t[2];
            1.0 / (1.0 + (dx * dx + dy * dy + dz * dz) / d0_sq)
        })
        .sum();
    (sum / n as f64) as f32
}

/// Alignment-free local Distance Difference Test (lDDT) over `[0.5, 1.0, 2.0, 4.0] Å` thresholds.
pub fn lddt_score(pred: &[[f32; 3]], target: &[[f32; 3]], inclusion_radius: f32) -> f32 {
    let n = pred.len().min(target.len());
    if n < 2 {
        return 1.0;
    }
    let thresholds = [0.5f32, 1.0, 2.0, 4.0];
    let mut preserved = 0usize;
    let mut total = 0usize;

    for i in 0..n {
        for j in (i + 1)..n {
            let dt = dist3(target[i], target[j]);
            if dt > inclusion_radius {
                continue;
            }
            let dp = dist3(pred[i], pred[j]);
            let diff = (dp - dt).abs();
            for &thr in &thresholds {
                if diff < thr {
                    preserved += 1;
                }
                total += 1;
            }
        }
    }

    if total == 0 {
        1.0
    } else {
        preserved as f32 / total as f32
    }
}

/// Fraction of non-bonded atom pairs (`|i - j| > 3`) closer than `threshold` Å.
pub fn clash_rate(coords: &[[f32; 3]], threshold: f32) -> f32 {
    let n = coords.len();
    if n < 5 {
        return 0.0;
    }
    let mut clashes = 0usize;
    let mut total = 0usize;
    for i in 0..n {
        for j in (i + 4)..n {
            if dist3(coords[i], coords[j]) < threshold {
                clashes += 1;
            }
            total += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        clashes as f32 / total as f32
    }
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

pub fn evaluate_structure(
    pred_angles: &[(f32, f32)],
    target_angles: &[(f32, f32)],
    pred_backbone: &[[f32; 3]],
    target_backbone: &[[f32; 3]],
    amino_acids: &[AminoAcid],
    clash_threshold: f32,
) -> StructureMetrics {
    let pred_ca: Vec<[f32; 3]> = pred_backbone.iter().skip(1).step_by(3).copied().collect();
    let target_ca: Vec<[f32; 3]> = target_backbone.iter().skip(1).step_by(3).copied().collect();
    let (angular_mae_deg, angular_rmse_deg) = angular_mae_rmse_deg(pred_angles, target_angles);

    StructureMetrics {
        ca_rmsd: kabsch_rmsd(&pred_ca, &target_ca),
        backbone_rmsd: kabsch_rmsd(pred_backbone, target_backbone),
        tm_score: tm_score(&pred_ca, &target_ca),
        lddt: lddt_score(&pred_ca, &target_ca, 15.0),
        angular_mae_deg,
        angular_rmse_deg,
        clash_rate: clash_rate(pred_backbone, clash_threshold),
        ramachandran: ramachandran_stats(pred_angles, amino_acids),
    }
}
