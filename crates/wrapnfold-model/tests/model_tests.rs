use std::f32::consts::PI;

use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use wrapnfold_model::{
    config::{LossConfig, WrapnfoldModelConfig},
    domain::{
        AminoAcid, L_C_N, L_CA_C, L_N_CA, NUM_AMINO_ACIDS, angular_difference,
        implied_clean_angles, interpolate_torus, target_velocity, wrap_torus,
    },
    loss::{compute_basic_loss, compute_step_loss, compute_velocity_mse_loss},
    metrics::{
        RamachandranClass, angular_mae_rmse_deg, clash_rate, classify_ramachandran,
        evaluate_structure, kabsch_rmsd, lddt_score, ramachandran_stats, tm_score,
    },
    model::WrapnfoldModel,
    proteinchains::{
        AminoAcidDistribution, ChainBackboneCoordinates, DihedralAngleChain, lengths_to_mask,
    },
};

fn cpu() -> Device {
    Device::flex()
}

fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn torus_wrap_handles_negative_and_positive_overflow() {
    let dev = cpu();
    let input = Tensor::<1>::from_floats([-4.0, -PI, 0.0, PI, 4.0], &dev);
    let wrapped: Vec<f32> = wrap_torus(input).to_data().try_to_vec().unwrap();

    for &val in &wrapped {
        assert!((-PI..PI).contains(&val), "expected value in [-pi, pi), got {val}");
    }
    assert!(approx_eq(wrapped[0], -4.0 + 2.0 * PI, 1e-4));
    assert!(approx_eq(wrapped[4], 4.0 - 2.0 * PI, 1e-4));
}

#[test]
fn interpolate_torus_and_velocity_take_shortest_path() {
    let dev = cpu();
    let x0 = Tensor::<1>::from_floats([3.0], &dev);
    let x1 = Tensor::<1>::from_floats([-3.0], &dev);

    let at_0: Vec<f32> = interpolate_torus(x0.clone(), x1.clone(), 0.0)
        .to_data()
        .try_to_vec()
        .unwrap();
    let at_1: Vec<f32> = interpolate_torus(x0.clone(), x1.clone(), 1.0)
        .to_data()
        .try_to_vec()
        .unwrap();
    let at_mid: Vec<f32> = interpolate_torus(x0.clone(), x1.clone(), 0.5)
        .to_data()
        .try_to_vec()
        .unwrap();
    let vel: Vec<f32> = target_velocity(x0, x1).to_data().try_to_vec().unwrap();

    assert!(approx_eq(at_0[0], 3.0, 1e-4));
    assert!(approx_eq(at_1[0], -3.0, 1e-4));
    assert!(approx_eq(at_mid[0].abs(), PI, 1e-4));
    let expected_vel = 2.0 * PI - 6.0;
    assert!(approx_eq(vel[0], expected_vel, 1e-4));

    let diff: Vec<f32> = angular_difference(
        Tensor::<1>::from_floats([1.0], &dev),
        Tensor::<1>::from_floats([0.2], &dev),
    )
    .to_data()
    .try_to_vec()
    .unwrap();
    assert!(approx_eq(diff[0], 0.8, 1e-5));
}

#[test]
fn amino_acid_distribution_handles_unknown_and_cfg_dropout() {
    let dev = cpu();
    let dist = AminoAcidDistribution::from_vec(
        vec![
            vec![AminoAcid::Ala, AminoAcid::Unknown, AminoAcid::Val],
            vec![AminoAcid::Gly, AminoAcid::Pro],
        ],
        4,
        &dev,
    );
    assert_eq!(dist.probabilities.dims(), [2, 4, NUM_AMINO_ACIDS]);

    let vals: Vec<f32> = dist.probabilities.to_data().try_to_vec().unwrap();
    assert_eq!(vals[0], 1.0); // batch 0, pos 0 = Ala
    let unknown_slice = &vals[NUM_AMINO_ACIDS..2 * NUM_AMINO_ACIDS];
    assert!(unknown_slice.iter().all(|&v| v == 0.0));

    let drop_mask = Tensor::<1, Bool>::from_data(TensorData::new(vec![true, false], [2]), &dev);
    let dropped = dist.apply_cfg_dropout(&drop_mask);
    let dvals: Vec<f32> = dropped.probabilities.to_data().try_to_vec().unwrap();
    let b0_len = 4 * NUM_AMINO_ACIDS;
    assert!(dvals[..b0_len].iter().all(|&v| v == 0.0));
    assert!(dvals[b0_len..].contains(&1.0));

    let down = dist.downsample(2);
    assert_eq!(down.probabilities.dims(), [2, 2, NUM_AMINO_ACIDS]);

    // [Ala, Val, 0, 0] with length=2 downsampled by 4 must yield [Ala: 0.5, Val: 0.5], not 0.25.
    let short_aa = AminoAcidDistribution::from_vec(
        vec![vec![AminoAcid::Ala, AminoAcid::Val]],
        4,
        &dev,
    );
    let short_down = short_aa.downsample(4);
    assert_eq!(short_down.probabilities.dims(), [1, 1, NUM_AMINO_ACIDS]);
    let sv: Vec<f32> = short_down.probabilities.to_data().try_to_vec().unwrap();
    assert!(approx_eq(sv[AminoAcid::Ala as usize], 0.5, 1e-5));
    assert!(approx_eq(sv[AminoAcid::Val as usize], 0.5, 1e-5));
}

#[test]
fn dihedral_sincos_roundtrip_and_scaling() {
    let dev = cpu();
    let orig = vec![vec![(-1.1f32, -0.7), (2.0, -2.5), (0.3, 1.2), (-2.9, 2.8)]];
    let chain = DihedralAngleChain::from_dihedrals_vec(orig.clone(), 4, &dev);
    let restored = chain.clone().sincos().to_angle_chain();

    let a: Vec<f32> = chain.angles.to_data().try_to_vec().unwrap();
    let b: Vec<f32> = restored.angles.to_data().try_to_vec().unwrap();
    for (x, y) in a.iter().zip(b.iter()) {
        assert!(approx_eq(*x, *y, 1e-4), "roundtrip mismatch: {x} vs {y}");
    }

    let down = chain.downsample(2);
    assert_eq!(down.angles.dims(), [1, 2, 2]);
    let up = down.upsample(2);
    assert_eq!(up.angles.dims(), [1, 4, 2]);

    // Padded slots beyond length=2 must be ignored when downsampling by 4.
    let mut padded_chain = DihedralAngleChain::from_dihedrals_vec(
        vec![vec![(0.5, -0.5), (0.5, -0.5), (2.5, -2.5), (2.5, -2.5)]],
        4,
        &dev,
    );
    padded_chain.lengths = Tensor::<1, Int>::full([1], 2i64, &dev);
    let masked_down = padded_chain.downsample(4);
    let md: Vec<f32> = masked_down.angles.to_data().try_to_vec().unwrap();
    assert!(approx_eq(md[0], 0.5, 1e-4));
    assert!(approx_eq(md[1], -0.5, 1e-4));
}

#[test]
fn backbone_coordinates_shapes_and_bond_lengths() {
    let dev = cpu();
    let coords_xyz = ChainBackboneCoordinates::from_xyz_vec(vec![vec![(0.0, 0.0, 0.0); 12]], 4, &dev);
    assert_eq!(coords_xyz.coordinates.dims(), [1, 12, 3]);

    let chain = DihedralAngleChain::from_dihedrals_vec(
        vec![vec![(-1.05, -0.75); 5]],
        5,
        &dev,
    );
    let bb = ChainBackboneCoordinates::from_torsion_angled_chain(chain);
    assert_eq!(bb.coordinates.dims(), [1, 15, 3]);

    let v: Vec<f32> = bb.coordinates.to_data().try_to_vec().unwrap();
    let dist = |i: usize, j: usize| {
        let dx = v[i * 3] - v[j * 3];
        let dy = v[i * 3 + 1] - v[j * 3 + 1];
        let dz = v[i * 3 + 2] - v[j * 3 + 2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    assert!(approx_eq(dist(0, 1), L_N_CA, 1e-2));
    assert!(approx_eq(dist(1, 2), L_CA_C, 1e-2));
    assert!(approx_eq(dist(2, 3), L_C_N, 1e-2));
}

#[test]
fn loss_ignores_padded_residues_and_is_zero_on_exact_match() {
    let dev = cpu();
    let cfg = LossConfig::default();

    let target = DihedralAngleChain::from_dihedrals_vec(
        vec![vec![(-1.0, -0.8), (-1.2, -0.7), (0.0, 0.0), (0.0, 0.0)]],
        4,
        &dev,
    );
    let pred_noisy_pad = DihedralAngleChain::from_dihedrals_vec(
        vec![vec![(-1.0, -0.8), (-1.2, -0.7), (2.5, -2.1), (-1.9, 2.7)]],
        4,
        &dev,
    );
    let mask = lengths_to_mask(&[2], 4, &dev);
    let target_dist = ChainBackboneCoordinates::from_torsion_angled_chain(target.clone())
        .pairwise_distances();

    let losses = compute_basic_loss(&pred_noisy_pad, &target, &target_dist, &mask, &cfg);
    let geo: Vec<f32> = losses.geodesic_loss.to_data().try_to_vec().unwrap();
    let disto: Vec<f32> = losses.distogram_loss.to_data().try_to_vec().unwrap();
    assert!(geo[0] < 1e-6, "geodesic loss leaked padding: {}", geo[0]);
    assert!(disto[0] < 1e-5, "distogram loss leaked padding: {}", disto[0]);

    // Velocity MSE = 0 on exact match and implied_clean_angles recovers x1.
    let x0 = Tensor::<3>::zeros([1, 4, 2], &dev);
    let vel = target_velocity(x0.clone(), target.angles.clone());
    let xt = wrap_torus(x0 + vel.clone() * 0.4);
    let t = Tensor::<1>::from_floats([0.4], &dev);
    let implied_angles = DihedralAngleChain {
        angles: implied_clean_angles(xt, vel.clone(), t),
        goarsity: target.goarsity.clone(),
        lengths: target.lengths.clone(),
    };
    let flow = compute_step_loss(
        &vel,
        &vel,
        &implied_angles,
        &target,
        &target_dist,
        &mask,
        &cfg,
    );
    let vmse: Vec<f32> = flow.velocity_mse_loss.to_data().try_to_vec().unwrap();
    let ftotal: Vec<f32> = flow.total_loss.to_data().try_to_vec().unwrap();
    assert!(vmse[0] < 1e-6, "velocity MSE should be 0, got {}", vmse[0]);
    assert!(ftotal[0] < 1e-5, "flow total loss should be 0, got {}", ftotal[0]);
}

#[test]
fn model_coarsity_schedule_step_cfg_and_run() {
    assert_eq!(WrapnfoldModel::coarsity_schedule(), [16, 4, 1]);

    let dev = cpu();
    let cfg = WrapnfoldModelConfig::new()
        .with_d_model(32)
        .with_num_heads(4)
        .with_num_layers(1)
        .with_d_ff(64)
        .with_xlstm_d_ff(48)
        .with_max_seq_len(64)
        .with_dropout(0.0);
    let model = WrapnfoldModel::new(&cfg, &dev);

    let aa = AminoAcidDistribution::from_vec(
        vec![vec![AminoAcid::Ala; 16], vec![AminoAcid::Gly; 12]],
        16,
        &dev,
    );
    let noised = DihedralAngleChain::random_uniform(2, 16, &dev).sincos();
    let prev = DihedralAngleChain::zeroes(2, 16, &dev).sincos();
    let t = Tensor::<1>::from_floats([0.2, 0.8], &dev);
    let k = Tensor::<1, Int>::from_data(TensorData::new(vec![4i64, 1i64], [2]), &dev);
    let mask = lengths_to_mask(&[16, 12], 16, &dev);

    let cond = model.step(noised.clone(), prev.clone(), &aa, t.clone(), k.clone(), Some(&mask));
    assert_eq!(cond.angles.dims(), [2, 16, 2]);
    let cond_lengths: Vec<i64> = cond.lengths.to_data().iter::<i64>().collect();
    assert_eq!(cond_lengths, vec![16, 12]);

    let cfg1 = model.step_cfg(noised, prev, &aa, t, k, Some(&mask), 1.0);
    let c1: Vec<f32> = cond.angles.to_data().try_to_vec().unwrap();
    let c2: Vec<f32> = cfg1.angles.to_data().try_to_vec().unwrap();
    for (a, b) in c1.iter().zip(c2.iter()) {
        assert!(approx_eq(*a, *b, 1e-5));
    }

    let generated = model.run(&aa, 2, 1.5, 123);
    assert_eq!(generated.angles.dims(), [2, 16, 2]);
    let gvals: Vec<f32> = generated.angles.to_data().try_to_vec().unwrap();
    assert!(gvals.iter().all(|v| v.is_finite()));
}

#[test]
fn ramachandran_and_structure_metrics_behave_as_expected() {
    assert_eq!(
        classify_ramachandran(-63.0f32.to_radians(), -43.0f32.to_radians(), AminoAcid::Ala),
        RamachandranClass::Favored
    );
    assert_eq!(
        classify_ramachandran(-120.0f32.to_radians(), 130.0f32.to_radians(), AminoAcid::Ala),
        RamachandranClass::Favored
    );
    assert_eq!(
        classify_ramachandran(120.0f32.to_radians(), 120.0f32.to_radians(), AminoAcid::Gly),
        RamachandranClass::Outlier
    );

    let favored_angles = vec![(-63.0f32.to_radians(), -43.0f32.to_radians()); 4];
    let outlier_angles = vec![(120.0f32.to_radians(), 120.0f32.to_radians()); 4];
    let aas = vec![AminoAcid::Gly; 4];

    let fav_stats = ramachandran_stats(&favored_angles, &aas);
    let out_stats = ramachandran_stats(&outlier_angles, &aas);
    assert!(fav_stats.favored_pct > 99.0);
    assert!(out_stats.outlier_pct > 99.0);
    assert!(fav_stats.rama_z > out_stats.rama_z);

    let target: Vec<[f32; 3]> = (0..12)
        .map(|i| {
            let t = i as f32 * 0.5;
            [t * 1.8, (t * 1.2).sin() * 2.0, (t * 1.2).cos() * 2.0]
        })
        .collect();
    // Apply 90-degree Z rotation + translation
    let rotated: Vec<[f32; 3]> = target
        .iter()
        .map(|p| [-p[1] + 10.0, p[0] - 5.0, p[2] + 3.0])
        .collect();

    assert!(kabsch_rmsd(&rotated, &target) < 1e-4);
    assert!(tm_score(&rotated, &target) > 0.999);
    assert!(lddt_score(&rotated, &target, 15.0) > 0.999);

    let perturbed: Vec<[f32; 3]> = target
        .iter()
        .enumerate()
        .map(|(i, p)| [p[0] + (i as f32 % 3.0) * 1.5, p[1], p[2] - 2.0])
        .collect();
    assert!(tm_score(&perturbed, &target) < tm_score(&rotated, &target));

    let (mae, rmse) = angular_mae_rmse_deg(
        &[(179.0f32.to_radians(), 0.0)],
        &[(-179.0f32.to_radians(), 0.0)],
    );
    assert!(approx_eq(mae, 1.0, 1e-3));
    assert!(approx_eq(rmse, (2.0f32).sqrt(), 1e-3));

    assert_eq!(clash_rate(&target, 0.5), 0.0);

    let metrics = evaluate_structure(&favored_angles, &favored_angles, &rotated, &target, &aas, 2.0);
    assert!(metrics.ca_rmsd < 1e-3);
    assert!(metrics.backbone_rmsd < 1e-3);
    assert!(metrics.ramachandran.favored_pct > 99.0);
}

#[test]
fn dihedral_chain_to_pdb_strings_respects_lengths_and_residue_names() {
    let dev = cpu();
    let chain = DihedralAngleChain::from_dihedrals_vec(
        vec![
            vec![(-1.05, -0.75), (-1.1, -0.7), (-1.0, -0.8)],
            vec![(-2.1, 2.2), (-2.0, 2.3)],
        ],
        4,
        &dev,
    );
    let aa = AminoAcidDistribution::from_vec(
        vec![
            vec![AminoAcid::Ala, AminoAcid::Gly, AminoAcid::Val],
            vec![AminoAcid::Pro, AminoAcid::Ser],
        ],
        4,
        &dev,
    );

    let pdbs = chain.to_pdb_strings(Some(&aa), 'A');
    assert_eq!(pdbs.len(), 2);

    let lines0: Vec<&str> = pdbs[0].lines().collect();
    let atoms0: Vec<&&str> = lines0.iter().filter(|l| l.starts_with("ATOM  ")).collect();
    assert_eq!(atoms0.len(), 9);
    assert!(atoms0[0].contains(" N  ") && atoms0[0].contains(" ALA A   1"));
    assert!(atoms0[3].contains(" N  ") && atoms0[3].contains(" GLY A   2"));
    assert!(atoms0[7].contains(" CA ") && atoms0[7].contains(" VAL A   3"));
    assert!(lines0.iter().any(|l| l.starts_with("TER   ") && l.contains("VAL A   3")));
    assert_eq!(lines0.last().copied(), Some("END"));

    let lines1: Vec<&str> = pdbs[1].lines().collect();
    let atoms1: Vec<&&str> = lines1.iter().filter(|l| l.starts_with("ATOM  ")).collect();
    assert_eq!(atoms1.len(), 6);
    assert!(atoms1[0].contains(" PRO A   1"));
    assert!(atoms1[3].contains(" SER A   2"));

    let pdbs_default = chain.to_pdb_strings(None, 'B');
    assert!(pdbs_default[0].lines().next().unwrap().contains(" ALA B   1"));
}

#[test]
fn velocity_mse_wraps_across_torus_seam() {
    let dev = cpu();
    let pred = Tensor::<1>::from_floats([PI - 0.05, -PI + 0.05], &dev).reshape([1, 1, 2]);
    let target = Tensor::<1>::from_floats([-PI + 0.05, PI - 0.05], &dev).reshape([1, 1, 2]);
    let mask = lengths_to_mask(&[1], 1, &dev);

    let mse: Vec<f32> = compute_velocity_mse_loss(&pred, &target, &mask)
        .to_data()
        .try_to_vec()
        .unwrap();
    // Each component is 0.10 rad apart on the torus -> sum of squares = 0.02 (not ~76.4).
    assert!(approx_eq(mse[0], 0.02, 1e-4), "expected wrapped MSE ~0.02, got {}", mse[0]);
}
