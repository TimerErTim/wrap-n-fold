use std::path::PathBuf;

use burn::tensor::Device;
use rustc_hash::FxHashMap;
use structscope_core::{InputFormat, ParseOptions, parse_str};
use structscope_features::dihedral::{self, ResidueDihedrals};
use wrapnfold_model::proteinchains::{ChainBackboneCoordinates, DihedralAngleChain};

#[test]
fn real_pdb_self_distance_roundtrip_matches_within_tolerance() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let pdb_path = manifest_dir
        .join("../../data/cath-dataset-nonredundant-S40/155cA00");
    if !pdb_path.is_file() {
        eprintln!("Skipping PDB roundtrip test: {} not found", pdb_path.display());
        return;
    }

    let content = std::fs::read_to_string(&pdb_path).expect("read PDB");
    let structure = parse_str(
        &content,
        InputFormat::Pdb,
        Some(pdb_path.display().to_string()),
        ParseOptions { keep_hetero: false },
    )
    .expect("parse PDB");

    let by_chain = dihedral::backbone_dihedrals(&structure).into_iter().fold(
        FxHashMap::<String, Vec<ResidueDihedrals>>::default(),
        |mut acc, item| {
            acc.entry(item.chain_id.clone()).or_default().push(item);
            acc
        },
    );
    let mut chain_dihedrals = by_chain.into_values().next().expect("at least one chain");
    chain_dihedrals.sort_by_key(|d| d.seq_number);
    let chain_id = chain_dihedrals[0].chain_id.clone();
    let structure_chain = structure
        .chains
        .iter()
        .find(|c| c.id == chain_id)
        .expect("matching chain");

    let mut coords = Vec::with_capacity(chain_dihedrals.len() * 3);
    let mut angles = Vec::with_capacity(chain_dihedrals.len());
    for d in &chain_dihedrals {
        angles.push((
            d.phi.unwrap_or(0.0).to_radians() as f32,
            d.psi.unwrap_or(0.0).to_radians() as f32,
        ));
        let residue = structure_chain
            .residues
            .iter()
            .find(|r| r.seq_number == d.seq_number)
            .expect("matching residue");
        for atom_name in ["N", "CA", "C"] {
            let atom = residue
                .atoms
                .iter()
                .find(|a| a.name == atom_name)
                .expect("backbone atom");
            coords.push((atom.x as f32, atom.y as f32, atom.z as f32));
        }
    }

    let len = angles.len();
    let dev = Device::flex();

    let dist_from_coords: Vec<f32> = ChainBackboneCoordinates::from_xyz_vec(vec![coords], len, &dev)
        .pairwise_distances()
        .distances
        .to_data()
        .try_to_vec()
        .unwrap();

    let angle_chain = DihedralAngleChain::from_dihedrals_vec(vec![angles], len, &dev);
    let dist_from_angles: Vec<f32> =
        ChainBackboneCoordinates::from_torsion_angled_chain(angle_chain)
            .pairwise_distances()
            .distances
            .to_data()
            .try_to_vec()
            .unwrap();

    assert_eq!(dist_from_coords.len(), dist_from_angles.len());
    let n = len * 3;
    let mut sum_err = 0.0f64;
    let mut max_err = 0.0f32;
    let mut count = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = (dist_from_coords[i * n + j] - dist_from_angles[i * n + j]).abs();
            sum_err += diff as f64;
            if diff > max_err {
                max_err = diff;
            }
            count += 1;
        }
    }
    let mae = (sum_err / count as f64) as f32;
    println!("PDB 155cA00 ({len} residues): self-distance roundtrip MAE = {mae:.4} Å, max = {max_err:.4} Å");

    // Exact NeRF matches idealized-geometry reference (155cA00 MAE ≈ 4.11 Å due to crystal
    // bond-length/angle/omega variance accumulating across 134 residues).
    assert!(mae < 4.5, "roundtrip MAE too high: {mae:.4} Å (max {max_err:.4} Å)");

    // Over a local 10-residue window, idealized drift stays small and catches sign/shift bugs.
    let mut local_err = 0.0f64;
    let mut local_cnt = 0usize;
    let local_n = 30.min(n);
    for i in 0..local_n {
        for j in (i + 1)..local_n {
            local_err += (dist_from_coords[i * n + j] - dist_from_angles[i * n + j]).abs() as f64;
            local_cnt += 1;
        }
    }
    let local_mae = (local_err / local_cnt as f64) as f32;
    assert!(local_mae < 1.0, "local 10-res roundtrip MAE too high: {local_mae:.4} Å");
}
