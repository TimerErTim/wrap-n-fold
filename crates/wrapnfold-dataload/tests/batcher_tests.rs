use burn::{data::dataloader::batcher::Batcher, tensor::Device};
use structscope_core::{InputFormat, ParseOptions, parse_str};
use wrapnfold_dataload::{
    DomainListItem, InferenceBatcher, LoadedChain, LoadedStructure, TrainBatcher,
};
use wrapnfold_model::domain::AminoAcid;

fn make_structure(len: usize) -> LoadedStructure {
    let mut coords = Vec::with_capacity(len * 3);
    for i in 0..len {
        let base = i as f32 * 3.8;
        coords.push((base, 0.0, 0.0));
        coords.push((base + 1.4, 0.0, 0.0));
        coords.push((base + 2.8, 0.5, 0.0));
    }
    LoadedStructure {
        domain: DomainListItem {
            label: format!("d_{len}"),
            class_id: 1,
            architecture_id: 10,
            topology_id: 100,
            homologous_superfamily_id: 1000,
            residue_count: len as u32,
            resolution: 1.5,
        },
        structure: parse_str(
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n",
            InputFormat::Pdb,
            None,
            ParseOptions { keep_hetero: false },
        )
        .unwrap(),
        chains: vec![LoadedChain {
            chain_id: "A".to_string(),
            length: len,
            backbone_coordinates: coords,
            amino_acids: vec![AminoAcid::Ala; len],
            backbone_dihedrals: vec![(-1.05, -0.75); len],
        }],
    }
}

#[test]
fn train_batcher_uses_variable_batch_length_and_per_sample_coarsity() {
    let dev = Device::flex();
    let max_chain_length = 20;
    let batcher = TrainBatcher::new(7, max_chain_length, 0.0);
    let items = vec![
        Ok(make_structure(10)),
        Err("invalid".to_string()),
        Ok(make_structure(45)),
    ];
    let batch = batcher.batch(items, &dev);

    assert_eq!(batch.batch_size, 2);
    let k_vals: Vec<f32> = batch.k.to_data().try_to_vec().unwrap();
    let expected_len = [10usize, 20usize]
        .iter()
        .zip(k_vals.iter())
        .map(|(&len, &k)| len.div_ceil(k as usize))
        .max()
        .unwrap();

    assert_eq!(batch.chain_length, expected_len);
    assert!(batch.chain_length <= max_chain_length);
    assert_eq!(batch.x_t.vectors.dims(), [2, expected_len, 4]);
    assert_eq!(batch.x_k_pred.vectors.dims(), [2, expected_len, 4]);
    assert_eq!(batch.x_angles.angles.dims(), [2, expected_len, 2]);
    assert_eq!(
        batch.x_selfdistances.distances.dims(),
        [2, expected_len * 3, expected_len * 3]
    );
    assert_eq!(batch.aa_distr.probabilities.dims(), [2, expected_len, 20]);
    assert_eq!(batch.length_mask.dims(), [2, expected_len]);
    assert_eq!(batch.t.dims(), [2]);
    assert_eq!(batch.k.dims(), [2]);
}

#[test]
fn train_batcher_applies_cfg_dropout_deterministically() {
    let dev = Device::flex();
    let batcher = TrainBatcher::new(42, 32, 1.0);
    let batch = batcher.batch(vec![Ok(make_structure(16))], &dev);
    let probs: Vec<f32> = batch.aa_distr.probabilities.to_data().try_to_vec().unwrap();
    assert!(probs.iter().all(|&p| p == 0.0));
}

#[test]
fn inference_batcher_uses_variable_length_and_skips_errors() {
    let dev = Device::flex();
    let batcher = InferenceBatcher::new(32);
    let batch = batcher.batch(
        vec![
            Ok(make_structure(10)),
            Err("gap".to_string()),
            Ok(make_structure(24)),
        ],
        &dev,
    );

    assert_eq!(batch.batch_size, 2);
    assert_eq!(batch.chain_length, 24);
    assert_eq!(batch.aa_distr.probabilities.dims(), [2, 24, 20]);
    assert_eq!(batch.x_angles.angles.dims(), [2, 24, 2]);
    assert_eq!(batch.x_selfdistances.distances.dims(), [2, 72, 72]);
    assert_eq!(batch.length_mask.dims(), [2, 24]);
}

#[test]
fn amino_acid_from_three_letter_is_case_insensitive() {
    assert_eq!(AminoAcid::from_three_letter("ALA"), AminoAcid::Ala);
    assert_eq!(AminoAcid::from_three_letter("ala"), AminoAcid::Ala);
    assert_eq!(AminoAcid::from_three_letter("Gly"), AminoAcid::Gly);
    assert_eq!(AminoAcid::from_three_letter("pRo"), AminoAcid::Pro);
    assert_eq!(AminoAcid::from_three_letter("XYZ"), AminoAcid::Unknown);
    assert_eq!(AminoAcid::from_three_letter("AL"), AminoAcid::Unknown);
}
