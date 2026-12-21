use burn::{data::dataloader::batcher::Batcher, tensor::Device};
use structscope_core::{InputFormat, ParseOptions, parse_str};
use wrapnfold_dataload::{DomainListItem, LoadedChain, LoadedStructure, TrainBatcher};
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
fn train_batcher_handles_variable_lengths_and_aligns_to_coarsity() {
    let dev = Device::flex();
    let batcher = TrainBatcher::new(7, 20); // rounds up to 32 (multiple of 16)
    let items = vec![make_structure(10), make_structure(45)];
    let batch = batcher.batch(items, &dev);

    assert_eq!(batch.batch_size, 2);
    assert_eq!(batch.chain_length, 32);
    assert_eq!(batch.x_t.vectors.dims(), [2, 32, 4]);
    assert_eq!(batch.x_k_pred.vectors.dims(), [2, 32, 4]);
    assert_eq!(batch.x_angles.angles.dims(), [2, 32, 2]);
    assert_eq!(batch.x_selfdistances.distances.dims(), [2, 96, 96]);
    assert_eq!(batch.aa_distr.probabilities.dims(), [2, 32, 20]);
    assert_eq!(batch.length_mask.dims(), [2, 32]);
    assert_eq!(batch.t.dims(), [2]);
    assert_eq!(batch.k.dims(), [2]);
}
