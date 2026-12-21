use std::fs;

use wrapnfold_model::metrics::{RamaStats, StructureMetrics};
use wrapnfold_train::logger::TensorboardLogger;

#[test]
fn tensorboard_logger_advances_steps_and_writes_events() {
    let dir = std::env::temp_dir().join(format!("wrapnfold_tb_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let log_file = dir.join("events.out.tfevents.test");
    let mut logger = TensorboardLogger::new(&log_file).unwrap();
    assert_eq!(logger.current_step(), 0);
    assert_eq!(logger.advance_step(), 1);
    logger.log_scalar("train/total_loss", 0.5).unwrap();

    let metrics = StructureMetrics {
        ca_rmsd: 1.2,
        backbone_rmsd: 1.5,
        tm_score: 0.85,
        lddt: 0.88,
        dihedral_mae_deg: 12.0,
        dihedral_rmse_deg: 18.0,
        clash_rate: 0.01,
        ramachandran: RamaStats {
            favored_pct: 92.0,
            allowed_pct: 6.0,
            outlier_pct: 2.0,
            total: 50,
            rama_z: 0.4,
        },
    };
    logger.set_step(2);
    logger.log_structure_metrics("valid", &metrics).unwrap();
    logger.flush().unwrap();

    let meta = fs::metadata(&log_file).unwrap();
    assert!(meta.len() > 0, "expected non-empty TensorBoard event file");

    let _ = fs::remove_dir_all(&dir);
}
