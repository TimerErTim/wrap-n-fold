use std::fs;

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
    logger.set_step(2);
    logger.log_scalar("valid/ca_rmsd", 1.2).unwrap();
    logger.flush().unwrap();

    let meta = fs::metadata(&log_file).unwrap();
    assert!(meta.len() > 0, "expected non-empty TensorBoard event file");

    let _ = fs::remove_dir_all(&dir);
}
