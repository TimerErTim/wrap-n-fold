use std::fs;

use wrapnfold_train::logger::TensorboardLogger;

fn event_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("events.out.tfevents."))
        })
        .collect()
}

#[test]
fn tensorboard_logger_advances_steps_and_writes_events() {
    let dir = std::env::temp_dir().join(format!("wrapnfold_tb_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let mut logger = TensorboardLogger::new(&dir).unwrap();
    assert_eq!(logger.current_step(), 0);
    assert_eq!(logger.advance_step(), 1);
    logger.log_scalar("train/total_loss", 0.5).unwrap();
    logger.set_step(2);
    logger.log_scalar("valid/ca_rmsd", 1.2).unwrap();
    logger.flush().unwrap();

    let files = event_files(&dir);
    assert_eq!(files.len(), 1, "expected one TensorBoard event file");
    assert!(fs::metadata(&files[0]).unwrap().len() > 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tensorboard_logger_preserves_previous_logs_on_reopen() {
    let dir =
        std::env::temp_dir().join(format!("wrapnfold_tb_append_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let mut first = TensorboardLogger::new(&dir).unwrap();
    first.set_step(1);
    first.log_scalar("train/total_loss", 1.0).unwrap();
    first.flush().unwrap();
    drop(first);

    let files_after_first = event_files(&dir);
    assert_eq!(files_after_first.len(), 1);
    let first_path = files_after_first[0].clone();
    let first_len = fs::metadata(&first_path).unwrap().len();
    assert!(first_len > 0);

    let mut second = TensorboardLogger::new(&dir).unwrap();
    second.set_step(2);
    second.log_scalar("train/total_loss", 0.5).unwrap();
    second.flush().unwrap();
    drop(second);

    let files_after_second = event_files(&dir);
    assert_eq!(
        files_after_second.len(),
        2,
        "reopening same logdir must create a new event file instead of overwriting"
    );
    assert_eq!(
        fs::metadata(&first_path).unwrap().len(),
        first_len,
        "previous event file must remain intact"
    );
    assert!(
        files_after_second
            .iter()
            .all(|p| fs::metadata(p).unwrap().len() > 0)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn render_backbone_overlay_outputs_valid_png_and_logs_image() {
    let target: Vec<[f32; 3]> = (0..20)
        .map(|i| {
            let t = i as f32 * 0.6;
            [t * 1.5, t.sin() * 3.0, t.cos() * 3.0]
        })
        .collect();
    let pred: Vec<[f32; 3]> = target
        .iter()
        .enumerate()
        .map(|(i, p)| [p[0] + 0.5, p[1] + (i as f32 * 0.2).sin(), p[2] - 0.3])
        .collect();

    let img = wrapnfold_train::render::render_backbone_overlay_png(&pred, &target).unwrap();
    assert_eq!(img.width, 1024);
    assert_eq!(img.height, 512);
    assert!(img.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let empty = wrapnfold_train::render::render_backbone_overlay_png(&[], &[]).unwrap();
    assert!(empty.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let dir = std::env::temp_dir().join(format!("wrapnfold_tb_img_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let mut logger = TensorboardLogger::new(&dir).unwrap();
    logger.set_step(5);
    logger
        .log_image(
            "valid/structure_overlay_0",
            img.width as i32,
            img.height as i32,
            img.png_bytes,
        )
        .unwrap();
    logger.flush().unwrap();

    let files = event_files(&dir);
    assert_eq!(files.len(), 1);
    assert!(fs::metadata(&files[0]).unwrap().len() > 100);

    let _ = fs::remove_dir_all(&dir);
}
