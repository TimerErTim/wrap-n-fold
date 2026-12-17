use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use burn::backend::{Autodiff, Flex, flex::FlexDevice};
use burn::tensor::backend::Backend;
use depixy_data::degrade::block_average_frame;
use depixy_data::{
    DataLoaderConfig, RgbFrame, VideoEncodeConfig, VideoFrameReader, VideoFrameWriter,
    build_fixed_synthetic_val_batch,
};
use depixy_model::{DepixyLossConfig, DepixyModelConfig, DepixyNet};
use depixy_train::{
    InferConfig, MaskMode, TrainConfig, ValidateConfig, assert_loss_decreased,
    check_temporal_consistency, checkpoint_paths, compute_lr, list_complete_checkpoints,
    load_model_for_validation, load_model_from_path, run_training, run_validation,
    run_video_uncensor, save_best_model,
};

type CpuAutodiff = Autodiff<Flex>;

fn temp_test_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "depixy_train_test_{name}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn find_tfevents_files(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("events.out.tfevents."))
        })
        .collect()
}

#[test]
fn lr_schedule_covers_warmup_infinite_bounded_and_cyclic() {
    let mut cfg = TrainConfig {
        lr: 1e-3,
        warmup_steps: 10,
        max_steps: None,
        lr_cycle_steps: None,
        ..TrainConfig::default()
    };

    // Warmup ramp
    assert!((compute_lr(1, &cfg) - 1e-4).abs() < 1e-9);
    assert!((compute_lr(5, &cfg) - 5e-4).abs() < 1e-9);
    assert!((compute_lr(10, &cfg) - 1e-3).abs() < 1e-9);

    // Infinite mode stays constant after warmup
    assert!((compute_lr(500, &cfg) - 1e-3).abs() < 1e-9);

    // Bounded cosine decay ends at 0.05 * lr
    cfg.max_steps = Some(110);
    let mid_lr = compute_lr(60, &cfg);
    let end_lr = compute_lr(110, &cfg);
    assert!((mid_lr - 0.525e-3).abs() < 1e-7, "mid_lr={mid_lr}");
    assert!((end_lr - 0.05e-3).abs() < 1e-7, "end_lr={end_lr}");

    // Cyclic cosine mode repeats
    cfg.max_steps = None;
    cfg.lr_cycle_steps = Some(20);
    assert!((compute_lr(10, &cfg) - 1e-3).abs() < 1e-9);
    assert!((compute_lr(30, &cfg) - 1e-3).abs() < 1e-9);
    assert!(compute_lr(20, &cfg) < 1e-3);
}

#[test]
fn missing_explicit_data_dir_fails_hard_without_synthetic_fallback() {
    let root = temp_test_dir("missing_data");
    let cfg = TrainConfig {
        data_dir: Some(root.join("does_not_exist")),
        checkpoint_dir: root.join("ckpt"),
        tb_dir: root.join("tb"),
        max_steps: Some(2),
        image_size: 64,
        use_synthetic_for_test: false,
        ..TrainConfig::default()
    };

    let device = FlexDevice;
    let err = run_training::<CpuAutodiff>(&cfg, &device)
        .expect_err("missing dataset must return Err and never fall back to synthetic");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("does_not_exist") || msg.contains("dataset"),
        "unexpected error message: {msg}"
    );

    let val_cfg = ValidateConfig {
        data_dir: Some(root.join("does_not_exist")),
        checkpoint_dir: root.join("ckpt"),
        ..ValidateConfig::default()
    };
    assert!(run_validation::<Flex>(&val_cfg, &device).is_err());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cpu_bounded_training_checkpoint_resume_temporal_and_tensorboard() {
    let root = temp_test_dir("cpu_resume");
    let ckpt_dir = root.join("checkpoints");
    let tb_dir = root.join("tb");

    let model_cfg = DepixyModelConfig::new().with_base_channels(16);
    let base_cfg = TrainConfig {
        data_dir: None,
        cache_dir: None,
        amp_f16: false,
        checkpoint_dir: ckpt_dir.clone(),
        tb_dir: tb_dir.clone(),
        resume: None,
        max_steps: Some(16),
        batch_size: 2,
        seq_len: 3,
        image_size: 64,
        lr: 8e-4,
        warmup_steps: 2,
        lr_cycle_steps: None,
        log_every: 4,
        val_every: 8,
        checkpoint_every: 8,
        tb_image_every: 8,
        keep_last_checkpoints: 2,
        seed: 77,
        grad_accum_steps: 1,
        val_batches: 1,
        target_psnr_gain: None,
        model_config: model_cfg.clone(),
        loss_config: DepixyLossConfig::default(),
        use_synthetic_for_test: true,
        num_workers: 1,
        run_id: "cpu-test".to_string(),
        ..TrainConfig::default()
    };

    let device = FlexDevice;
    let run1 = run_training::<CpuAutodiff>(&base_cfg, &device).expect("phase 1 training");
    assert_eq!(run1.start_step, 1);
    assert_eq!(run1.end_step, 16);
    assert_eq!(run1.last_checkpoint_step, Some(16));
    assert_eq!(run1.step_losses.len(), 16);

    // Check loss decreased during initial run
    let (init_l, fin_l) = assert_loss_decreased(&run1.step_losses).expect("loss should decrease");
    assert!(fin_l < init_l);

    // Verify atomic checkpoint files exist for step 16 and pruning kept <= 2
    let steps = list_complete_checkpoints(&ckpt_dir).unwrap();
    assert!(steps.contains(&16));
    assert!(steps.len() <= 2);
    let paths16 = checkpoint_paths(&ckpt_dir, 16);
    assert!(paths16.model_path.is_file());
    assert!(paths16.optimizer_path.is_file());
    assert!(paths16.meta_path.is_file());

    // Resume from step 16 and continue to step 24
    let resume_cfg = TrainConfig {
        resume: Some("latest".to_string()),
        max_steps: Some(24),
        checkpoint_every: 4,
        val_every: 4,
        tb_image_every: 4,
        ..base_cfg.clone()
    };
    let run2 = run_training::<CpuAutodiff>(&resume_cfg, &device).expect("phase 2 resumed training");
    assert_eq!(run2.start_step, 17);
    assert_eq!(run2.end_step, 24);
    assert_eq!(run2.step_losses.first().unwrap().0, 17);
    assert_eq!(run2.step_losses.last().unwrap().0, 24);
    assert_eq!(run2.last_checkpoint_step, Some(24));

    // Continuous loss progression: resumed end mean < initial phase 1 start mean
    let resumed_end_mean: f64 = run2.step_losses[run2.step_losses.len() - 4..]
        .iter()
        .map(|(_, l)| *l)
        .sum::<f64>()
        / 4.0;
    assert!(
        resumed_end_mean < init_l,
        "resumed end loss ({resumed_end_mean:.4}) should stay below initial loss ({init_l:.4})"
    );

    // Verify pruning kept only the 2 latest checkpoints (20 and 24)
    let steps_after = list_complete_checkpoints(&ckpt_dir).unwrap();
    assert_eq!(steps_after, vec![20, 24]);

    // Verify validation_summary.json was written
    assert!(ckpt_dir.join("validation_summary.json").is_file());

    // Verify TensorBoard event files exist and contain PNG image payloads
    let tf_files = find_tfevents_files(&tb_dir);
    assert!(
        !tf_files.is_empty(),
        "expected TensorBoard .tfevents file(s)"
    );
    let any_has_png = tf_files.iter().any(|p| {
        let bytes = fs::read(p).unwrap();
        bytes.windows(8).any(|w| w == b"\x89PNG\r\n\x1a\n")
    });
    assert!(
        any_has_png,
        "expected embedded PNG comparison image inside .tfevents"
    );

    // Verify validate flow & temporal consistency check on restored model
    let val_cfg = ValidateConfig {
        data_dir: None,
        cache_dir: None,
        amp_f16: false,
        checkpoint_dir: ckpt_dir.clone(),
        checkpoint: "latest".to_string(),
        tb_dir: Some(root.join("tb_val")),
        num_batches: 2,
        batch_size: 2,
        seq_len: 3,
        image_size: 64,
        seed: 99,
        loss_config: DepixyLossConfig::default(),
        use_synthetic_for_test: true,
    };
    let val_summary = run_validation::<Flex>(&val_cfg, &device).expect("validation run");
    assert_eq!(val_summary.checkpoint_step, Some(24));
    assert!(val_summary.psnr_masked_pred.is_finite());
    assert!(val_summary.temporal_consistency_error < 0.08);

    // Direct temporal consistency check on multi-frame [B, T, 3, H, W] outputs
    let (loaded_model, meta) =
        load_model_for_validation::<Flex>(&ckpt_dir, depixy_train::ResumeTarget::Step(24), &device)
            .unwrap();
    assert_eq!(meta.step, 24);
    let mut dl_cfg = DataLoaderConfig {
        batch_size: 2,
        seq_len: 4,
        height: 64,
        width: 64,
        ..DataLoaderConfig::default()
    };
    dl_cfg.augment.target_width = 64;
    dl_cfg.augment.target_height = 64;
    let val_batch = build_fixed_synthetic_val_batch(&dl_cfg, 1234).unwrap();
    let t_metrics = check_temporal_consistency(&loaded_model, &val_batch, &device);
    assert!(
        t_metrics.temporal_consistency_error < 0.08,
        "temporal_consistency_error={} >= 0.08",
        t_metrics.temporal_consistency_error
    );
    assert!(t_metrics.temporal_flicker_ratio.is_finite());

    let _ = fs::remove_dir_all(&root);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_training_checkpoint_resume_temporal_and_metrics() {
    use burn::backend::{Cuda, cuda::CudaDevice};

    type CudaAutodiff = Autodiff<Cuda>;

    let root = temp_test_dir("cuda_e2e");
    let ckpt_dir = root.join("checkpoints");
    let tb_dir = root.join("tb");
    let device = CudaDevice::default();

    let model_cfg = DepixyModelConfig::new().with_base_channels(16);
    let cfg1 = TrainConfig {
        data_dir: None,
        cache_dir: None,
        amp_f16: true,
        checkpoint_dir: ckpt_dir.clone(),
        tb_dir: tb_dir.clone(),
        resume: None,
        max_steps: Some(45),
        batch_size: 2,
        seq_len: 4,
        image_size: 64,
        lr: 3e-4,
        warmup_steps: 4,
        lr_cycle_steps: None,
        log_every: 9,
        val_every: 45,
        checkpoint_every: 45,
        tb_image_every: 45,
        keep_last_checkpoints: 3,
        seed: 42,
        grad_accum_steps: 1,
        val_batches: 1,
        target_psnr_gain: None,
        model_config: model_cfg.clone(),
        loss_config: DepixyLossConfig::default(),
        use_synthetic_for_test: true,
        num_workers: 2,
        run_id: "cuda-test".to_string(),
        ..TrainConfig::default()
    };

    let run1 = run_training::<CudaAutodiff>(&cfg1, &device).expect("CUDA phase 1 training");
    assert_eq!(run1.end_step, 45);
    let (init1, fin1) = assert_loss_decreased(&run1.step_losses).expect("CUDA loss should drop");
    assert!(fin1 < init1);

    // Resume from step 45 -> 90
    let cfg2 = TrainConfig {
        resume: Some("45".to_string()),
        max_steps: Some(90),
        val_every: 45,
        checkpoint_every: 45,
        tb_image_every: 45,
        ..cfg1
    };
    let run2 = run_training::<CudaAutodiff>(&cfg2, &device).expect("CUDA phase 2 resumed training");
    assert_eq!(run2.start_step, 46);
    assert_eq!(run2.end_step, 90);
    assert_eq!(run2.step_losses.first().unwrap().0, 46);
    assert_eq!(run2.step_losses.last().unwrap().0, 90);

    let val = run2
        .final_validation
        .expect("final validation summary must be present");
    assert!(
        val.psnr_masked_pred > val.psnr_masked_input,
        "CUDA masked pred PSNR ({:.2}) must exceed input PSNR ({:.2})",
        val.psnr_masked_pred,
        val.psnr_masked_input
    );
    assert!(
        val.l1_masked_pred < val.l1_masked_input,
        "CUDA masked pred L1 ({:.4}) must be < input L1 ({:.4})",
        val.l1_masked_pred,
        val.l1_masked_input
    );
    assert!(
        val.psnr_unmasked_pred >= 30.0,
        "CUDA unmasked PSNR ({:.2} dB) must be >= 30.0 dB",
        val.psnr_unmasked_pred
    );
    assert!(
        val.temporal_consistency_error < 0.08,
        "CUDA temporal_consistency_error ({:.4}) must be < 0.08",
        val.temporal_consistency_error
    );

    let tf_files = find_tfevents_files(&tb_dir);
    assert!(!tf_files.is_empty());
    let has_png = tf_files.iter().any(|p| {
        fs::read(p)
            .unwrap()
            .windows(8)
            .any(|w| w == b"\x89PNG\r\n\x1a\n")
    });
    assert!(has_png);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cpu_uncensor_video_end_to_end() {
    let root = temp_test_dir("uncensor_e2e");
    let ckpt_dir = root.join("ckpt");
    let device = FlexDevice;
    CpuAutodiff::seed(&device, 101);

    let model_cfg = DepixyModelConfig::new()
        .with_base_channels(16)
        .with_num_temporal_blocks(1);
    let model = DepixyNet::<CpuAutodiff>::new(&model_cfg, &device);
    save_best_model(&ckpt_dir, 10, "e2e", 0.05, 101, &model_cfg, &model).unwrap();

    // Create 8-frame 128x96 synthetic pixelated video (lossless MKV/FFV1 for bit-exact pixel verify)
    let (w, h, n) = (128u32, 96u32, 8usize);
    let clean: Vec<RgbFrame> = (0..n)
        .map(|t| {
            let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
            let cx = 64.0f32 + (t as f32) * 3.0;
            let cy = 48.0f32 + (t as f32) * 1.5;
            for y in 0..(h as usize) {
                for x in 0..(w as usize) {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let inside = dx * dx + dy * dy < 24.0 * 24.0;
                    let off = (y * (w as usize) + x) * 3;
                    if inside {
                        data[off] = 240;
                        data[off + 1] = 190;
                        data[off + 2] = 175;
                    } else {
                        data[off] = ((60 + y) % 255) as u8;
                        data[off + 1] = ((90 + x / 2) % 255) as u8;
                        data[off + 2] = ((140 + t * 4) % 255) as u8;
                    }
                }
            }
            RgbFrame::new(w, h, data).unwrap()
        })
        .collect();

    let (rx, ry, rw, rh) = (32usize, 24usize, 64usize, 48usize);
    let mut gt_mask = vec![0.0f32; (w as usize) * (h as usize)];
    for y in ry..ry + rh {
        for x in rx..rx + rw {
            gt_mask[y * (w as usize) + x] = 1.0;
        }
    }
    let pixelated: Vec<RgbFrame> = clean
        .iter()
        .map(|f| {
            let block_rgb = block_average_frame(f, 8, 0, 0);
            let mut out = f.data.clone();
            for y in ry..ry + rh {
                for x in rx..rx + rw {
                    let off = (y * (w as usize) + x) * 3;
                    out[off..off + 3].copy_from_slice(&block_rgb[off..off + 3]);
                }
            }
            RgbFrame::new(w, h, out).unwrap()
        })
        .collect();

    let in_mkv = root.join("in.mkv");
    let out_mkv = root.join("out.mkv");
    let enc_mkv = VideoEncodeConfig {
        width: w,
        height: h,
        fps: 24.0,
        source_for_audio: None,
        audio_limit_sec: None,
        video_codec: "ffv1".to_string(),
        crf: 18,
        preset: "medium".to_string(),
        audio_codec: "none".to_string(),
    };
    let mut writer = VideoFrameWriter::create(&in_mkv, &enc_mkv).unwrap();
    for f in &pixelated {
        writer.write_frame(f).unwrap();
    }
    writer.finish().unwrap();

    let mut infer_cfg = InferConfig::new(
        ckpt_dir.join("model_best.bpk"),
        in_mkv.clone(),
        out_mkv.clone(),
    );
    infer_cfg.amp_f16 = false;
    infer_cfg.window_frames = 5;
    infer_cfg.temporal_overlap = 2;
    infer_cfg.tile_size = 64;
    infer_cfg.tile_overlap = 16;
    infer_cfg.video_codec = "ffv1".to_string();
    infer_cfg.mask_mode = MaskMode::Rect {
        x: rx,
        y: ry,
        w: rw,
        h: rh,
        feather_px: 4,
    };

    let stats = run_video_uncensor::<Flex>(&infer_cfg, &device).unwrap();
    assert_eq!(stats.checkpoint_step, 10);
    assert_eq!(stats.total_frames, n);
    assert_eq!(stats.processed_frames, n);
    assert_eq!(stats.passthrough_frames, 0);
    assert!(stats.tiles_evaluated >= 2);

    let mut reader = VideoFrameReader::open(&out_mkv).unwrap();
    let mut decoded_out = Vec::new();
    while let Some(frame) = reader.read_frame().unwrap() {
        decoded_out.push(frame);
    }
    reader.finish().unwrap();
    assert_eq!(decoded_out.len(), n);

    // Unmasked pixels must remain 100% bit-for-bit identical to input
    let mut max_unmasked_diff = 0u8;
    for (out_f, in_f) in decoded_out.iter().zip(pixelated.iter()) {
        for (px_idx, &m) in gt_mask.iter().enumerate() {
            if m == 0.0 {
                let base = px_idx * 3;
                for c in 0..3 {
                    max_unmasked_diff =
                        max_unmasked_diff.max(out_f.data[base + c].abs_diff(in_f.data[base + c]));
                }
            }
        }
    }
    assert_eq!(
        max_unmasked_diff, 0,
        "expected bit-exact unmasked pixels on ffv1 output"
    );

    // Clean MP4 with auto-mask must skip GPU tiles and pass through identically
    let clean_mp4 = root.join("clean.mp4");
    let clean_out_mp4 = root.join("clean_out.mp4");
    let enc_mp4 = VideoEncodeConfig {
        width: w,
        height: h,
        fps: 24.0,
        source_for_audio: None,
        audio_limit_sec: None,
        video_codec: "auto".to_string(),
        crf: 18,
        preset: "medium".to_string(),
        audio_codec: "none".to_string(),
    };
    let mut clean_writer = VideoFrameWriter::create(&clean_mp4, &enc_mp4).unwrap();
    for f in &clean {
        clean_writer.write_frame(f).unwrap();
    }
    clean_writer.finish().unwrap();

    let mut auto_cfg = InferConfig::new(ckpt_dir, clean_mp4, clean_out_mp4.clone());
    auto_cfg.amp_f16 = false;
    auto_cfg.tile_size = 64;
    auto_cfg.tile_overlap = 16;
    let auto_stats = run_video_uncensor::<Flex>(&auto_cfg, &device).unwrap();
    assert_eq!(auto_stats.total_frames, n);
    assert_eq!(auto_stats.passthrough_frames, n);
    assert_eq!(auto_stats.processed_frames, 0);
    assert_eq!(auto_stats.tiles_evaluated, 0);
    assert!(clean_out_mp4.is_file());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cpu_stage2_init_weights_and_patchgan_smoke() {
    let root = temp_test_dir("stage2_gan");
    let s1_dir = root.join("s1");
    let s2_dir = root.join("s2");
    let tb_dir = root.join("tb");
    let device = FlexDevice;
    CpuAutodiff::seed(&device, 202);

    let model_cfg = DepixyModelConfig::new()
        .with_base_channels(16)
        .with_num_temporal_blocks(1);
    let init_model = DepixyNet::<CpuAutodiff>::new(&model_cfg, &device);
    save_best_model(&s1_dir, 50, "stage1", 0.07, 202, &model_cfg, &init_model).unwrap();

    let cfg = TrainConfig {
        checkpoint_dir: s2_dir.clone(),
        tb_dir: tb_dir.clone(),
        init_weights: Some(s1_dir.join("model_best.bpk")),
        max_steps: Some(6),
        batch_size: 1,
        seq_len: 2,
        image_size: 32,
        lr: 2e-4,
        warmup_steps: 2,
        log_every: 2,
        val_every: 6,
        checkpoint_every: 6,
        tb_image_every: 6,
        keep_last_checkpoints: 2,
        seed: 303,
        grad_accum_steps: 2,
        val_batches: 1,
        w_adv: 0.015,
        w_fm: 0.05,
        gan_start_step: 2,
        gan_ramp_steps: 2,
        disc_lr_ratio: 0.5,
        model_config: model_cfg,
        loss_config: DepixyLossConfig::default().with_w_laplacian(0.12),
        use_synthetic_for_test: true,
        num_workers: 1,
        run_id: "stage2-smoke".to_string(),
        ..TrainConfig::default()
    };

    let outcome = run_training::<CpuAutodiff>(&cfg, &device).expect("Stage 2 CPU smoke");
    assert_eq!(outcome.start_step, 1);
    assert_eq!(outcome.end_step, 6);
    assert!(
        outcome.step_losses.iter().all(|&(_, l)| l.is_finite()),
        "expected all Stage 2 losses finite"
    );

    let tf_files = find_tfevents_files(&tb_dir);
    assert!(!tf_files.is_empty());
    let any_has_gan_tags = tf_files.iter().any(|p| {
        let bytes = fs::read(p).unwrap();
        bytes.windows(12).any(|w| w == b"train/loss_d")
            && bytes.windows(16).any(|w| w == b"train/loss_g_adv")
    });
    assert!(
        any_has_gan_tags,
        "expected train/loss_d and train/loss_g_adv scalar tags in Stage 2 .tfevents"
    );

    let (_loaded, meta) =
        load_model_from_path::<Flex>(&s2_dir.join("model_best.bpk"), None, &device).unwrap();
    assert!(meta.step == 0 || meta.step == 6);

    let _ = fs::remove_dir_all(&root);
}
