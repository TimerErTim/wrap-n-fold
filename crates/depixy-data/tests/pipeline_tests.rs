use depixy_data::DataError;
use depixy_data::augment::{AugmentConfig, augment_clip};
use depixy_data::cache::{
    ClipCacheIndex, compute_scene_bucket, downscale_frames_short_side, parse_clip_scene_meta,
    read_cached_clip, write_cached_clip,
};
use depixy_data::degrade::{
    DegradeConfig, apply_jpeg_roundtrip, block_average_frame, degrade_clip,
};
use depixy_data::discovery::{
    VideoIndex, resolve_dataset_dir, resolve_dataset_dir_with_candidates, series_group_id,
    video_series_key,
};
use depixy_data::loader::{
    ClipBatchData, ClipBatchLoader, DataLoaderConfig, SyntheticClipSource,
    build_fixed_cached_val_batch, build_fixed_cached_val_batches, build_fixed_synthetic_val_batch,
    build_fixed_val_batch,
};
use depixy_data::mosaic_detect::{
    MosaicFilterConfig, analyze_frame_pixelation, detect_mosaic_mask, detect_mosaic_masks_temporal,
    is_clip_clean,
};
use depixy_data::video::{
    RgbFrame, VideoEncodeConfig, VideoFrameReader, VideoFrameWriter, VideoProbeCache,
    decode_clip_native, probe_video, probe_video_with_cache, sample_clip_start_sec,
};
use rand::{SeedableRng, rngs::StdRng};
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("depixy_data_test_{name}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn psnr_unmasked(input: &RgbFrame, target: &RgbFrame, mask: &[f32]) -> f64 {
    let mut mse = 0.0f64;
    let mut count = 0usize;
    for (idx, &m) in mask.iter().enumerate() {
        if m == 0.0 {
            let off = idx * 3;
            for c in 0..3 {
                let d = (f64::from(input.data[off + c]) - f64::from(target.data[off + c])) / 255.0;
                mse += d * d;
                count += 1;
            }
        }
    }
    if count == 0 {
        return 100.0;
    }
    mse /= count as f64;
    if mse <= 1e-12 {
        100.0
    } else {
        10.0 * (1.0 / mse).log10()
    }
}

#[test]
fn test_dataset_discovery_priority_and_scan_split() {
    let root = temp_dir("discovery");
    let explicit_dir = root.join("explicit");
    let env_dir = root.join("env");
    let canon_dir = root.join("canon");
    let fb1_dir = root.join("fb1");
    let missing_dir = root.join("does_not_exist");

    fs::create_dir_all(&explicit_dir).unwrap();
    fs::create_dir_all(&env_dir).unwrap();
    fs::create_dir_all(&canon_dir).unwrap();
    fs::create_dir_all(&fb1_dir).unwrap();

    // 1. Explicit overrides env & candidates
    let res = resolve_dataset_dir_with_candidates(
        Some(&explicit_dir),
        Some(&env_dir),
        &[&canon_dir, &fb1_dir],
    )
    .unwrap();
    assert_eq!(res, explicit_dir);

    // 2. Explicit missing fails hard
    let err = resolve_dataset_dir_with_candidates(
        Some(&missing_dir),
        Some(&env_dir),
        &[&canon_dir, &fb1_dir],
    )
    .unwrap_err();
    assert!(matches!(err, DataError::DatasetNotFound(_)));

    // 3. Env overrides candidates
    let res =
        resolve_dataset_dir_with_candidates(None, Some(&env_dir), &[&canon_dir, &fb1_dir]).unwrap();
    assert_eq!(res, env_dir);

    // 4. Canonical absent falls back to fb1
    let res = resolve_dataset_dir_with_candidates(None, None, &[&missing_dir, &fb1_dir]).unwrap();
    assert_eq!(res, fb1_dir);

    // 5. All missing returns DatasetNotFound
    let err = resolve_dataset_dir_with_candidates(None, None, &[&missing_dir]).unwrap_err();
    assert!(matches!(err, DataError::DatasetNotFound(_)));

    // 6. VideoIndex::scan discovers supported extensions and splits deterministically ~95%/5%
    let scan_dir = root.join("videos");
    fs::create_dir_all(scan_dir.join("HD/SeriesA")).unwrap();
    fs::create_dir_all(scan_dir.join("SD/SeriesB")).unwrap();
    for i in 0..100 {
        let ext = match i % 4 {
            0 => "mp4",
            1 => "MKV",
            2 => "webm",
            _ => "avi",
        };
        let sub = if i % 2 == 0 {
            "HD/SeriesA"
        } else {
            "SD/SeriesB"
        };
        fs::write(
            scan_dir.join(sub).join(format!("ep_{i:03}.{ext}")),
            b"dummy",
        )
        .unwrap();
    }
    fs::write(scan_dir.join("readme.txt"), b"ignore me").unwrap();

    let idx1 = VideoIndex::scan(&scan_dir, 42).unwrap();
    let idx2 = VideoIndex::scan(&scan_dir, 42).unwrap();
    assert_eq!(idx1.total_len(), 100);
    assert_eq!(idx1.train_videos, idx2.train_videos);
    assert_eq!(idx1.val_videos, idx2.val_videos);
    assert!(!idx1.train_videos.is_empty());
    assert!(!idx1.val_videos.is_empty());
    assert_eq!(idx1.train_videos.len() + idx1.val_videos.len(), 100);
    for v in &idx1.val_videos {
        assert!(!idx1.train_videos.contains(v));
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_video_error_handling_on_missing_and_corrupt() {
    let missing = Path::new("/tmp/depixy_definitely_missing_video_12345.mp4");
    assert!(matches!(
        probe_video(missing),
        Err(DataError::ProbeFailed { .. })
    ));
    assert!(matches!(
        decode_clip_native(missing, 0.0, 5),
        Err(DataError::ProbeFailed { .. })
    ));

    let dir = temp_dir("corrupt_vid");
    let corrupt = dir.join("corrupt.mp4");
    fs::write(&corrupt, b"not a valid mp4 stream").unwrap();
    assert!(matches!(
        probe_video(&corrupt),
        Err(DataError::ProbeFailed { .. })
    ));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_real_dataset_discovery_probe_and_decode_when_available() {
    let Ok(dataset_dir) = resolve_dataset_dir(None) else {
        eprintln!("Skipping real dataset test: dataset directory not mounted on host");
        return;
    };

    let index = VideoIndex::scan(&dataset_dir, 42).expect("scan real dataset");
    assert!(
        index.total_len() >= 100,
        "expected >= 100 videos, got {}",
        index.total_len()
    );
    assert!(!index.train_videos.is_empty());
    assert!(!index.val_videos.is_empty());

    // Probe a couple of videos and verify cache reuse
    let cache = VideoProbeCache::new();
    let mut decoded_ok = false;
    let mut rng = StdRng::seed_from_u64(42);

    for path in index.val_videos.iter().take(5) {
        let Ok(meta1) = probe_video_with_cache(path, &cache) else {
            continue;
        };
        let meta2 = probe_video_with_cache(path, &cache).expect("cached probe");
        assert_eq!(meta1.width, meta2.width);
        assert_eq!(meta1.height, meta2.height);
        assert!(meta1.width >= 16 && meta1.height >= 16);

        let clip_dur = 5.0 / meta1.fps.max(1.0);
        let start_sec = sample_clip_start_sec(meta1.duration_sec, clip_dur, &mut rng);
        if meta1.duration_sec > 60.0 {
            assert!(start_sec >= meta1.duration_sec * 0.12 - 1e-3);
            assert!(start_sec <= meta1.duration_sec * 0.88 + 1e-3);
        }

        if let Ok(frames) = decode_clip_native(path, start_sec, 5) {
            assert_eq!(frames.len(), 5);
            for f in &frames {
                assert_eq!(f.width, meta1.width);
                assert_eq!(f.height, meta1.height);
                assert_eq!(
                    f.data.len(),
                    (meta1.width as usize) * (meta1.height as usize) * 3
                );
            }
            decoded_ok = true;
            break;
        }
    }
    assert!(decoded_ok, "expected at least one decodable real video");
    assert!(!cache.is_empty());
}

#[test]
fn test_mosaic_detection_clean_full_frame_and_localized_20_percent() {
    let mut rng = StdRng::seed_from_u64(101);
    let src = SyntheticClipSource::new(320, 240);
    let clean_clip = src.generate_clean_clip(5, &mut rng).unwrap();
    let cfg = MosaicFilterConfig::default();

    // 1. Clean clip passes
    let (clean, clean_info) = is_clip_clean(&clean_clip, &cfg);
    assert!(
        clean,
        "expected synthetic clean clip to pass, got {:?}",
        clean_info
    );

    // 2. Full-frame synthetic mosaic (b = 12) rejected
    let full_mosaic: Vec<RgbFrame> = clean_clip
        .iter()
        .map(|f| RgbFrame::new(f.width, f.height, block_average_frame(f, 12, 3, 5)).unwrap())
        .collect();
    let (is_clean_full, full_info) = is_clip_clean(&full_mosaic, &cfg);
    assert!(
        !is_clean_full && full_info.is_already_pixelated,
        "expected full-frame mosaic to be detected, got {:?}",
        full_info
    );

    // 3. Localized ~20% area mosaic (144x108 out of 320x240 = 20.25% area) rejected
    let localized_mosaic: Vec<RgbFrame> = clean_clip
        .iter()
        .map(|f| {
            let pix = block_average_frame(f, 12, 2, 4);
            let mut out = f.data.clone();
            let w = f.width as usize;
            for y in 60..168 {
                for x in 88..232 {
                    let off = (y * w + x) * 3;
                    out[off] = pix[off];
                    out[off + 1] = pix[off + 1];
                    out[off + 2] = pix[off + 2];
                }
            }
            RgbFrame::new(f.width, f.height, out).unwrap()
        })
        .collect();
    let (is_clean_loc, loc_info) = is_clip_clean(&localized_mosaic, &cfg);
    assert!(
        !is_clean_loc && loc_info.is_already_pixelated,
        "expected localized 20% mosaic to be detected, got {:?}",
        loc_info
    );

    // 4. Localized 20% mosaic AFTER JPEG compression (q = 75) still detected
    let localized_jpeg: Vec<RgbFrame> = localized_mosaic
        .iter()
        .map(|f| apply_jpeg_roundtrip(f, 75).unwrap())
        .collect();
    let (is_clean_loc_jpg, loc_jpg_info) = is_clip_clean(&localized_jpeg, &cfg);
    assert!(
        !is_clean_loc_jpg && loc_jpg_info.is_already_pixelated,
        "expected JPEG-compressed localized mosaic to be detected, got {:?}",
        loc_jpg_info
    );

    // 5. Nearly solid dark frame rejected
    let solid = RgbFrame::blank(128, 128);
    let solid_analysis = analyze_frame_pixelation(&solid);
    assert!(solid_analysis.is_already_pixelated);

    // 6. Static title card (identical frames) rejected when motion filter enabled
    let static_clip = vec![clean_clip[0].clone(); 5];
    let (is_clean_static, static_info) = is_clip_clean(&static_clip, &cfg);
    assert!(!is_clean_static && static_info.is_already_pixelated);
}

#[test]
fn test_real_dataset_mosaic_calibration_sample() {
    let Ok(dataset_dir) = resolve_dataset_dir(None) else {
        return;
    };
    let index = VideoIndex::scan(&dataset_dir, 42).unwrap();
    let cfg = MosaicFilterConfig::default();
    let mut rng = StdRng::seed_from_u64(777);

    let mut clean_count = 0usize;
    let mut rejected_count = 0usize;
    let mut synth_on_real_detected = 0usize;
    let mut synth_on_real_total = 0usize;

    let step = (index.train_videos.len() / 16).max(1);
    for path in index.train_videos.iter().step_by(step).take(16) {
        let Ok(meta) = probe_video(path) else {
            continue;
        };
        let clip_dur = 5.0 / meta.fps.max(1.0);
        let start_sec = sample_clip_start_sec(meta.duration_sec, clip_dur, &mut rng);
        let Ok(frames) = decode_clip_native(path, start_sec, 5) else {
            continue;
        };
        let (clean, info) = is_clip_clean(&frames, &cfg);
        eprintln!(
            "[calibration] {:?} ({}x{}) -> clean={} score={:.2} plateau={:.3} std={:.3} mad={:?} reason={:?}",
            path.file_name().unwrap_or_default(),
            meta.width,
            meta.height,
            clean,
            info.blockiness_score,
            info.plateau_fraction,
            info.global_std,
            info.inter_frame_mad,
            info.reason
        );
        if clean {
            clean_count += 1;
            // Verify synthetic localized 20% mosaic overlaid on real clean anime frames is caught!
            let w = frames[0].width as usize;
            let h = frames[0].height as usize;
            let rw = ((w as f32) * 0.45) as usize;
            let rh = ((h as f32) * 0.45) as usize;
            let x0 = (w - rw) / 2;
            let y0 = (h - rh) / 2;
            let mosaiced: Vec<RgbFrame> = frames
                .iter()
                .map(|f| {
                    let pix = block_average_frame(f, 12, 0, 0);
                    let mut out = f.data.clone();
                    for y in y0..(y0 + rh) {
                        for x in x0..(x0 + rw) {
                            let off = (y * w + x) * 3;
                            out[off] = pix[off];
                            out[off + 1] = pix[off + 1];
                            out[off + 2] = pix[off + 2];
                        }
                    }
                    let combined = RgbFrame::new(f.width, f.height, out).unwrap();
                    apply_jpeg_roundtrip(&combined, 80).unwrap()
                })
                .collect();
            synth_on_real_total += 1;
            let (m_clean, m_info) = is_clip_clean(&mosaiced, &cfg);
            if !m_clean {
                synth_on_real_detected += 1;
            } else {
                eprintln!(
                    "[calibration] MISSED localized mosaic on real frame: {:?}",
                    m_info
                );
            }
        } else {
            rejected_count += 1;
        }
    }

    eprintln!(
        "[calibration] summary: clean={clean_count} rejected={rejected_count} synth_on_real={synth_on_real_detected}/{synth_on_real_total}"
    );
    assert!(clean_count > 0, "expected at least some clean real clips");
    assert_eq!(
        synth_on_real_detected, synth_on_real_total,
        "all real clips with localized mosaic must be detected"
    );
}

#[test]
fn test_temporally_stable_pixelation_and_unmasked_preservation() {
    let mut rng = StdRng::seed_from_u64(2026);
    let src = SyntheticClipSource::new(256, 256);
    let clean_clip = src.generate_clean_clip(5, &mut rng).unwrap();

    let cfg = DegradeConfig {
        block_size_range: [8, 24],
        num_regions_range: [1, 1],
        region_frac_range: [0.22, 0.38],
        max_drift_px_per_frame: 6.0,
        jpeg_prob: 0.0, // disable JPEG to test exact unmasked preservation
        jpeg_quality_range: [62, 92],
        feather_px: 0.0,
    };

    let degraded = degrade_clip(&clean_clip, &cfg, &mut rng).unwrap();
    assert!(degraded.block_size >= 8 && degraded.block_size <= 24);
    assert!(degraded.jpeg_quality.is_none());
    assert_eq!(degraded.inputs.len(), 5);
    assert_eq!(degraded.targets.len(), 5);
    assert_eq!(degraded.masks.len(), 5);

    // Check smooth box drift across consecutive frames
    for t in 0..4 {
        let b0 = degraded.primary_boxes[t];
        let b1 = degraded.primary_boxes[t + 1];
        assert!(
            (b1[0] - b0[0]).abs() <= cfg.max_drift_px_per_frame + 1e-3,
            "cx jump too large: {} -> {}",
            b0[0],
            b1[0]
        );
        assert!(
            (b1[1] - b0[1]).abs() <= cfg.max_drift_px_per_frame + 1e-3,
            "cy jump too large: {} -> {}",
            b0[1],
            b1[1]
        );
    }

    // Check unmasked pixels are bit-exact and masked pixels differ
    for t in 0..5 {
        let mut unmasked_diff = 0u64;
        let mut masked_diff = 0u64;
        let mut masked_count = 0usize;
        for (idx, &m) in degraded.masks[t].iter().enumerate() {
            let off = idx * 3;
            for c in 0..3 {
                let d = u64::from(
                    degraded.inputs[t].data[off + c].abs_diff(degraded.targets[t].data[off + c]),
                );
                if m == 0.0 {
                    unmasked_diff += d;
                } else if m == 1.0 {
                    masked_diff += d;
                    masked_count += 1;
                }
            }
        }
        assert_eq!(unmasked_diff, 0, "unmasked pixels changed at frame {t}");
        assert!(masked_count > 100 && masked_diff > 0);
    }
}

#[test]
fn test_jpeg_artifact_simulation_quality_delta() {
    let mut rng = StdRng::seed_from_u64(303);
    let src = SyntheticClipSource::new(256, 256);
    let clean_clip = src.generate_clean_clip(3, &mut rng).unwrap();

    assert_eq!(DegradeConfig::default().jpeg_quality_range, [62, 92]);

    let cfg_low = DegradeConfig {
        jpeg_prob: 1.0,
        jpeg_quality_range: [55, 55],
        ..DegradeConfig::default()
    };
    let cfg_high = DegradeConfig {
        jpeg_prob: 1.0,
        jpeg_quality_range: [92, 92],
        ..DegradeConfig::default()
    };

    let mut rng_low = StdRng::seed_from_u64(999);
    let mut rng_high = StdRng::seed_from_u64(999);
    let deg_low = degrade_clip(&clean_clip, &cfg_low, &mut rng_low).unwrap();
    let deg_high = degrade_clip(&clean_clip, &cfg_high, &mut rng_high).unwrap();

    assert_eq!(deg_low.jpeg_quality, Some(55));
    assert_eq!(deg_high.jpeg_quality, Some(92));

    let psnr_low = psnr_unmasked(&deg_low.inputs[0], &deg_low.targets[0], &deg_low.masks[0]);
    let psnr_high = psnr_unmasked(
        &deg_high.inputs[0],
        &deg_high.targets[0],
        &deg_high.masks[0],
    );
    assert!(
        psnr_high > psnr_low + 2.0,
        "expected q=92 PSNR ({psnr_high:.2} dB) > q=55 PSNR ({psnr_low:.2} dB)"
    );
    assert!(
        psnr_low >= 33.0,
        "expected q=55 unmasked PSNR >= 33 dB, got {psnr_low:.2} dB"
    );
}

#[test]
fn test_clip_consistent_augmentations() {
    let mut rng = StdRng::seed_from_u64(404);
    let src = SyntheticClipSource::new(320, 240);
    let clean_clip = src.generate_clean_clip(5, &mut rng).unwrap();
    // Duplicate frame 0 across T=5 frames to prove identical transformation across all T frames
    let identical_clip = vec![clean_clip[0].clone(); 5];

    let cfg = AugmentConfig {
        target_width: 128,
        target_height: 128,
        crop_scale_range: [0.75, 0.9],
        hflip_prob: 1.0,
        brightness_delta: 0.08,
        contrast_range: [0.90, 1.12],
        saturation_range: [0.88, 1.15],
        gamma_range: [0.92, 1.08],
        filter_prob: 1.0,
    };

    let aug = augment_clip(&identical_clip, &cfg, &mut rng).unwrap();
    assert_eq!(aug.len(), 5);
    for t in 0..5 {
        assert_eq!(aug[t].width, 128);
        assert_eq!(aug[t].height, 128);
        assert_eq!(
            aug[t].data, aug[0].data,
            "frame {t} diverged from frame 0 under clip-consistent augmentation"
        );
    }

    // Verify horizontal flip actually flips left-to-right deterministically
    let mut asym_data = vec![0u8; 64 * 64 * 3];
    for y in 0..64 {
        for x in 0..32 {
            let off = (y * 64 + x) * 3;
            asym_data[off] = 240;
        }
    }
    let asym = vec![RgbFrame::new(64, 64, asym_data).unwrap(); 2];
    let flip_cfg = AugmentConfig {
        target_width: 64,
        target_height: 64,
        crop_scale_range: [1.0, 1.0],
        hflip_prob: 1.0,
        brightness_delta: 0.0,
        contrast_range: [1.0, 1.0],
        saturation_range: [1.0, 1.0],
        gamma_range: [1.0, 1.0],
        filter_prob: 0.0,
    };
    let flipped = augment_clip(&asym, &flip_cfg, &mut rng).unwrap();
    // Left half should now be 0, right half should be 240
    assert_eq!(flipped[0].data[(10 * 64 + 10) * 3], 0);
    assert_eq!(flipped[0].data[(10 * 64 + 54) * 3], 240);
}

#[test]
fn test_batch_loader_shapes_normalization_and_deterministic_val() {
    let cfg = DataLoaderConfig {
        batch_size: 2,
        seq_len: 5,
        height: 128,
        width: 128,
        num_workers: 2,
        prefetch_capacity: 4,
        max_attempts_per_item: 16,
        seed: 42,
        ..DataLoaderConfig::default()
    };

    let loader = ClipBatchLoader::new_synthetic(cfg.clone()).unwrap();
    let batch: ClipBatchData = loader.next_batch().unwrap();
    assert_eq!(batch.batch_size, 2);
    assert_eq!(batch.seq_len, 5);
    assert_eq!(batch.height, 128);
    assert_eq!(batch.width, 128);
    assert_eq!(batch.inputs.len(), 2 * 5 * 3 * 128 * 128);
    assert_eq!(batch.targets.len(), 2 * 5 * 3 * 128 * 128);
    assert_eq!(batch.masks.len(), 2 * 5 * 128 * 128);

    for &v in batch
        .inputs
        .iter()
        .chain(batch.targets.iter())
        .chain(batch.masks.iter())
    {
        assert!(v.is_finite() && (0.0..=1.0).contains(&v));
    }

    // Deterministic fixed synthetic val batch
    let val1 = build_fixed_synthetic_val_batch(&cfg, 99).unwrap();
    let val2 = build_fixed_synthetic_val_batch(&cfg, 99).unwrap();
    assert_eq!(val1.inputs, val2.inputs);
    assert_eq!(val1.targets, val2.targets);
    assert_eq!(val1.masks, val2.masks);
}

#[test]
fn test_real_batch_loader_and_fixed_val_batch_when_available() {
    let Ok(dataset_dir) = resolve_dataset_dir(None) else {
        return;
    };
    let index = VideoIndex::scan(&dataset_dir, 42).unwrap();
    let cfg = DataLoaderConfig {
        batch_size: 2,
        seq_len: 5,
        height: 128,
        width: 128,
        num_workers: 2,
        prefetch_capacity: 2,
        max_attempts_per_item: 16,
        seed: 42,
        ..DataLoaderConfig::default()
    };

    let val_batch = build_fixed_val_batch(&index, &cfg, 123).expect("fixed val batch");
    assert_eq!(val_batch.inputs.len(), 2 * 5 * 3 * 128 * 128);

    let loader = ClipBatchLoader::new(index.train_videos.clone(), cfg).unwrap();
    let train_batch = loader.next_batch().expect("real train batch");
    assert_eq!(train_batch.inputs.len(), 2 * 5 * 3 * 128 * 128);
    assert_eq!(train_batch.masks.len(), 2 * 5 * 128 * 128);
}

#[test]
fn test_dpxc_clip_cache_roundtrip_and_cached_loader() {
    let root = temp_dir("dpxc_cache");
    let train_dir = root.join("train");
    let val_dir = root.join("val");
    fs::create_dir_all(&train_dir).unwrap();
    fs::create_dir_all(&val_dir).unwrap();

    let mut rng = StdRng::seed_from_u64(515);
    let src = SyntheticClipSource::new(320, 240);
    let clip0 = src.generate_clean_clip(5, &mut rng).unwrap();
    let clip1 = src.generate_clean_clip(5, &mut rng).unwrap();

    let scaled0 = downscale_frames_short_side(&clip0, 160).unwrap();
    assert_eq!(scaled0[0].height, 160);
    assert_eq!(scaled0[0].width, 213);

    let p0 = train_dir.join("clip_000000.dpxc");
    let p1 = val_dir.join("clip_000000.dpxc");
    write_cached_clip(&p0, &scaled0).unwrap();
    write_cached_clip(&p1, &clip1).unwrap();

    let decoded0 = read_cached_clip(&p0).unwrap();
    assert_eq!(decoded0, scaled0);

    let cache_idx = ClipCacheIndex::scan(&root).unwrap();
    assert_eq!(cache_idx.train_clips, vec![p0]);
    assert_eq!(cache_idx.val_clips, vec![p1]);

    let cfg = DataLoaderConfig {
        batch_size: 2,
        seq_len: 4,
        height: 128,
        width: 128,
        num_workers: 2,
        prefetch_capacity: 2,
        seed: 77,
        ..DataLoaderConfig::default()
    };

    let val1 = build_fixed_cached_val_batch(&cache_idx.val_clips, &cfg, 111).unwrap();
    let val2 = build_fixed_cached_val_batch(&cache_idx.val_clips, &cfg, 111).unwrap();
    assert_eq!(val1.inputs, val2.inputs);
    assert_eq!(val1.targets, val2.targets);
    assert_eq!(val1.masks, val2.masks);
    assert_eq!(val1.inputs.len(), 2 * 4 * 3 * 128 * 128);

    let loader = ClipBatchLoader::new_cached(cache_idx.train_clips, cfg).unwrap();
    let batch = loader.next_batch().unwrap();
    assert_eq!(batch.inputs.len(), 2 * 4 * 3 * 128 * 128);
    assert_eq!(batch.masks.len(), 2 * 4 * 128 * 128);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_series_stratification_scene_meta_and_diverse_batch_selection() {
    // 1. video_series_key normalizes parent folders and ignores generic HD/SD buckets
    assert_eq!(
        video_series_key(Path::new("/data/HD/ShowAlpha/ep1.mp4")),
        "showalpha"
    );
    assert_eq!(
        video_series_key(Path::new("/data/SD/ShowAlpha/ep1_ov.mp4")),
        "showalpha"
    );
    assert_eq!(
        video_series_key(Path::new("/data/HD/Standalone_Clip.mp4")),
        "standalone_clip"
    );
    assert_eq!(
        series_group_id(Path::new("/data/HD/ShowAlpha/ep1.mp4")),
        series_group_id(Path::new("/data/SD/ShowAlpha/ep2.mp4"))
    );

    // 2. When >= 20 series exist, train and val never share a series
    let root = temp_dir("series_strat");
    for s in 0..30 {
        let dir = root.join(format!("HD/Series_{s:02}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("ep1.mp4"), b"a").unwrap();
        fs::write(dir.join("ep2.mp4"), b"b").unwrap();
    }
    let idx = VideoIndex::scan(&root, 42).unwrap();
    assert!(!idx.train_videos.is_empty());
    assert!(!idx.val_videos.is_empty());
    let train_keys: std::collections::HashSet<String> = idx
        .train_videos
        .iter()
        .map(|p| video_series_key(p))
        .collect();
    for vp in &idx.val_videos {
        assert!(
            !train_keys.contains(&video_series_key(vp)),
            "validation series leaked into train: {}",
            vp.display()
        );
    }

    // 3. compute_scene_bucket distinguishes dark neutral vs bright warm frames
    let dark = RgbFrame::new(16, 16, vec![25u8; 16 * 16 * 3]).unwrap();
    let bright_warm = RgbFrame::new(
        16,
        16,
        (0..16 * 16).flat_map(|_| [235u8, 120u8, 110u8]).collect(),
    )
    .unwrap();
    let b_dark = compute_scene_bucket(&dark);
    let b_warm = compute_scene_bucket(&bright_warm);
    assert_ne!(b_dark, b_warm);
    assert_eq!(b_dark & 0x03, 0);
    assert_eq!(b_warm & 0x03, 1);

    // 4. parse_clip_scene_meta & diverse cached batching / multi-batch validation
    assert_eq!(
        parse_clip_scene_meta(Path::new("clip_000123_gdeadbeef_b0b.dpxc")),
        Some((0xdead_beef, 0x0b))
    );
    assert_eq!(parse_clip_scene_meta(Path::new("clip_000000.dpxc")), None);

    let cache_root = root.join("cache");
    let train_dir = cache_root.join("train");
    let val_dir = cache_root.join("val");
    fs::create_dir_all(&train_dir).unwrap();
    fs::create_dir_all(&val_dir).unwrap();

    // Create 8 distinct series/bucket cached clips with unique pixel intensities
    let mut train_paths = Vec::new();
    for i in 0..8usize {
        let mut frames = Vec::new();
        for f in 0..4usize {
            let val = ((i * 25 + f * 3) as u8).saturating_add(10);
            frames.push(RgbFrame::new(64, 64, vec![val; 64 * 64 * 3]).unwrap());
        }
        let p = train_dir.join(format!("clip_{i:06}_g{:08x}_b{:02x}.dpxc", i + 100, i % 16));
        write_cached_clip(&p, &frames).unwrap();
        train_paths.push(p);
    }
    let val_paths: Vec<std::path::PathBuf> = (0..6usize)
        .map(|i| {
            let mut frames = Vec::new();
            for f in 0..4usize {
                let val = ((i * 30 + f * 2) as u8).saturating_add(20);
                frames.push(RgbFrame::new(64, 64, vec![val; 64 * 64 * 3]).unwrap());
            }
            let p = val_dir.join(format!(
                "clip_{i:06}_g{:08x}_b{:02x}.dpxc",
                i + 900,
                (i * 3) % 16
            ));
            write_cached_clip(&p, &frames).unwrap();
            p
        })
        .collect();

    let mut cfg = DataLoaderConfig {
        batch_size: 4,
        seq_len: 4,
        height: 48,
        width: 48,
        num_workers: 1,
        prefetch_capacity: 2,
        seed: 55,
        ..DataLoaderConfig::default()
    };
    cfg.augment = AugmentConfig::val_deterministic(48, 48);

    // Every sample inside a batch must come from a distinct clip/scene (distinct mean values)
    let loader = ClipBatchLoader::new_cached(train_paths, cfg.clone()).unwrap();
    let b = loader.next_batch().unwrap();
    let per_item = b.seq_len * 3 * b.height * b.width;
    let means: Vec<f32> = (0..4)
        .map(|bi| {
            let slice = &b.targets[bi * per_item..(bi + 1) * per_item];
            slice.iter().sum::<f32>() / (slice.len() as f32)
        })
        .collect();
    for i in 0..means.len() {
        for j in (i + 1)..means.len() {
            assert!(
                (means[i] - means[j]).abs() > 0.02,
                "expected distinct scenes inside batch, got means={means:?}"
            );
        }
    }

    // Deterministic multi-batch validation
    let vb1 = build_fixed_cached_val_batches(&val_paths, &cfg, 2, 123).unwrap();
    let vb2 = build_fixed_cached_val_batches(&val_paths, &cfg, 2, 123).unwrap();
    assert_eq!(vb1.len(), 2);
    assert_eq!(vb1[0].targets, vb2[0].targets);
    assert_eq!(vb1[1].targets, vb2[1].targets);
    assert_ne!(vb1[0].targets, vb1[1].targets);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_detect_mosaic_mask_localizes_pixelated_region_and_ignores_clean() {
    let mut rng = StdRng::seed_from_u64(808);
    let src = SyntheticClipSource::new(256, 256);
    let clean_clip = src.generate_clean_clip(3, &mut rng).unwrap();
    let cfg = MosaicFilterConfig::default();

    // Clean frames must yield all-zero mask so inference skips GPU work completely
    let clean_masks = detect_mosaic_masks_temporal(&clean_clip, &cfg, 8);
    assert_eq!(clean_masks.len(), 3);
    for m in &clean_masks {
        assert!(
            m.iter().all(|&v| v == 0.0),
            "expected all-zero mask on clean anime clip"
        );
    }

    // Apply synthetic 12x12 mosaic over a contrasting central region across clip frames
    let mut deg_frames = clean_clip.clone();
    let (w, h) = (256usize, 256usize);
    for frame in &mut deg_frames {
        let block_rgb = block_average_frame(frame, 12, 0, 0);
        let mut out = frame.data.clone();
        for y in 64..192 {
            for x in 64..192 {
                let off = (y * w + x) * 3;
                out[off..off + 3].copy_from_slice(&block_rgb[off..off + 3]);
            }
        }
        *frame = RgbFrame::new(w as u32, h as u32, out).unwrap();
    }

    let deg_masks = detect_mosaic_masks_temporal(&deg_frames, &cfg, 4);
    let mask = detect_mosaic_mask(&deg_frames[1], &cfg, 4);
    assert_eq!(mask.len(), w * h);
    assert_eq!(deg_masks.len(), 3);

    let mut gt_total = 0usize;
    let mut gt_hit = 0usize;
    let mut out_total = 0usize;
    let mut out_fp = 0usize;
    for y in 0..h {
        for x in 0..w {
            let in_gt = (64..192).contains(&x) && (64..192).contains(&y);
            let in_pad_margin = (52..204).contains(&x) && (52..204).contains(&y);
            let mv = mask[y * w + x];
            if in_gt {
                gt_total += 1;
                if mv >= 0.5 {
                    gt_hit += 1;
                }
            } else if !in_pad_margin {
                out_total += 1;
                if mv > 0.1 {
                    out_fp += 1;
                }
            }
        }
    }
    let recall = (gt_hit as f64) / (gt_total as f64);
    let fp_rate = (out_fp as f64) / (out_total as f64);
    assert!(
        recall >= 0.70,
        "expected localized mosaic recall >= 0.70, got {recall:.3}"
    );
    assert!(
        fp_rate <= 0.15,
        "expected false-positive rate outside mosaic <= 0.15, got {fp_rate:.3}"
    );
}

#[test]
fn test_video_writer_and_reader_streaming_roundtrip() {
    let root = temp_dir("stream_rw");
    let out_path = root.join("roundtrip.mp4");
    let (w, h, n) = (128u32, 96u32, 6usize);

    let mut src_frames = Vec::with_capacity(n);
    for t in 0..n {
        let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
        for y in 0..(h as usize) {
            for x in 0..(w as usize) {
                let off = (y * (w as usize) + x) * 3;
                data[off] = ((x * 2 + t * 20) % 255) as u8;
                data[off + 1] = ((y * 2 + t * 10) % 255) as u8;
                data[off + 2] = (((x + y) + t * 15) % 255) as u8;
            }
        }
        src_frames.push(RgbFrame::new(w, h, data).unwrap());
    }

    let enc_cfg = VideoEncodeConfig {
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
    let mut writer = VideoFrameWriter::create(&out_path, &enc_cfg).unwrap();
    for frame in &src_frames {
        writer.write_frame(frame).unwrap();
    }
    writer.finish().unwrap();
    assert!(out_path.is_file());

    let mut reader = VideoFrameReader::open(&out_path).unwrap();
    assert_eq!(reader.meta().width, w);
    assert_eq!(reader.meta().height, h);
    let mut decoded = Vec::new();
    while let Some(frame) = reader.read_frame().unwrap() {
        decoded.push(frame);
    }
    reader.finish().unwrap();
    assert_eq!(decoded.len(), n);

    let empty_mask = vec![0.0f32; (w as usize) * (h as usize)];
    let psnr = psnr_unmasked(&decoded[3], &src_frames[3], &empty_mask);
    assert!(
        psnr >= 28.0,
        "expected streaming roundtrip PSNR >= 28 dB, got {psnr:.2} dB"
    );

    let _ = fs::remove_dir_all(&root);
}
