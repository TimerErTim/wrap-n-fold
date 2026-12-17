use crate::DataError;
use crate::discovery::{VideoIndex, series_group_id};
use crate::mosaic_detect::{MosaicFilterConfig, is_clip_clean};
use crate::video::{RgbFrame, decode_clip_native, probe_video, sample_clip_start_sec};
use image::RgbImage;
use image::imageops::{FilterType, resize};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

const CACHE_MAGIC: &[u8; 4] = b"DPXC";
const CACHE_VERSION: u8 = 1;
const HEADER_LEN: usize = 15;

#[derive(Debug, Clone)]
pub struct ClipCacheIndex {
    pub root: PathBuf,
    pub train_clips: Vec<PathBuf>,
    pub val_clips: Vec<PathBuf>,
}

impl ClipCacheIndex {
    pub fn scan(root: &Path) -> Result<Self, DataError> {
        if !root.is_dir() {
            return Err(DataError::DatasetNotFound(format!(
                "clip cache directory '{}' does not exist or is not a directory",
                root.display()
            )));
        }

        let train_clips = collect_dpxc_files(&root.join("train"))?;
        let val_clips = collect_dpxc_files(&root.join("val"))?;

        if train_clips.is_empty() {
            return Err(DataError::InvalidConfig(format!(
                "clip cache '{}' has no .dpxc clips in train/",
                root.display()
            )));
        }

        Ok(Self {
            root: root.to_path_buf(),
            train_clips,
            val_clips,
        })
    }
}

fn collect_dpxc_files(dir: &Path) -> Result<Vec<PathBuf>, DataError> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut files: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("dpxc"))
        })
        .collect();
    files.sort();
    Ok(files)
}

/// Atomically serialize a clip of uniform-dimension RGB frames to `.dpxc`.
pub fn write_cached_clip(path: &Path, frames: &[RgbFrame]) -> Result<(), DataError> {
    if frames.is_empty() || frames.len() > usize::from(u16::MAX) {
        return Err(DataError::InvalidConfig(format!(
            "cached clip seq_len {} out of valid range 1..={}",
            frames.len(),
            u16::MAX
        )));
    }
    let w = frames[0].width;
    let h = frames[0].height;
    let frame_bytes = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| DataError::InvalidConfig("cached frame dimensions overflow".to_string()))?;
    if w == 0
        || h == 0
        || frames
            .iter()
            .any(|f| f.width != w || f.height != h || f.data.len() != frame_bytes)
    {
        return Err(DataError::InvalidConfig(
            "all frames in cached clip must share identical non-zero dimensions".to_string(),
        ));
    }

    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("clip.dpxc");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{}", std::process::id(), nanos));

    let write_res = (|| -> Result<(), DataError> {
        let mut f = File::create(&tmp_path)?;
        let mut header = [0u8; HEADER_LEN];
        header[0..4].copy_from_slice(CACHE_MAGIC);
        header[4] = CACHE_VERSION;
        header[5..7].copy_from_slice(&(frames.len() as u16).to_le_bytes());
        header[7..11].copy_from_slice(&w.to_le_bytes());
        header[11..15].copy_from_slice(&h.to_le_bytes());
        f.write_all(&header)?;
        for frame in frames {
            f.write_all(&frame.data)?;
        }
        f.flush()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(DataError::Io(err));
    }

    Ok(())
}

/// Deserialize a `.dpxc` cached clip into `Vec<RgbFrame>`.
pub fn read_cached_clip(path: &Path) -> Result<Vec<RgbFrame>, DataError> {
    let mut f = File::open(path)?;
    let mut header = [0u8; HEADER_LEN];
    f.read_exact(&mut header)?;

    if &header[0..4] != CACHE_MAGIC {
        return Err(DataError::InvalidConfig(format!(
            "invalid DPXC magic in '{}'",
            path.display()
        )));
    }
    if header[4] != CACHE_VERSION {
        return Err(DataError::InvalidConfig(format!(
            "unsupported DPXC version {} in '{}'",
            header[4],
            path.display()
        )));
    }

    let seq_len = u16::from_le_bytes([header[5], header[6]]) as usize;
    let width = u32::from_le_bytes([header[7], header[8], header[9], header[10]]);
    let height = u32::from_le_bytes([header[11], header[12], header[13], header[14]]);
    if seq_len == 0 || width == 0 || height == 0 {
        return Err(DataError::InvalidConfig(format!(
            "invalid DPXC header dimensions {}x{}x{} in '{}'",
            seq_len,
            width,
            height,
            path.display()
        )));
    }

    let frame_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| DataError::InvalidConfig("DPXC frame size overflow".to_string()))?;

    let mut frames = Vec::with_capacity(seq_len);
    for _ in 0..seq_len {
        let mut buf = vec![0u8; frame_bytes];
        f.read_exact(&mut buf)?;
        frames.push(RgbFrame {
            width,
            height,
            data: buf,
        });
    }

    Ok(frames)
}

/// Compute a compact 4-bit scene bucket (`0..16`) combining 2-bit luma quartile and
/// 2-bit dominant chroma class (`0=neutral, 1=warm/red, 2=green/yellow, 3=cool/blue`).
pub fn compute_scene_bucket(frame: &RgbFrame) -> u8 {
    let total_px = (frame.width as usize).saturating_mul(frame.height as usize);
    if total_px == 0 || frame.data.len() < total_px * 3 {
        return 0;
    }

    let step = (total_px / 512).max(1);
    let mut sum_y = 0.0f64;
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut count = 0usize;

    let mut idx = 0usize;
    while idx < total_px {
        let off = idx * 3;
        let r = f64::from(frame.data[off]) / 255.0;
        let g = f64::from(frame.data[off + 1]) / 255.0;
        let b = f64::from(frame.data[off + 2]) / 255.0;
        sum_y += 0.299 * r + 0.587 * g + 0.114 * b;
        sum_r += r;
        sum_g += g;
        sum_b += b;
        count += 1;
        idx += step;
    }

    let nf = (count.max(1)) as f64;
    let mean_y = sum_y / nf;
    let mr = sum_r / nf;
    let mg = sum_g / nf;
    let mb = sum_b / nf;

    let luma_q: u8 = if mean_y < 0.25 {
        0
    } else if mean_y < 0.45 {
        1
    } else if mean_y < 0.65 {
        2
    } else {
        3
    };

    let c_max = mr.max(mg).max(mb);
    let c_min = mr.min(mg).min(mb);
    let color_cls: u8 = if (c_max - c_min) < 0.05 {
        0
    } else if mr >= mg && mr >= mb {
        1
    } else if mg >= mr && mg >= mb {
        2
    } else {
        3
    };

    (luma_q << 2) | color_cls
}

/// Parse `(series_id, scene_bucket)` encoded in `.dpxc` filenames (`clip_{slot}_g{series}_b{bucket}.dpxc`).
pub fn parse_clip_scene_meta(path: &Path) -> Option<(u32, u8)> {
    let stem = path.file_stem()?.to_str()?;
    let parts: Vec<&str> = stem.split('_').collect();
    if parts.len() < 3 {
        return None;
    }
    let g_part = parts[parts.len() - 2].strip_prefix('g')?;
    let b_part = parts[parts.len() - 1].strip_prefix('b')?;
    if g_part.len() != 8 || b_part.len() != 2 {
        return None;
    }
    let series_id = u32::from_str_radix(g_part, 16).ok()?;
    let scene_bucket = u8::from_str_radix(b_part, 16).ok()?;
    Some((series_id, scene_bucket & 0x0f))
}

fn shuffle_slice<T>(slice: &mut [T], rng: &mut StdRng) {
    for i in (1..slice.len()).rev() {
        let j = rng.random_range(0..=i);
        slice.swap(i, j);
    }
}

fn sample_clip_start_in_bin(
    duration_sec: f64,
    clip_dur: f64,
    temporal_bin: usize,
    rng: &mut StdRng,
) -> f64 {
    if !duration_sec.is_finite() || duration_sec <= clip_dur + 0.1 {
        return 0.0;
    }
    if duration_sec <= 30.0 {
        return sample_clip_start_sec(duration_sec, clip_dur, rng);
    }
    let lo_frac = 0.08 + 0.20 * ((temporal_bin % 4) as f64);
    let hi_frac = (lo_frac + 0.20).min(0.88);
    let max_start = (duration_sec - clip_dur).max(0.0);
    let lo = (duration_sec * lo_frac).min(max_start);
    let hi = (duration_sec * hi_frac).min(max_start);
    if hi > lo + 1e-3 {
        rng.random_range(lo..=hi)
    } else {
        lo
    }
}

/// Downscale frames preserving aspect ratio so the shortest side does not exceed `target_short_side`.
pub fn downscale_frames_short_side(
    frames: &[RgbFrame],
    target_short_side: u32,
) -> Result<Vec<RgbFrame>, DataError> {
    if frames.is_empty() || target_short_side == 0 {
        return Ok(frames.to_vec());
    }

    let src_w = frames[0].width;
    let src_h = frames[0].height;
    let min_side = src_w.min(src_h);
    if min_side <= target_short_side {
        return Ok(frames.to_vec());
    }

    let scale = f64::from(target_short_side) / f64::from(min_side);
    let dst_w = ((f64::from(src_w) * scale).round() as u32).max(2);
    let dst_h = ((f64::from(src_h) * scale).round() as u32).max(2);

    let mut out = Vec::with_capacity(frames.len());
    for frame in frames {
        let img = RgbImage::from_raw(frame.width, frame.height, frame.data.clone())
            .ok_or_else(|| DataError::Image("invalid RgbFrame buffer during resize".to_string()))?;
        let resized = resize(&img, dst_w, dst_h, FilterType::Triangle);
        out.push(RgbFrame::new(dst_w, dst_h, resized.into_raw())?);
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct CacheBuildStats {
    pub out_dir: PathBuf,
    pub train_written: usize,
    pub val_written: usize,
    pub attempts: usize,
    pub rejected_mosaic_or_static: usize,
    pub decode_errors: usize,
}

/// Sample clean native-resolution clips from `index`, verify `is_clip_clean` before resizing,
/// downscale shortest side to `max_side`, and write `.dpxc` shards to `<out_dir>/{train,val}/`.
#[allow(clippy::too_many_arguments)]
pub fn build_clip_cache(
    index: &VideoIndex,
    out_dir: &Path,
    num_train: usize,
    num_val: usize,
    seq_len: usize,
    max_side: u32,
    num_workers: usize,
    seed: u64,
    mosaic_cfg: &MosaicFilterConfig,
) -> Result<CacheBuildStats, DataError> {
    if seq_len == 0 || max_side == 0 {
        return Err(DataError::InvalidConfig(
            "seq_len and max_side must be > 0 for clip cache".to_string(),
        ));
    }

    let train_dir = out_dir.join("train");
    let val_dir = out_dir.join("val");
    fs::create_dir_all(&train_dir)?;
    fs::create_dir_all(&val_dir)?;

    let mut total_attempts = 0usize;
    let mut total_rejected = 0usize;
    let mut total_decode_errors = 0usize;

    let train_written = fill_cache_split(
        "train",
        &index.train_videos,
        &train_dir,
        num_train,
        seq_len,
        max_side,
        num_workers,
        seed,
        mosaic_cfg,
        &mut total_attempts,
        &mut total_rejected,
        &mut total_decode_errors,
    )?;

    let val_pool = if !index.val_videos.is_empty() {
        &index.val_videos
    } else {
        &index.train_videos
    };
    let val_written = fill_cache_split(
        "val",
        val_pool,
        &val_dir,
        num_val,
        seq_len,
        max_side,
        num_workers,
        seed ^ 0x5641_4c01,
        mosaic_cfg,
        &mut total_attempts,
        &mut total_rejected,
        &mut total_decode_errors,
    )?;

    Ok(CacheBuildStats {
        out_dir: out_dir.to_path_buf(),
        train_written,
        val_written,
        attempts: total_attempts,
        rejected_mosaic_or_static: total_rejected,
        decode_errors: total_decode_errors,
    })
}

#[allow(clippy::too_many_arguments)]
fn fill_cache_split(
    split_name: &str,
    videos: &[PathBuf],
    split_dir: &Path,
    target_count: usize,
    seq_len: usize,
    max_side: u32,
    num_workers: usize,
    seed: u64,
    mosaic_cfg: &MosaicFilterConfig,
    out_attempts: &mut usize,
    out_rejected: &mut usize,
    out_decode_errors: &mut usize,
) -> Result<usize, DataError> {
    if target_count == 0 {
        return Ok(0);
    }
    if videos.is_empty() {
        return Err(DataError::InvalidConfig(
            "cannot build clip cache from empty video list".to_string(),
        ));
    }

    let existing = collect_dpxc_files(split_dir)?.len();
    if existing >= target_count {
        return Ok(existing);
    }

    // Group episodes by anime series and shuffle series order + episodes within each series
    // so round-robin passes sample every distinct series across fragmented temporal quartiles.
    let mut series_map: BTreeMap<u32, Vec<PathBuf>> = BTreeMap::new();
    for path in videos {
        series_map
            .entry(series_group_id(path))
            .or_default()
            .push(path.clone());
    }
    let mut shuffle_rng = StdRng::seed_from_u64(seed ^ 0x7365_7269_6573_0001);
    let mut series_buckets: Vec<(u32, Vec<PathBuf>)> = series_map.into_iter().collect();
    for (_, eps) in &mut series_buckets {
        shuffle_slice(eps, &mut shuffle_rng);
    }
    shuffle_slice(&mut series_buckets, &mut shuffle_rng);
    let series_buckets = Arc::new(series_buckets);
    let num_series = series_buckets.len().max(1);

    let workers = num_workers
        .max(1)
        .min(target_count.saturating_sub(existing));
    let next_slot = Arc::new(AtomicUsize::new(existing));
    let written_count = Arc::new(AtomicUsize::new(existing));
    let schedule_cursor = Arc::new(AtomicUsize::new(existing));
    let attempts = Arc::new(AtomicUsize::new(0));
    let rejected = Arc::new(AtomicUsize::new(0));
    let decode_errors = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let max_total_attempts = (target_count.saturating_sub(existing))
        .saturating_mul(24)
        .max(32);

    let split_dir = Arc::new(split_dir.to_path_buf());
    let mosaic_cfg = Arc::new(mosaic_cfg.clone());
    let split_name_arc = Arc::new(split_name.to_string());

    let mut handles = Vec::with_capacity(workers);
    for wid in 0..workers {
        let next_slot = Arc::clone(&next_slot);
        let written_count = Arc::clone(&written_count);
        let schedule_cursor = Arc::clone(&schedule_cursor);
        let attempts = Arc::clone(&attempts);
        let rejected = Arc::clone(&rejected);
        let decode_errors = Arc::clone(&decode_errors);
        let stop = Arc::clone(&stop);
        let series_buckets = Arc::clone(&series_buckets);
        let split_dir = Arc::clone(&split_dir);
        let mosaic_cfg = Arc::clone(&mosaic_cfg);
        let split_label = Arc::clone(&split_name_arc);

        let h = thread::Builder::new()
            .name(format!("depixy-cache-{wid}"))
            .spawn(move || -> Result<(), DataError> {
                let mut rng = StdRng::seed_from_u64(
                    seed.wrapping_add((wid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                );

                while !stop.load(Ordering::Relaxed) {
                    if next_slot.load(Ordering::Relaxed) >= target_count {
                        break;
                    }
                    let turn = schedule_cursor.fetch_add(1, Ordering::Relaxed);
                    let series_idx = turn % num_series;
                    let pass = turn / num_series;
                    let (series_id, eps) = &series_buckets[series_idx];
                    let path = &eps[pass % eps.len()];
                    let temporal_bin = ((pass / eps.len()) + (*series_id as usize)) % 4;

                    let Ok(meta) = probe_video(path) else {
                        attempts.fetch_add(1, Ordering::Relaxed);
                        decode_errors.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };

                    let clip_dur = (seq_len as f64) / meta.fps.max(1.0);
                    let mut chosen: Option<Vec<RgbFrame>> = None;
                    for _local_try in 0..3 {
                        if stop.load(Ordering::Relaxed)
                            || next_slot.load(Ordering::Relaxed) >= target_count
                        {
                            break;
                        }
                        let cur_attempt = attempts.fetch_add(1, Ordering::Relaxed);
                        if cur_attempt >= max_total_attempts {
                            stop.store(true, Ordering::Relaxed);
                            break;
                        }

                        let start_sec = sample_clip_start_in_bin(
                            meta.duration_sec,
                            clip_dur,
                            temporal_bin,
                            &mut rng,
                        );
                        let Ok(native) = decode_clip_native(path, start_sec, seq_len) else {
                            decode_errors.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };

                        // CRITICAL: detect mosaic on native decoded frames before downscaling
                        let (clean, _) = is_clip_clean(&native, &mosaic_cfg);
                        if !clean {
                            rejected.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        chosen = Some(native);
                        break;
                    }

                    let Some(native) = chosen else {
                        continue;
                    };

                    let scene_bucket = compute_scene_bucket(&native[native.len() / 2]);
                    let scaled = downscale_frames_short_side(&native, max_side)?;
                    let slot = next_slot.fetch_add(1, Ordering::AcqRel);
                    if slot >= target_count {
                        break;
                    }
                    let out_path = split_dir.join(format!(
                        "clip_{slot:06}_g{series_id:08x}_b{scene_bucket:02x}.dpxc"
                    ));
                    write_cached_clip(&out_path, &scaled)?;
                    let done = written_count.fetch_add(1, Ordering::Relaxed) + 1;
                    if done.is_multiple_of(100) || done == target_count {
                        eprintln!(
                            "[depixy-cache] {}: {done}/{target_count} written (attempts={}, rejected={}, err={})",
                            split_label,
                            attempts.load(Ordering::Relaxed),
                            rejected.load(Ordering::Relaxed),
                            decode_errors.load(Ordering::Relaxed)
                        );
                    }
                }
                Ok(())
            })
            .map_err(DataError::Io)?;
        handles.push(h);
    }

    for h in handles {
        match h.join() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(err),
            Err(_) => {
                return Err(DataError::InvalidConfig(
                    "cache builder worker thread panicked".to_string(),
                ));
            }
        }
    }

    let written = collect_dpxc_files(&split_dir)?.len();
    *out_attempts += attempts.load(Ordering::Relaxed);
    *out_rejected += rejected.load(Ordering::Relaxed);
    *out_decode_errors += decode_errors.load(Ordering::Relaxed);

    if written == 0 {
        return Err(DataError::NoCleanClipFound {
            attempts: *out_attempts,
        });
    }

    Ok(written)
}
