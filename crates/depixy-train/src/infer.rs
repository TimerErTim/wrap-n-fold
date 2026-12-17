use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use depixy_data::{
    MosaicFilterConfig, RgbFrame, VideoEncodeConfig, VideoFrameReader, VideoFrameWriter,
    detect_mosaic_masks_temporal,
};
use depixy_model::DepixyModelConfig;

use crate::checkpoint::load_model_from_path;

/// Spatial masking strategy for video uncensoring inference.
#[derive(Debug, Clone)]
pub enum MaskMode {
    /// Detect localized pixelated regions automatically per temporal window (skips clean scenes).
    Auto {
        pad_px: usize,
        filter_cfg: MosaicFilterConfig,
    },
    /// Apply depixelization to the entire frame.
    Full,
    /// Restrict depixelization to an explicit `[x, y, w, h]` rectangle with outer feathering.
    Rect {
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        feather_px: usize,
    },
}

impl Default for MaskMode {
    fn default() -> Self {
        Self::Auto {
            pad_px: 12,
            filter_cfg: MosaicFilterConfig::default(),
        }
    }
}

/// Configuration for streaming movie depixelization via `run_video_uncensor`.
#[derive(Debug, Clone)]
pub struct InferConfig {
    pub checkpoint: PathBuf,
    pub fallback_model_config: Option<DepixyModelConfig>,
    pub input: PathBuf,
    pub output: PathBuf,
    pub amp_f16: bool,
    pub mask_mode: MaskMode,
    pub window_frames: usize,
    pub temporal_overlap: usize,
    pub tile_size: usize,
    pub tile_overlap: usize,
    pub process_scale: f32,
    pub video_codec: String,
    pub crf: u8,
    pub preset: String,
    pub audio_codec: String,
    pub max_frames: Option<usize>,
    pub show_progress: bool,
}

impl InferConfig {
    pub fn new(checkpoint: PathBuf, input: PathBuf, output: PathBuf) -> Self {
        Self {
            checkpoint,
            fallback_model_config: None,
            input,
            output,
            amp_f16: true,
            mask_mode: MaskMode::default(),
            window_frames: 5,
            temporal_overlap: 2,
            tile_size: 384,
            tile_overlap: 48,
            process_scale: 1.0,
            video_codec: "auto".to_string(),
            crf: 18,
            preset: "medium".to_string(),
            audio_codec: "auto".to_string(),
            max_frames: None,
            show_progress: true,
        }
    }
}

/// Summary statistics emitted by `run_video_uncensor`.
#[derive(Debug, Clone)]
pub struct InferStats {
    pub checkpoint_step: usize,
    pub total_frames: usize,
    pub processed_frames: usize,
    pub passthrough_frames: usize,
    pub tiles_evaluated: usize,
    pub elapsed_sec: f64,
    pub output_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

fn paths_refer_to_same_location(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        return ca == cb;
    }
    false
}

fn validate_infer_config(cfg: &InferConfig) -> Result<()> {
    if !cfg.input.is_file() {
        bail!("input movie file '{}' does not exist", cfg.input.display());
    }
    if paths_refer_to_same_location(&cfg.input, &cfg.output) {
        bail!(
            "output path '{}' must differ from input path '{}'",
            cfg.output.display(),
            cfg.input.display()
        );
    }
    if cfg.window_frames == 0 {
        bail!("window_frames must be >= 1");
    }
    if cfg.temporal_overlap >= cfg.window_frames {
        bail!(
            "temporal_overlap ({}) must be strictly less than window_frames ({})",
            cfg.temporal_overlap,
            cfg.window_frames
        );
    }
    if cfg.tile_size < 64 || !cfg.tile_size.is_multiple_of(8) {
        bail!(
            "tile_size ({}) must be >= 64 and divisible by 8",
            cfg.tile_size
        );
    }
    if !cfg.tile_overlap.is_multiple_of(8) || cfg.tile_overlap >= cfg.tile_size / 2 {
        bail!(
            "tile_overlap ({}) must be divisible by 8 and < tile_size / 2 ({})",
            cfg.tile_overlap,
            cfg.tile_size / 2
        );
    }
    if !cfg.process_scale.is_finite() || cfg.process_scale < 0.1 || cfg.process_scale > 1.0 {
        bail!(
            "process_scale ({}) must be in [0.1, 1.0]",
            cfg.process_scale
        );
    }
    Ok(())
}

fn build_rect_mask(
    w: usize,
    h: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    feather: usize,
) -> Vec<f32> {
    let mut mask = vec![0.0f32; w * h];
    if rw == 0 || rh == 0 {
        return mask;
    }
    let x0 = rx.min(w);
    let y0 = ry.min(h);
    let x1 = rx.saturating_add(rw).min(w);
    let y1 = ry.saturating_add(rh).min(h);
    let f = feather as f32;

    for y in y0..y1 {
        let wy = if feather == 0 {
            1.0
        } else {
            let dy = (y - y0).min(y1 - 1 - y) as f32 + 1.0;
            (dy / f).clamp(0.0, 1.0)
        };
        for x in x0..x1 {
            let wx = if feather == 0 {
                1.0
            } else {
                let dx = (x - x0).min(x1 - 1 - x) as f32 + 1.0;
                (dx / f).clamp(0.0, 1.0)
            };
            mask[y * w + x] = wy.min(wx);
        }
    }
    mask
}

fn build_window_masks(frames: &[RgbFrame], mode: &MaskMode) -> Vec<Vec<f32>> {
    if frames.is_empty() {
        return Vec::new();
    }
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    match mode {
        MaskMode::Auto { pad_px, filter_cfg } => {
            detect_mosaic_masks_temporal(frames, filter_cfg, *pad_px)
        }
        MaskMode::Full => vec![vec![1.0f32; w * h]; frames.len()],
        MaskMode::Rect {
            x,
            y,
            w: rw,
            h: rh,
            feather_px,
        } => vec![build_rect_mask(w, h, *x, *y, *rw, *rh, *feather_px); frames.len()],
    }
}

fn rgb_frame_to_f32_hwc(frame: &RgbFrame) -> Vec<f32> {
    frame.data.iter().map(|&v| f32::from(v) / 255.0).collect()
}

fn resize_bilinear_hwc(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    channels: usize,
) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; dh * dw * channels];
    for dy in 0..dh {
        let fy = if dh <= 1 || sh <= 1 {
            0.0
        } else {
            ((dy as f32) + 0.5) * (sh as f32) / (dh as f32) - 0.5
        };
        let fy = fy.clamp(0.0, (sh.saturating_sub(1)) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh.saturating_sub(1));
        let wy = fy - (y0 as f32);

        for dx in 0..dw {
            let fx = if dw <= 1 || sw <= 1 {
                0.0
            } else {
                ((dx as f32) + 0.5) * (sw as f32) / (dw as f32) - 0.5
            };
            let fx = fx.clamp(0.0, (sw.saturating_sub(1)) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw.saturating_sub(1));
            let wx = fx - (x0 as f32);

            let i00 = (y0 * sw + x0) * channels;
            let i01 = (y0 * sw + x1) * channels;
            let i10 = (y1 * sw + x0) * channels;
            let i11 = (y1 * sw + x1) * channels;
            let out_idx = (dy * dw + dx) * channels;
            for c in 0..channels {
                let top = src[i00 + c] * (1.0 - wx) + src[i01 + c] * wx;
                let bot = src[i10 + c] * (1.0 - wx) + src[i11 + c] * wx;
                dst[out_idx + c] = top * (1.0 - wy) + bot * wy;
            }
        }
    }
    dst
}

fn pad_hwc_replicate(
    src: &[f32],
    sw: usize,
    sh: usize,
    pw: usize,
    ph: usize,
    channels: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; ph * pw * channels];
    for y in 0..ph {
        let sy = y.min(sh.saturating_sub(1));
        for x in 0..pw {
            let sx = x.min(sw.saturating_sub(1));
            let s_off = (sy * sw + sx) * channels;
            let d_off = (y * pw + x) * channels;
            dst[d_off..d_off + channels].copy_from_slice(&src[s_off..s_off + channels]);
        }
    }
    dst
}

fn pad_mask_zero(src: &[f32], sw: usize, sh: usize, pw: usize, ph: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; ph * pw];
    for y in 0..sh {
        let s_off = y * sw;
        let d_off = y * pw;
        dst[d_off..d_off + sw].copy_from_slice(&src[s_off..s_off + sw]);
    }
    dst
}

fn tile_axis_ranges(total_len: usize, tile_len: usize, overlap: usize) -> Vec<(usize, usize)> {
    if total_len <= tile_len {
        return vec![(0, total_len)];
    }
    let step = (tile_len - overlap).max(8);
    let mut ranges = Vec::new();
    let mut start = 0usize;
    loop {
        if start + tile_len >= total_len {
            let aligned_start = (total_len - tile_len) / 8 * 8;
            ranges.push((aligned_start, tile_len));
            break;
        }
        ranges.push((start, tile_len));
        start += step;
    }
    ranges
}

fn tile_has_any_mask(
    masks: &[Vec<f32>],
    pw: usize,
    tx: usize,
    ty: usize,
    tw: usize,
    th: usize,
) -> bool {
    for mask in masks {
        for y in ty..ty + th {
            let off = y * pw + tx;
            if mask[off..off + tw].iter().any(|&v| v > 0.0) {
                return true;
            }
        }
    }
    false
}

fn tile_axis_weights(start: usize, len: usize, total: usize, overlap: usize) -> Vec<f32> {
    let mut weights = vec![1.0f32; len];
    if overlap == 0 {
        return weights;
    }
    let ov = overlap.min(len);
    if start > 0 {
        for (i, w) in weights.iter_mut().take(ov).enumerate() {
            let ramp = ((i + 1) as f32) / ((ov + 1) as f32);
            *w = w.min(ramp);
        }
    }
    if start + len < total {
        for i in 0..ov {
            let ramp = ((i + 1) as f32) / ((ov + 1) as f32);
            let slot = &mut weights[len - 1 - i];
            *slot = slot.min(ramp);
        }
    }
    weights
}

struct WindowInferenceWork {
    scaled_rgbs: Vec<Vec<f32>>,
    scaled_masks: Vec<Vec<f32>>,
    sw: usize,
    sh: usize,
    pw: usize,
    ph: usize,
}

fn prepare_window_work(
    frames: &[RgbFrame],
    masks: &[Vec<f32>],
    process_scale: f32,
) -> WindowInferenceWork {
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    let do_scale = process_scale < 0.999;
    let (sw, sh) = if do_scale {
        (
            ((w as f32 * process_scale).round() as usize).clamp(16, w),
            ((h as f32 * process_scale).round() as usize).clamp(16, h),
        )
    } else {
        (w, h)
    };
    let pw = sw.div_ceil(8) * 8;
    let ph = sh.div_ceil(8) * 8;

    let mut scaled_rgbs = Vec::with_capacity(frames.len());
    let mut scaled_masks = Vec::with_capacity(frames.len());
    for (frame, mask) in frames.iter().zip(masks.iter()) {
        let rgb_f = rgb_frame_to_f32_hwc(frame);
        let rgb_scaled = if do_scale {
            resize_bilinear_hwc(&rgb_f, w, h, sw, sh, 3)
        } else {
            rgb_f
        };
        let mask_scaled = if do_scale {
            resize_bilinear_hwc(mask, w, h, sw, sh, 1)
        } else {
            mask.clone()
        };
        scaled_rgbs.push(pad_hwc_replicate(&rgb_scaled, sw, sh, pw, ph, 3));
        scaled_masks.push(pad_mask_zero(&mask_scaled, sw, sh, pw, ph));
    }

    WindowInferenceWork {
        scaled_rgbs,
        scaled_masks,
        sw,
        sh,
        pw,
        ph,
    }
}

fn infer_window_tiled<B: Backend>(
    model: &depixy_model::DepixyNet<B>,
    frames: &[RgbFrame],
    masks: &[Vec<f32>],
    cfg: &InferConfig,
    device: &B::Device,
) -> Result<(Vec<Vec<f32>>, usize)> {
    let t = frames.len();
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    let work = prepare_window_work(frames, masks, cfg.process_scale);
    let (sw, sh, pw, ph) = (work.sw, work.sh, work.pw, work.ph);

    let x_tiles = tile_axis_ranges(pw, cfg.tile_size, cfg.tile_overlap);
    let y_tiles = tile_axis_ranges(ph, cfg.tile_size, cfg.tile_overlap);

    let mut pred_acc = vec![vec![0.0f32; ph * pw * 3]; t];
    let mut weight_sum = vec![0.0f32; ph * pw];
    let mut tiles_evaluated = 0usize;

    for &(ty, th) in &y_tiles {
        let wy = tile_axis_weights(ty, th, ph, cfg.tile_overlap);
        for &(tx, tw) in &x_tiles {
            if !tile_has_any_mask(&work.scaled_masks, pw, tx, ty, tw, th) {
                continue;
            }
            tiles_evaluated += 1;
            let wx = tile_axis_weights(tx, tw, pw, cfg.tile_overlap);
            let hw_tile = th * tw;

            let mut tile_in = vec![0.0f32; t * 3 * hw_tile];
            let mut tile_mask = vec![0.0f32; t * hw_tile];
            for ti in 0..t {
                let rgb = &work.scaled_rgbs[ti];
                let m = &work.scaled_masks[ti];
                let in_base = ti * 3 * hw_tile;
                let m_base = ti * hw_tile;
                for dy in 0..th {
                    let row = (ty + dy) * pw + tx;
                    for dx in 0..tw {
                        let p_src = row + dx;
                        let p_dst = dy * tw + dx;
                        let s_off = p_src * 3;
                        tile_in[in_base + p_dst] = rgb[s_off];
                        tile_in[in_base + hw_tile + p_dst] = rgb[s_off + 1];
                        tile_in[in_base + 2 * hw_tile + p_dst] = rgb[s_off + 2];
                        tile_mask[m_base + p_dst] = m[p_src];
                    }
                }
            }

            let inputs =
                Tensor::<B, 5>::from_data(TensorData::new(tile_in, [1, t, 3, th, tw]), device);
            let masks_t =
                Tensor::<B, 5>::from_data(TensorData::new(tile_mask, [1, t, 1, th, tw]), device);
            let out = model.forward(inputs, masks_t);
            let out_data = out
                .reconstructed
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .map_err(|e| anyhow::anyhow!("failed reading reconstructed tile tensor: {e:?}"))?;

            for (dy, &wy_val) in wy.iter().enumerate().take(th) {
                let row = (ty + dy) * pw + tx;
                for (dx, &wx_val) in wx.iter().enumerate().take(tw) {
                    weight_sum[row + dx] += wy_val * wx_val;
                }
            }
            for (ti, acc) in pred_acc.iter_mut().enumerate().take(t) {
                let out_base = ti * 3 * hw_tile;
                for (dy, &wy_val) in wy.iter().enumerate().take(th) {
                    let row = (ty + dy) * pw + tx;
                    for (dx, &wx_val) in wx.iter().enumerate().take(tw) {
                        let wt = wy_val * wx_val;
                        let p_src = dy * tw + dx;
                        let p_dst = (row + dx) * 3;
                        acc[p_dst] += out_data[out_base + p_src] * wt;
                        acc[p_dst + 1] += out_data[out_base + hw_tile + p_src] * wt;
                        acc[p_dst + 2] += out_data[out_base + 2 * hw_tile + p_src] * wt;
                    }
                }
            }
        }
    }

    let mut native_preds = Vec::with_capacity(t);
    for (ti, acc) in pred_acc.iter().enumerate().take(t) {
        let mut crop = vec![0.0f32; sh * sw * 3];
        let src_rgb = &work.scaled_rgbs[ti];
        for y in 0..sh {
            for x in 0..sw {
                let p_idx = y * pw + x;
                let p_off = p_idx * 3;
                let d_off = (y * sw + x) * 3;
                let ws = weight_sum[p_idx];
                if ws > 0.0 {
                    for c in 0..3 {
                        crop[d_off + c] = (acc[p_off + c] / ws).clamp(0.0, 1.0);
                    }
                } else {
                    crop[d_off..d_off + 3].copy_from_slice(&src_rgb[p_off..p_off + 3]);
                }
            }
        }
        let upscaled = if sw != w || sh != h {
            resize_bilinear_hwc(&crop, sw, sh, w, h, 3)
        } else {
            crop
        };
        native_preds.push(upscaled);
    }

    Ok((native_preds, tiles_evaluated))
}

fn finalize_rgb_frame(orig: &RgbFrame, pred_rgb: &[f32], mask: &[f32]) -> RgbFrame {
    let hw = (orig.width as usize) * (orig.height as usize);
    let mut out = orig.data.clone();
    for (px, &raw_m) in mask.iter().enumerate().take(hw) {
        let m = raw_m.clamp(0.0, 1.0);
        if m == 0.0 {
            continue;
        }
        let base = px * 3;
        for c in 0..3 {
            let orig_f = f32::from(orig.data[base + c]) / 255.0;
            let val = m * pred_rgb[base + c].clamp(0.0, 1.0) + (1.0 - m) * orig_f;
            out[base + c] = (val * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    RgbFrame {
        width: orig.width,
        height: orig.height,
        data: out,
    }
}

struct TailFrame {
    orig: RgbFrame,
    pred_rgb: Vec<f32>,
    mask: Vec<f32>,
}

fn crossfade_tail_frames(
    prev: &TailFrame,
    curr_pred: &[f32],
    curr_mask: &[f32],
    alpha: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n_rgb = prev.pred_rgb.len();
    let mut blended_rgb = vec![0.0f32; n_rgb];
    for i in 0..n_rgb {
        blended_rgb[i] = (1.0 - alpha) * prev.pred_rgb[i] + alpha * curr_pred[i];
    }
    let n_m = prev.mask.len();
    let mut blended_mask = vec![0.0f32; n_m];
    for i in 0..n_m {
        blended_mask[i] = (1.0 - alpha) * prev.mask[i] + alpha * curr_mask[i];
    }
    (blended_rgb, blended_mask)
}

/// Stream an input video through `DepixyNet` and write an uncensored output video preserving FPS/audio.
pub fn run_video_uncensor<B: Backend>(cfg: &InferConfig, device: &B::Device) -> Result<InferStats> {
    validate_infer_config(cfg)?;
    let start_time = Instant::now();

    let (model, meta) =
        load_model_from_path::<B>(&cfg.checkpoint, cfg.fallback_model_config.as_ref(), device)?;
    let model = model.with_amp_f16(cfg.amp_f16);

    let mut reader = VideoFrameReader::open_with_max_frames(&cfg.input, cfg.max_frames)?;
    let video_meta = reader.meta().clone();
    let enc_cfg = VideoEncodeConfig {
        width: video_meta.width,
        height: video_meta.height,
        fps: video_meta.fps,
        source_for_audio: Some(cfg.input.clone()),
        audio_limit_sec: cfg.max_frames.map(|n| (n as f64) / video_meta.fps.max(1.0)),
        video_codec: cfg.video_codec.clone(),
        crf: cfg.crf,
        preset: cfg.preset.clone(),
        audio_codec: cfg.audio_codec.clone(),
    };
    let mut writer = VideoFrameWriter::create(&cfg.output, &enc_cfg)?;
    let est_total = estimate_total_frames(&video_meta, cfg.max_frames);
    let mut progress = ProgressReporter::new(cfg.show_progress, est_total, start_time);

    let win_len = cfg.window_frames;
    let overlap = cfg.temporal_overlap;
    let stride = (win_len - overlap).max(1);

    let mut buffer: Vec<RgbFrame> = Vec::with_capacity(win_len);
    let mut prev_tail: Vec<TailFrame> = Vec::new();
    let mut frames_read = 0usize;
    let mut total_written = 0usize;
    let mut processed_frames = 0usize;
    let mut passthrough_frames = 0usize;
    let mut tiles_evaluated = 0usize;
    let mut hit_eof = false;

    loop {
        while buffer.len() < win_len && !hit_eof {
            if let Some(limit) = cfg.max_frames
                && frames_read >= limit
            {
                hit_eof = true;
                break;
            }
            match reader.read_frame()? {
                Some(frame) => {
                    buffer.push(frame);
                    frames_read += 1;
                }
                None => {
                    hit_eof = true;
                }
            }
        }

        if buffer.is_empty() || (hit_eof && buffer.len() <= prev_tail.len()) {
            for tail in prev_tail.drain(..) {
                let out_frame = finalize_rgb_frame(&tail.orig, &tail.pred_rgb, &tail.mask);
                if tail.mask.iter().any(|&v| v > 0.0) {
                    processed_frames += 1;
                } else {
                    passthrough_frames += 1;
                }
                writer.write_frame(&out_frame)?;
                total_written += 1;
            }
            break;
        }

        let curr_len = buffer.len();
        let masks = build_window_masks(&buffer, &cfg.mask_mode);
        let any_mask = masks.iter().any(|m| m.iter().any(|&v| v > 0.0));

        let (preds_rgb, win_tiles) = if any_mask {
            infer_window_tiled(&model, &buffer, &masks, cfg, device)?
        } else {
            (buffer.iter().map(rgb_frame_to_f32_hwc).collect(), 0)
        };
        tiles_evaluated += win_tiles;

        let keep_tail = if hit_eof || overlap == 0 {
            0
        } else {
            overlap.min(curr_len.saturating_sub(stride)).min(curr_len)
        };
        let emit_count = curr_len - keep_tail;
        let prev_len = prev_tail.len();

        for idx in 0..emit_count {
            let out_frame = if idx < prev_len {
                let alpha = ((idx + 1) as f32) / ((prev_len + 1) as f32);
                let (blended_rgb, blended_mask) =
                    crossfade_tail_frames(&prev_tail[idx], &preds_rgb[idx], &masks[idx], alpha);
                finalize_rgb_frame(&buffer[idx], &blended_rgb, &blended_mask)
            } else {
                finalize_rgb_frame(&buffer[idx], &preds_rgb[idx], &masks[idx])
            };
            if masks[idx].iter().any(|&v| v > 0.0) {
                processed_frames += 1;
            } else {
                passthrough_frames += 1;
            }
            writer.write_frame(&out_frame)?;
            total_written += 1;
        }

        let mut next_tail = Vec::with_capacity(keep_tail);
        for idx in emit_count..curr_len {
            let (pred_rgb, mask) = if idx < prev_len {
                let alpha = ((idx + 1) as f32) / ((prev_len + 1) as f32);
                crossfade_tail_frames(&prev_tail[idx], &preds_rgb[idx], &masks[idx], alpha)
            } else {
                (preds_rgb[idx].clone(), masks[idx].clone())
            };
            next_tail.push(TailFrame {
                orig: buffer[idx].clone(),
                pred_rgb,
                mask,
            });
        }
        prev_tail = next_tail;

        if hit_eof {
            for tail in prev_tail.drain(..) {
                let out_frame = finalize_rgb_frame(&tail.orig, &tail.pred_rgb, &tail.mask);
                if tail.mask.iter().any(|&v| v > 0.0) {
                    processed_frames += 1;
                } else {
                    passthrough_frames += 1;
                }
                writer.write_frame(&out_frame)?;
                total_written += 1;
            }
            break;
        }

        let advance = emit_count.max(1);
        buffer.drain(..advance);
        progress.update(total_written, processed_frames, passthrough_frames);
    }

    reader.finish()?;
    writer.finish()?;
    progress.finish(total_written, processed_frames, passthrough_frames);

    Ok(InferStats {
        checkpoint_step: meta.step,
        total_frames: total_written,
        processed_frames,
        passthrough_frames,
        tiles_evaluated,
        elapsed_sec: start_time.elapsed().as_secs_f64(),
        output_path: cfg.output.clone(),
        width: video_meta.width,
        height: video_meta.height,
        fps: video_meta.fps,
    })
}

fn estimate_total_frames(
    meta: &depixy_data::VideoMeta,
    max_frames: Option<usize>,
) -> Option<usize> {
    let meta_est = meta.nb_frames.map(|n| n as usize).or_else(|| {
        (meta.duration_sec.is_finite()
            && meta.duration_sec > 0.0
            && meta.fps.is_finite()
            && meta.fps > 0.0)
            .then_some((meta.duration_sec * meta.fps).round() as usize)
    });
    let capped = match (meta_est, max_frames) {
        (Some(e), Some(m)) => Some(e.min(m)),
        (None, Some(m)) => Some(m),
        (Some(e), None) => Some(e),
        (None, None) => None,
    };
    capped.filter(|&n| n > 0)
}

fn format_mmss(secs: f64) -> String {
    let total = secs.max(0.0).round() as u64;
    let mins = total / 60;
    let rem = total % 60;
    if mins >= 60 {
        let hours = mins / 60;
        let m = mins % 60;
        format!("{hours:02}:{m:02}:{rem:02}")
    } else {
        format!("{mins:02}:{rem:02}")
    }
}

fn format_progress_line(
    written: usize,
    est_total: Option<usize>,
    processed: usize,
    passthrough: usize,
    elapsed_sec: f64,
) -> String {
    let fps = if elapsed_sec > 1e-6 {
        (written as f64) / elapsed_sec
    } else {
        0.0
    };
    if let Some(tot) = est_total.filter(|&n| n > 0) {
        let ratio = ((written as f64) / (tot as f64)).clamp(0.0, 1.0);
        let width = 20usize;
        let filled = ((ratio * (width as f64)).round() as usize).min(width);
        let bar = format!("{}{}", "#".repeat(filled), "-".repeat(width - filled));
        let pct = ratio * 100.0;
        let eta_sec = if written >= tot || fps <= 1e-6 {
            0.0
        } else {
            ((tot - written) as f64) / fps
        };
        format!(
            "[depixy-uncensor] [{bar}] {pct:5.1}% {written}/{tot} | proc={processed} skip={passthrough} | {fps:.1} fps | {} / ETA {}",
            format_mmss(elapsed_sec),
            format_mmss(eta_sec)
        )
    } else {
        format!(
            "[depixy-uncensor] frame {written} | proc={processed} skip={passthrough} | {fps:.1} fps | {}",
            format_mmss(elapsed_sec)
        )
    }
}

struct ProgressReporter {
    enabled: bool,
    is_tty: bool,
    est_total: Option<usize>,
    start: Instant,
    last_emit: Instant,
    short_clip: bool,
}

impl ProgressReporter {
    fn new(enabled: bool, est_total: Option<usize>, start: Instant) -> Self {
        let is_tty = std::io::stderr().is_terminal();
        let short_clip = est_total.is_some_and(|n| n <= 60);
        Self {
            enabled,
            is_tty,
            est_total,
            start,
            last_emit: start,
            short_clip,
        }
    }

    fn update(&mut self, written: usize, processed: usize, passthrough: usize) {
        if !self.enabled || written == 0 {
            return;
        }
        let now = Instant::now();
        let interval = if self.is_tty {
            Duration::from_millis(100)
        } else if self.short_clip {
            Duration::from_millis(0)
        } else {
            Duration::from_secs(2)
        };
        if now.duration_since(self.last_emit) < interval {
            return;
        }
        self.last_emit = now;
        let line = format_progress_line(
            written,
            self.est_total,
            processed,
            passthrough,
            now.duration_since(self.start).as_secs_f64(),
        );
        if self.is_tty {
            eprint!("\r\x1b[2K{line}");
        } else {
            eprintln!("{line}");
        }
        let _ = std::io::stderr().flush();
    }

    fn finish(&mut self, written: usize, processed: usize, passthrough: usize) {
        if !self.enabled {
            return;
        }
        let line = format_progress_line(
            written,
            self.est_total,
            processed,
            passthrough,
            self.start.elapsed().as_secs_f64(),
        );
        if self.is_tty {
            eprintln!("\r\x1b[2K{line}");
        } else {
            eprintln!("{line}");
        }
        let _ = std::io::stderr().flush();
    }
}

#[cfg(test)]
mod tests {
    use super::format_progress_line;

    #[test]
    fn progress_line_formats_known_total_clamped_and_unknown() {
        let known = format_progress_line(120, Some(240), 48, 72, 10.0);
        assert!(known.contains("[##########----------]"), "got: {known}");
        assert!(known.contains("50.0% 120/240"), "got: {known}");
        assert!(known.contains("proc=48 skip=72"), "got: {known}");
        assert!(known.contains("12.0 fps"), "got: {known}");
        assert!(known.contains("00:10 / ETA 00:10"), "got: {known}");

        let clamped = format_progress_line(250, Some(240), 250, 0, 20.0);
        assert!(clamped.contains("[####################]"), "got: {clamped}");
        assert!(clamped.contains("100.0% 250/240"), "got: {clamped}");
        assert!(clamped.contains("ETA 00:00"), "got: {clamped}");

        let unknown = format_progress_line(120, None, 48, 72, 10.0);
        assert!(unknown.contains("frame 120"), "got: {unknown}");
        assert!(unknown.contains("proc=48 skip=72"), "got: {unknown}");
        assert!(!unknown.contains("ETA"), "got: {unknown}");
    }
}
