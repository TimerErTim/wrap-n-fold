use crate::DataError;
use crate::video::RgbFrame;
use image::codecs::jpeg::JpegEncoder;
use image::{ImageFormat, RgbImage};
use rand::{Rng, RngExt};
use std::io::Cursor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionShape {
    Rectangle,
    Ellipse,
}

#[derive(Debug, Clone)]
pub struct DegradeConfig {
    pub block_size_range: [u32; 2],
    pub num_regions_range: [usize; 2],
    pub region_frac_range: [f32; 2],
    pub max_drift_px_per_frame: f32,
    pub jpeg_prob: f32,
    pub jpeg_quality_range: [u8; 2],
    pub feather_px: f32,
}

impl Default for DegradeConfig {
    fn default() -> Self {
        Self {
            block_size_range: [8, 24],
            num_regions_range: [1, 2],
            region_frac_range: [0.18, 0.45],
            max_drift_px_per_frame: 6.0,
            jpeg_prob: 0.75,
            jpeg_quality_range: [62, 92],
            feather_px: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DegradedClip {
    pub inputs: Vec<RgbFrame>,
    pub targets: Vec<RgbFrame>,
    pub masks: Vec<Vec<f32>>,
    pub block_size: u32,
    pub jpeg_quality: Option<u8>,
    /// Primary region `[cx, cy, w, h]` in pixels for each frame `t = 0..T-1`.
    pub primary_boxes: Vec<[f32; 4]>,
}

#[derive(Debug, Clone)]
struct RegionTrajectory {
    shape: RegionShape,
    cx0: f32,
    cy0: f32,
    w0: f32,
    h0: f32,
    vx: f32,
    vy: f32,
    dw: f32,
    dh: f32,
}

impl RegionTrajectory {
    fn box_at(&self, t: usize, frame_w: f32, frame_h: f32) -> [f32; 4] {
        let tf = t as f32;
        let w = (self.w0 + self.dw * tf).clamp(8.0, frame_w);
        let h = (self.h0 + self.dh * tf).clamp(8.0, frame_h);
        let half_w = (w * 0.5).min(frame_w * 0.5);
        let half_h = (h * 0.5).min(frame_h * 0.5);
        let cx = (self.cx0 + self.vx * tf).clamp(half_w, (frame_w - half_w).max(half_w));
        let cy = (self.cy0 + self.vy * tf).clamp(half_h, (frame_h - half_h).max(half_h));
        [cx, cy, w, h]
    }
}

fn sample_region_trajectory(
    w: u32,
    h: u32,
    cfg: &DegradeConfig,
    rng: &mut (impl Rng + ?Sized),
) -> RegionTrajectory {
    let fw = w as f32;
    let fh = h as f32;
    let f_min = cfg.region_frac_range[0].clamp(0.05, 0.9);
    let f_max = cfg.region_frac_range[1].clamp(f_min, 0.95);

    let rw = (fw * rng.random_range(f_min..=f_max)).clamp(8.0, fw);
    let rh = (fh * rng.random_range(f_min..=f_max)).clamp(8.0, fh);
    let half_w = rw * 0.5;
    let half_h = rh * 0.5;

    let cx0 = if fw > rw {
        rng.random_range(half_w..=(fw - half_w))
    } else {
        fw * 0.5
    };
    let cy0 = if fh > rh {
        rng.random_range(half_h..=(fh - half_h))
    } else {
        fh * 0.5
    };

    let max_v = cfg.max_drift_px_per_frame.max(0.0);
    let vx = if max_v > 0.0 {
        rng.random_range(-max_v..=max_v)
    } else {
        0.0
    };
    let vy = if max_v > 0.0 {
        rng.random_range(-max_v..=max_v)
    } else {
        0.0
    };
    let max_ds = (max_v * 0.25).min(2.0);
    let dw = if max_ds > 0.0 {
        rng.random_range(-max_ds..=max_ds)
    } else {
        0.0
    };
    let dh = if max_ds > 0.0 {
        rng.random_range(-max_ds..=max_ds)
    } else {
        0.0
    };

    let shape = if rng.random_bool(0.5) {
        RegionShape::Rectangle
    } else {
        RegionShape::Ellipse
    };

    RegionTrajectory {
        shape,
        cx0,
        cy0,
        w0: rw,
        h0: rh,
        vx,
        vy,
        dw,
        dh,
    }
}

fn eval_region_mask(x: f32, y: f32, bbox: [f32; 4], shape: RegionShape, feather_px: f32) -> f32 {
    let [cx, cy, w, h] = bbox;
    let hw = (w * 0.5).max(1.0);
    let hh = (h * 0.5).max(1.0);
    let dx = (x + 0.5 - cx).abs();
    let dy = (y + 0.5 - cy).abs();

    let signed_dist = match shape {
        RegionShape::Rectangle => (dx - hw).max(dy - hh),
        RegionShape::Ellipse => {
            let nx = dx / hw;
            let ny = dy / hh;
            let r = (nx * nx + ny * ny).sqrt();
            // Approximate pixel distance from ellipse boundary
            (r - 1.0) * hw.min(hh)
        }
    };

    if feather_px <= 0.0 {
        if signed_dist <= 0.0 { 1.0 } else { 0.0 }
    } else if signed_dist <= 0.0 {
        1.0
    } else if signed_dist >= feather_px {
        0.0
    } else {
        1.0 - (signed_dist / feather_px)
    }
}

/// Exact `b x b` block-averaging aligned to grid phase `(phase_x, phase_y)`.
pub fn block_average_frame(
    frame: &RgbFrame,
    block_size: u32,
    phase_x: u32,
    phase_y: u32,
) -> Vec<u8> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let b = (block_size as usize).max(1);
    let px = (phase_x as usize) % b;
    let py = (phase_y as usize) % b;

    let gx_count = (w + px).div_ceil(b);
    let gy_count = (h + py).div_ceil(b);

    let mut sums = vec![[0u64; 4]; gx_count * gy_count];

    for y in 0..h {
        let by = (y + py) / b;
        let row_off = y * w * 3;
        for x in 0..w {
            let bx = (x + px) / b;
            let cell = &mut sums[by * gx_count + bx];
            let p_off = row_off + x * 3;
            cell[0] += u64::from(frame.data[p_off]);
            cell[1] += u64::from(frame.data[p_off + 1]);
            cell[2] += u64::from(frame.data[p_off + 2]);
            cell[3] += 1;
        }
    }

    let mut avgs = vec![[0u8; 3]; gx_count * gy_count];
    for (idx, cell) in sums.iter().enumerate() {
        let cnt = cell[3].max(1);
        avgs[idx] = [
            ((cell[0] + cnt / 2) / cnt).min(255) as u8,
            ((cell[1] + cnt / 2) / cnt).min(255) as u8,
            ((cell[2] + cnt / 2) / cnt).min(255) as u8,
        ];
    }

    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let by = (y + py) / b;
        let row_off = y * w * 3;
        for x in 0..w {
            let bx = (x + px) / b;
            let avg = avgs[by * gx_count + bx];
            let p_off = row_off + x * 3;
            out[p_off] = avg[0];
            out[p_off + 1] = avg[1];
            out[p_off + 2] = avg[2];
        }
    }

    out
}

/// Apply in-memory JPEG encode/decode at quality `q` (`1..=100`).
pub fn apply_jpeg_roundtrip(frame: &RgbFrame, quality: u8) -> Result<RgbFrame, DataError> {
    let q = quality.clamp(1, 100);
    let img = RgbImage::from_raw(frame.width, frame.height, frame.data.clone())
        .ok_or_else(|| DataError::Image("invalid RgbFrame buffer for JPEG encode".to_string()))?;

    let mut encoded = Vec::with_capacity(frame.data.len() / 4);
    let mut encoder = JpegEncoder::new_with_quality(Cursor::new(&mut encoded), q);
    encoder
        .encode_image(&img)
        .map_err(|e| DataError::Image(format!("JPEG encode failed: {e}")))?;

    let decoded = image::load_from_memory_with_format(&encoded, ImageFormat::Jpeg)
        .map_err(|e| DataError::Image(format!("JPEG decode failed: {e}")))?
        .to_rgb8();

    RgbFrame::new(decoded.width(), decoded.height(), decoded.into_raw())
}

/// Synthetically pixelate random moving region(s) across a clean clip and optionally apply
/// clip-consistent JPEG degradation to `inputs` while keeping `targets` clean.
pub fn degrade_clip(
    clean_frames: &[RgbFrame],
    cfg: &DegradeConfig,
    rng: &mut (impl Rng + ?Sized),
) -> Result<DegradedClip, DataError> {
    if clean_frames.is_empty() {
        return Err(DataError::InvalidConfig(
            "cannot degrade an empty clip".to_string(),
        ));
    }

    let w = clean_frames[0].width;
    let h = clean_frames[0].height;
    let expected_len = (w as usize) * (h as usize) * 3;
    if w == 0
        || h == 0
        || clean_frames
            .iter()
            .any(|f| f.width != w || f.height != h || f.data.len() != expected_len)
    {
        return Err(DataError::InvalidConfig(
            "all frames in clip must have identical non-zero dimensions".to_string(),
        ));
    }

    let b_min = cfg.block_size_range[0].max(2);
    let b_max = cfg.block_size_range[1].max(b_min);
    let block_size = rng.random_range(b_min..=b_max);
    let phase_x = rng.random_range(0..block_size);
    let phase_y = rng.random_range(0..block_size);

    let r_min = cfg.num_regions_range[0].max(1);
    let r_max = cfg.num_regions_range[1].max(r_min);
    let num_regions = rng.random_range(r_min..=r_max);

    let regions: Vec<RegionTrajectory> = (0..num_regions)
        .map(|_| sample_region_trajectory(w, h, cfg, rng))
        .collect();

    let use_jpeg = cfg.jpeg_prob > 0.0 && rng.random::<f32>() < cfg.jpeg_prob;
    let jpeg_quality = if use_jpeg {
        let q_min = cfg.jpeg_quality_range[0].clamp(1, 100);
        let q_max = cfg.jpeg_quality_range[1].clamp(q_min, 100);
        Some(rng.random_range(q_min..=q_max))
    } else {
        None
    };

    let fw = w as f32;
    let fh = h as f32;
    let mut inputs = Vec::with_capacity(clean_frames.len());
    let mut masks = Vec::with_capacity(clean_frames.len());
    let mut primary_boxes = Vec::with_capacity(clean_frames.len());

    for (t, target) in clean_frames.iter().enumerate() {
        let boxes: Vec<[f32; 4]> = regions.iter().map(|r| r.box_at(t, fw, fh)).collect();
        primary_boxes.push(boxes[0]);

        let pix = block_average_frame(target, block_size, phase_x, phase_y);
        let mut mask = vec![0.0f32; (w as usize) * (h as usize)];
        let mut comp = vec![0u8; expected_len];

        for y in 0..(h as usize) {
            let fy = y as f32;
            for x in 0..(w as usize) {
                let fx = x as f32;
                let mut m = 0.0f32;
                for (r, bbox) in regions.iter().zip(boxes.iter()) {
                    let rm = eval_region_mask(fx, fy, *bbox, r.shape, cfg.feather_px);
                    if rm > m {
                        m = rm;
                    }
                }
                let idx = y * (w as usize) + x;
                mask[idx] = m;

                let p_off = idx * 3;
                if m <= 0.0 {
                    comp[p_off] = target.data[p_off];
                    comp[p_off + 1] = target.data[p_off + 1];
                    comp[p_off + 2] = target.data[p_off + 2];
                } else if m >= 1.0 {
                    comp[p_off] = pix[p_off];
                    comp[p_off + 1] = pix[p_off + 1];
                    comp[p_off + 2] = pix[p_off + 2];
                } else {
                    let inv = 1.0 - m;
                    for c in 0..3 {
                        let v =
                            m * f32::from(pix[p_off + c]) + inv * f32::from(target.data[p_off + c]);
                        comp[p_off + c] = v.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }

        let comp_frame = RgbFrame::new(w, h, comp)?;
        let input_frame = if let Some(q) = jpeg_quality {
            apply_jpeg_roundtrip(&comp_frame, q)?
        } else {
            comp_frame
        };

        inputs.push(input_frame);
        masks.push(mask);
    }

    Ok(DegradedClip {
        inputs,
        targets: clean_frames.to_vec(),
        masks,
        block_size,
        jpeg_quality,
        primary_boxes,
    })
}
