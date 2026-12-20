use crate::DataError;
use crate::video::RgbFrame;
use image::RgbImage;
use image::imageops::{FilterType, crop_imm, flip_horizontal, resize};
use rand::{Rng, RngExt};

#[derive(Debug, Clone)]
pub struct AugmentConfig {
    pub target_width: u32,
    pub target_height: u32,
    pub crop_scale_range: [f32; 2],
    pub hflip_prob: f32,
    pub brightness_delta: f32,
    pub contrast_range: [f32; 2],
    pub saturation_range: [f32; 2],
    pub gamma_range: [f32; 2],
    pub filter_prob: f32,
}

impl Default for AugmentConfig {
    fn default() -> Self {
        Self {
            target_width: 256,
            target_height: 256,
            crop_scale_range: [0.75, 1.0],
            hflip_prob: 0.5,
            brightness_delta: 0.08,
            contrast_range: [0.90, 1.12],
            saturation_range: [0.88, 1.15],
            gamma_range: [0.92, 1.08],
            filter_prob: 0.2,
        }
    }
}

impl AugmentConfig {
    /// Deterministic center-crop + resize config for validation batches.
    pub fn val_deterministic(width: u32, height: u32) -> Self {
        Self {
            target_width: width,
            target_height: height,
            crop_scale_range: [1.0, 1.0],
            hflip_prob: 0.0,
            brightness_delta: 0.0,
            contrast_range: [1.0, 1.0],
            saturation_range: [1.0, 1.0],
            gamma_range: [1.0, 1.0],
            filter_prob: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum SubtleFilter {
    None,
    Unsharp,
    Soften,
}

#[derive(Debug, Clone, Copy)]
struct ClipAugParams {
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    hflip: bool,
    brightness: f32,
    contrast: f32,
    saturation: f32,
    gamma: f32,
    filter: SubtleFilter,
}

fn sample_clip_params(
    src_w: u32,
    src_h: u32,
    cfg: &AugmentConfig,
    rng: &mut (impl Rng + ?Sized),
) -> ClipAugParams {
    let target_aspect = (cfg.target_width as f32) / (cfg.target_height.max(1) as f32);
    let src_wf = src_w as f32;
    let src_hf = src_h as f32;

    // Max crop box preserving target aspect inside source frame
    let (base_w, base_h) = if (src_wf / src_hf) >= target_aspect {
        (src_hf * target_aspect, src_hf)
    } else {
        (src_wf, src_wf / target_aspect)
    };

    let s_min = cfg.crop_scale_range[0].clamp(0.1, 1.0);
    let s_max = cfg.crop_scale_range[1].clamp(s_min, 1.0);
    let scale = if (s_max - s_min).abs() < 1e-6 {
        s_min
    } else {
        rng.random_range(s_min..=s_max)
    };

    let crop_w = ((base_w * scale).round() as u32).clamp(1, src_w);
    let crop_h = ((base_h * scale).round() as u32).clamp(1, src_h);

    let max_x = src_w.saturating_sub(crop_w);
    let max_y = src_h.saturating_sub(crop_h);
    let (crop_x, crop_y) = if (s_max - s_min).abs() < 1e-6 && s_min >= 0.999 {
        // Center crop for deterministic validation
        (max_x / 2, max_y / 2)
    } else {
        (
            if max_x > 0 {
                rng.random_range(0..=max_x)
            } else {
                0
            },
            if max_y > 0 {
                rng.random_range(0..=max_y)
            } else {
                0
            },
        )
    };

    let hflip = cfg.hflip_prob > 0.0 && rng.random::<f32>() < cfg.hflip_prob;

    let brightness = if cfg.brightness_delta > 0.0 {
        rng.random_range(-cfg.brightness_delta..=cfg.brightness_delta)
    } else {
        0.0
    };
    let contrast = sample_range_or_fixed(cfg.contrast_range, rng);
    let saturation = sample_range_or_fixed(cfg.saturation_range, rng);
    let gamma = sample_range_or_fixed(cfg.gamma_range, rng);

    let filter = if cfg.filter_prob > 0.0 && rng.random::<f32>() < cfg.filter_prob {
        if rng.random_bool(0.5) {
            SubtleFilter::Unsharp
        } else {
            SubtleFilter::Soften
        }
    } else {
        SubtleFilter::None
    };

    ClipAugParams {
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        hflip,
        brightness,
        contrast,
        saturation,
        gamma,
        filter,
    }
}

fn sample_range_or_fixed(range: [f32; 2], rng: &mut (impl Rng + ?Sized)) -> f32 {
    let lo = range[0];
    let hi = range[1].max(lo);
    if (hi - lo).abs() < 1e-6 {
        lo
    } else {
        rng.random_range(lo..=hi)
    }
}

fn apply_color_jitter(buf: &mut [u8], params: ClipAugParams) {
    let no_jitter = params.brightness.abs() < 1e-6
        && (params.contrast - 1.0).abs() < 1e-6
        && (params.saturation - 1.0).abs() < 1e-6
        && (params.gamma - 1.0).abs() < 1e-6;
    if no_jitter {
        return;
    }

    let use_gamma = (params.gamma - 1.0).abs() >= 1e-6;
    let gamma_lut: Option<[f32; 1024]> = if use_gamma {
        let mut lut = [0.0f32; 1024];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = ((i as f32) / 1023.0).powf(params.gamma);
        }
        Some(lut)
    } else {
        None
    };

    for px in buf.as_chunks_mut::<3>().0 {
        let mut r = f32::from(px[0]) / 255.0;
        let mut g = f32::from(px[1]) / 255.0;
        let mut b = f32::from(px[2]) / 255.0;

        // Contrast & brightness
        r = (r - 0.5) * params.contrast + 0.5 + params.brightness;
        g = (g - 0.5) * params.contrast + 0.5 + params.brightness;
        b = (b - 0.5) * params.contrast + 0.5 + params.brightness;

        // Saturation
        if (params.saturation - 1.0).abs() >= 1e-6 {
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            r = luma + (r - luma) * params.saturation;
            g = luma + (g - luma) * params.saturation;
            b = luma + (b - luma) * params.saturation;
        }

        // Gamma via 1024-entry LUT
        r = r.clamp(0.0, 1.0);
        g = g.clamp(0.0, 1.0);
        b = b.clamp(0.0, 1.0);
        if let Some(lut) = &gamma_lut {
            r = lut[((r * 1023.0 + 0.5) as usize).min(1023)];
            g = lut[((g * 1023.0 + 0.5) as usize).min(1023)];
            b = lut[((b * 1023.0 + 0.5) as usize).min(1023)];
        }

        px[0] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
        px[1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
        px[2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

fn apply_subtle_filter(buf: &mut [u8], w: u32, h: u32, filter: SubtleFilter) {
    if matches!(filter, SubtleFilter::None) || w < 3 || h < 3 {
        return;
    }
    let w_us = w as usize;
    let h_us = h as usize;
    let src = buf.to_vec();

    for y in 1..(h_us - 1) {
        for x in 1..(w_us - 1) {
            for c in 0..3 {
                let mut blur = 0.0f32;
                for ky in 0..3usize {
                    let row = (y + ky - 1) * w_us;
                    for kx in 0..3usize {
                        let weight = match (ky, kx) {
                            (1, 1) => 4.0,
                            (1, _) | (_, 1) => 2.0,
                            _ => 1.0,
                        };
                        let idx = (row + (x + kx - 1)) * 3 + c;
                        blur += weight * f32::from(src[idx]);
                    }
                }
                blur /= 16.0;
                let center_idx = (y * w_us + x) * 3 + c;
                let orig = f32::from(src[center_idx]);
                let out = match filter {
                    SubtleFilter::Soften => 0.65 * orig + 0.35 * blur,
                    SubtleFilter::Unsharp => orig + 0.25 * (orig - blur),
                    SubtleFilter::None => orig,
                };
                buf[center_idx] = out.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Apply clip-consistent anime augmentations identically across all `T` frames.
pub fn augment_clip(
    frames: &[RgbFrame],
    cfg: &AugmentConfig,
    rng: &mut (impl Rng + ?Sized),
) -> Result<Vec<RgbFrame>, DataError> {
    if frames.is_empty() {
        return Err(DataError::InvalidConfig(
            "cannot augment an empty clip".to_string(),
        ));
    }
    if cfg.target_width == 0 || cfg.target_height == 0 {
        return Err(DataError::InvalidConfig(
            "target augmentation dimensions must be non-zero".to_string(),
        ));
    }

    let src_w = frames[0].width;
    let src_h = frames[0].height;
    let expected = (src_w as usize) * (src_h as usize) * 3;
    if src_w == 0
        || src_h == 0
        || frames
            .iter()
            .any(|f| f.width != src_w || f.height != src_h || f.data.len() != expected)
    {
        return Err(DataError::InvalidConfig(
            "all frames in clip must have identical non-zero dimensions".to_string(),
        ));
    }

    let params = sample_clip_params(src_w, src_h, cfg, rng);
    let mut out = Vec::with_capacity(frames.len());

    for frame in frames {
        let img = RgbImage::from_raw(frame.width, frame.height, frame.data.clone())
            .ok_or_else(|| DataError::Image("invalid RgbFrame buffer".to_string()))?;

        let cropped = crop_imm(
            &img,
            params.crop_x,
            params.crop_y,
            params.crop_w,
            params.crop_h,
        )
        .to_image();

        let resized =
            if cropped.width() == cfg.target_width && cropped.height() == cfg.target_height {
                cropped
            } else {
                resize(
                    &cropped,
                    cfg.target_width,
                    cfg.target_height,
                    FilterType::Triangle,
                )
            };

        let flipped = if params.hflip {
            flip_horizontal(&resized)
        } else {
            resized
        };

        let mut raw = flipped.into_raw();
        apply_color_jitter(&mut raw, params);
        apply_subtle_filter(&mut raw, cfg.target_width, cfg.target_height, params.filter);

        out.push(RgbFrame::new(cfg.target_width, cfg.target_height, raw)?);
    }

    Ok(out)
}
