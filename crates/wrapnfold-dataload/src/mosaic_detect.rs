use crate::video::RgbFrame;

#[derive(Debug, Clone)]
pub struct MosaicFilterConfig {
    pub block_sizes: Vec<u32>,
    pub tile_size: u32,
    pub plateau_window_size: u32,
    /// Minimum grid-boundary vs interior gradient ratio (geometric/min across X & Y axes).
    pub boundary_ratio_threshold: f32,
    /// Minimum boundary gradient contrast (in [0.0, 1.0] luma units) to avoid noise-floor triggers.
    pub min_boundary_contrast: f32,
    /// Minimum number of flat 4x4 micro-blocks participating in flat-to-flat high-contrast steps
    /// within a 48x48 window (along both axes).
    pub min_plateau_cluster: usize,
    /// Minimum fraction of flat-stepped 4x4 micro-blocks in a 48x48 window to flag plateau mosaic.
    pub plateau_fraction_threshold: f32,
    /// Internal MAD threshold (in [0.0, 1.0]) below which a 4x4 micro-block is considered flat.
    pub plateau_mad_max: f32,
    /// Adjacent 4x4 micro-block mean difference (in [0.0, 1.0]) to count as a mosaic step.
    pub plateau_step_min: f32,
    /// Minimum global frame luma standard deviation; below this, frame is nearly solid/black/fade.
    pub min_global_std: f32,
    /// Minimum inter-frame luma MAD across T frames; below this, clip is static (title card).
    pub min_inter_frame_mad: f32,
    /// Enable inter-frame motion check when clip has >= 2 frames.
    pub enable_motion_filter: bool,
}

impl Default for MosaicFilterConfig {
    fn default() -> Self {
        Self {
            block_sizes: vec![6, 8, 10, 12, 14, 16, 20, 24, 32],
            tile_size: 64,
            plateau_window_size: 48,
            boundary_ratio_threshold: 3.0,
            min_boundary_contrast: 4.0 / 255.0,
            min_plateau_cluster: 6,
            plateau_fraction_threshold: 0.14,
            plateau_mad_max: 2.0 / 255.0,
            plateau_step_min: 6.0 / 255.0,
            min_global_std: 0.03,
            min_inter_frame_mad: 0.002,
            enable_motion_filter: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MosaicAnalysis {
    pub is_already_pixelated: bool,
    pub blockiness_score: f32,
    pub plateau_fraction: f32,
    pub suspected_block_size: Option<u32>,
    pub global_std: f32,
    pub inter_frame_mad: Option<f32>,
    pub reason: Option<String>,
}

/// Compute normalized luminance [0.0, 1.0] for an `RgbFrame`.
fn compute_luminance(frame: &RgbFrame) -> Vec<f32> {
    let n = (frame.width as usize) * (frame.height as usize);
    let mut y = Vec::with_capacity(n);
    for chunk in frame.data.as_chunks::<3>().0 {
        let luma = (0.299 * f32::from(chunk[0])
            + 0.587 * f32::from(chunk[1])
            + 0.114 * f32::from(chunk[2]))
            / 255.0;
        y.push(luma);
    }
    y
}

fn luma_std(y: &[f32]) -> f32 {
    if y.is_empty() {
        return 0.0;
    }
    let n = y.len() as f64;
    let mean = y.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = y
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt() as f32
}

struct MicroblockStats {
    mw: usize,
    mh: usize,
    means: Vec<f32>,
    flat: Vec<bool>,
}

fn compute_gradients_xy(y: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];
    for row in 0..h {
        let base = row * w;
        for col in 1..w {
            gx[base + col] = (y[base + col] - y[base + col - 1]).abs();
        }
    }
    for row in 1..h {
        let base = row * w;
        let prev = (row - 1) * w;
        for col in 0..w {
            gy[base + col] = (y[base + col] - y[prev + col]).abs();
        }
    }
    (gx, gy)
}

fn compute_microblock_stats(y: &[f32], w: usize, h: usize, mad_max: f32) -> MicroblockStats {
    let mw = w / 4;
    let mh = h / 4;
    let mut means = vec![0.0f32; mw * mh];
    let mut flat = vec![false; mw * mh];

    for my in 0..mh {
        for mx in 0..mw {
            let mut sum = 0.0f32;
            let base_y = my * 4;
            let base_x = mx * 4;
            for dy in 0..4 {
                let row_off = (base_y + dy) * w + base_x;
                for dx in 0..4 {
                    sum += y[row_off + dx];
                }
            }
            let m = sum / 16.0;
            let mut mad = 0.0f32;
            for dy in 0..4 {
                let row_off = (base_y + dy) * w + base_x;
                for dx in 0..4 {
                    mad += (y[row_off + dx] - m).abs();
                }
            }
            mad /= 16.0;
            let idx = my * mw + mx;
            means[idx] = m;
            flat[idx] = mad < mad_max;
        }
    }

    MicroblockStats {
        mw,
        mh,
        means,
        flat,
    }
}

fn axis_starts(total: usize, window: usize, stride: usize) -> Vec<usize> {
    let mut starts: Vec<usize> = (0..=total.saturating_sub(window)).step_by(stride).collect();
    if starts.last().copied().unwrap_or(0) + window < total {
        starts.push(total - window);
    }
    starts
}

struct TileEdgeBuffers {
    col_mean: Vec<f32>,
    row_mean: Vec<f32>,
}

impl TileEdgeBuffers {
    fn new(tile: usize) -> Self {
        Self {
            col_mean: vec![0.0f32; tile],
            row_mean: vec![0.0f32; tile],
        }
    }

    fn compute(&mut self, gx: &[f32], gy: &[f32], w: usize, x0: usize, y0: usize) {
        let tile = self.col_mean.len();
        self.col_mean.fill(0.0);
        self.row_mean.fill(0.0);
        for (dy, rm_slot) in self.row_mean.iter_mut().enumerate().take(tile) {
            let row_off = (y0 + dy) * w + x0;
            let mut rsum = 0.0f32;
            for (dx, cm_slot) in self.col_mean.iter_mut().enumerate().take(tile) {
                *cm_slot += gx[row_off + dx];
                rsum += gy[row_off + dx];
            }
            *rm_slot = rsum / (tile as f32);
        }
        for v in &mut self.col_mean {
            *v /= tile as f32;
        }
    }
}

fn best_axis_grid_phase(
    profile: &[f32],
    origin: usize,
    block: usize,
    min_active_lines: usize,
    min_contrast: f32,
) -> (f32, f32, usize) {
    let mut best_ratio = 0.0f32;
    let mut best_eb = 0.0f32;
    let mut best_offset = 0usize;

    for offset in 0..block {
        let mut b_sum = 0.0f32;
        let mut b_cnt = 0usize;
        let mut i_sum = 0.0f32;
        let mut i_cnt = 0usize;
        let mut active_b = 0usize;

        for (d, &val) in profile.iter().enumerate() {
            let coord = origin + d;
            if coord == 0 {
                continue;
            }
            if (coord % block) == offset {
                b_sum += val;
                b_cnt += 1;
                if val >= min_contrast {
                    active_b += 1;
                }
            } else {
                i_sum += val;
                i_cnt += 1;
            }
        }

        if b_cnt >= min_active_lines && i_cnt >= 2 && active_b >= min_active_lines {
            let eb = b_sum / (b_cnt as f32);
            let ei = i_sum / (i_cnt as f32);
            let ratio = eb / (ei + 1e-4);
            if eb >= min_contrast && ratio > best_ratio {
                best_ratio = ratio;
                best_eb = eb;
                best_offset = offset;
            }
        }
    }

    (best_ratio, best_eb, best_offset)
}

pub fn analyze_frame_pixelation(frame: &RgbFrame) -> MosaicAnalysis {
    analyze_frame_pixelation_with_config(frame, &MosaicFilterConfig::default())
}

pub fn analyze_frame_pixelation_with_config(
    frame: &RgbFrame,
    cfg: &MosaicFilterConfig,
) -> MosaicAnalysis {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 16 || h < 16 || frame.data.len() != w * h * 3 {
        return MosaicAnalysis {
            is_already_pixelated: true,
            blockiness_score: 0.0,
            plateau_fraction: 0.0,
            suspected_block_size: None,
            global_std: 0.0,
            inter_frame_mad: None,
            reason: Some("frame too small or invalid dimensions".to_string()),
        };
    }

    let y = compute_luminance(frame);
    let g_std = luma_std(&y);
    if g_std < cfg.min_global_std {
        return MosaicAnalysis {
            is_already_pixelated: true,
            blockiness_score: 0.0,
            plateau_fraction: 0.0,
            suspected_block_size: None,
            global_std: g_std,
            inter_frame_mad: None,
            reason: Some(format!(
                "nearly solid/dark frame (global_std={g_std:.4} < {:.4})",
                cfg.min_global_std
            )),
        };
    }

    // Precompute horizontal and vertical absolute gradients.
    let (gx, gy) = compute_gradients_xy(&y, w, h);

    // 1. Tiled grid-boundary vs interior gradient ratio across candidate block sizes.
    // Use an adaptive window size `(b * 4).max(tile_size)` per block size `b` so even `b=24, 32`
    // span >= 3-4 periods and cannot false-trigger on two isolated anime outlines.
    let base_tile = (cfg.tile_size as usize).min(w).min(h).max(16);
    let mut best_ratio = 0.0f32;
    let mut best_block_size = None;

    for &b_u32 in &cfg.block_sizes {
        let b = b_u32 as usize;
        if b < 4 || b * 2 > w.min(h) {
            continue;
        }
        let tile = (b * 4).max(base_tile).min(w).min(h);
        let min_active_lines = if tile / b >= 3 { 3 } else { 2 };
        let stride = (tile / 2).max(16);

        let x_starts = axis_starts(w, tile, stride);
        let y_starts = axis_starts(h, tile, stride);

        let mut profiles = TileEdgeBuffers::new(tile);

        for &y0 in &y_starts {
            for &x0 in &x_starts {
                profiles.compute(&gx, &gy, w, x0, y0);

                let (best_x_ratio, best_x_eb, _) = best_axis_grid_phase(
                    &profiles.col_mean,
                    x0,
                    b,
                    min_active_lines,
                    cfg.min_boundary_contrast,
                );
                if best_x_ratio < 1.5 || best_x_eb < cfg.min_boundary_contrast {
                    continue;
                }

                let (best_y_ratio, best_y_eb, _) = best_axis_grid_phase(
                    &profiles.row_mean,
                    y0,
                    b,
                    min_active_lines,
                    cfg.min_boundary_contrast,
                );
                if best_y_eb >= cfg.min_boundary_contrast {
                    let combined_ratio = best_x_ratio.min(best_y_ratio);
                    if combined_ratio > best_ratio {
                        best_ratio = combined_ratio;
                        best_block_size = Some(b_u32);
                    }
                }
            }
        }
    }

    // 2. Local flat-block plateau density across 48x48 windows (4x4 micro-blocks).
    let stats = compute_microblock_stats(&y, w, h, cfg.plateau_mad_max);
    let (mw, mh) = (stats.mw, stats.mh);

    let win_cells = (cfg.plateau_window_size as usize / 4)
        .max(4)
        .min(mw)
        .min(mh);
    let win_stride = (win_cells / 2).max(2);
    let mut max_plateau_fraction = 0.0f32;
    let mut max_cluster_count = 0usize;

    let mx_starts = axis_starts(mw, win_cells, win_stride);
    let my_starts = axis_starts(mh, win_cells, win_stride);

    for &my0 in &my_starts {
        for &mx0 in &mx_starts {
            let mut x_steps = 0usize;
            let mut y_steps = 0usize;
            let mut active_cells = 0usize;
            let total_cells = win_cells * win_cells;

            for dy in 0..win_cells {
                for dx in 0..win_cells {
                    let idx = (my0 + dy) * mw + (mx0 + dx);
                    if !stats.flat[idx] {
                        continue;
                    }
                    let m = stats.means[idx];
                    let mut stepped = false;

                    if dx + 1 < win_cells {
                        let r_idx = idx + 1;
                        if stats.flat[r_idx]
                            && (m - stats.means[r_idx]).abs() > cfg.plateau_step_min
                        {
                            x_steps += 1;
                            stepped = true;
                        }
                    }
                    if dx > 0 {
                        let l_idx = idx - 1;
                        if stats.flat[l_idx]
                            && (m - stats.means[l_idx]).abs() > cfg.plateau_step_min
                        {
                            stepped = true;
                        }
                    }
                    if dy + 1 < win_cells {
                        let d_idx = idx + mw;
                        if stats.flat[d_idx]
                            && (m - stats.means[d_idx]).abs() > cfg.plateau_step_min
                        {
                            y_steps += 1;
                            stepped = true;
                        }
                    }
                    if dy > 0 {
                        let u_idx = idx - mw;
                        if stats.flat[u_idx]
                            && (m - stats.means[u_idx]).abs() > cfg.plateau_step_min
                        {
                            stepped = true;
                        }
                    }

                    if stepped {
                        active_cells += 1;
                    }
                }
            }

            // Require multi-directional flat-block checkerboard steps (avoids single cel-shaded edge).
            if x_steps >= 2 && y_steps >= 2 {
                let frac = (active_cells as f32) / (total_cells as f32);
                if frac > max_plateau_fraction {
                    max_plateau_fraction = frac;
                }
                if active_cells > max_cluster_count {
                    max_cluster_count = active_cells;
                }
            }
        }
    }

    let grid_triggered = best_ratio >= cfg.boundary_ratio_threshold;
    let plateau_triggered = max_cluster_count >= cfg.min_plateau_cluster
        && max_plateau_fraction >= cfg.plateau_fraction_threshold;
    let is_pixelated = grid_triggered || plateau_triggered;

    let reason = if grid_triggered && plateau_triggered {
        Some(format!(
            "grid+plateau mosaic detected (ratio={best_ratio:.2}, b={:?}, plateau={max_plateau_fraction:.3}, cluster={max_cluster_count})",
            best_block_size
        ))
    } else if grid_triggered {
        Some(format!(
            "periodic mosaic grid detected (ratio={best_ratio:.2} >= {:.2}, b={:?})",
            cfg.boundary_ratio_threshold, best_block_size
        ))
    } else if plateau_triggered {
        Some(format!(
            "flat-block plateau checkerboard detected (frac={max_plateau_fraction:.3}, cluster={max_cluster_count})"
        ))
    } else {
        None
    };

    MosaicAnalysis {
        is_already_pixelated: is_pixelated,
        blockiness_score: best_ratio,
        plateau_fraction: max_plateau_fraction,
        suspected_block_size: if grid_triggered {
            best_block_size
        } else {
            None
        },
        global_std: g_std,
        inter_frame_mad: None,
        reason,
    }
}

pub fn compute_inter_frame_mad(frames: &[RgbFrame]) -> Option<f32> {
    if frames.len() < 2 {
        return None;
    }
    let len = frames[0].data.len();
    if len == 0 || frames.iter().any(|f| f.data.len() != len) {
        return None;
    }
    let mut total_mad = 0.0f64;
    let pairs = frames.len() - 1;
    for t in 0..pairs {
        let a = &frames[t].data;
        let b = &frames[t + 1].data;
        let sum: u64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| u64::from(x.abs_diff(y)))
            .sum();
        total_mad += (sum as f64) / ((len as f64) * 255.0);
    }
    Some((total_mad / (pairs as f64)) as f32)
}

/// Evaluate whether a native-resolution decoded clip is clean (no pre-existing mosaic,
/// not blank/solid, and not static title-card when motion filtering is enabled).
pub fn is_clip_clean(frames: &[RgbFrame], cfg: &MosaicFilterConfig) -> (bool, MosaicAnalysis) {
    if frames.is_empty() {
        return (
            false,
            MosaicAnalysis {
                is_already_pixelated: true,
                blockiness_score: 0.0,
                plateau_fraction: 0.0,
                suspected_block_size: None,
                global_std: 0.0,
                inter_frame_mad: None,
                reason: Some("empty clip".to_string()),
            },
        );
    }

    let inter_mad = compute_inter_frame_mad(frames);
    if cfg.enable_motion_filter
        && let Some(mad) = inter_mad
        && mad < cfg.min_inter_frame_mad
    {
        return (
            false,
            MosaicAnalysis {
                is_already_pixelated: true,
                blockiness_score: 0.0,
                plateau_fraction: 0.0,
                suspected_block_size: None,
                global_std: 0.0,
                inter_frame_mad: Some(mad),
                reason: Some(format!(
                    "static clip (inter_frame_mad={mad:.5} < {:.5})",
                    cfg.min_inter_frame_mad
                )),
            },
        );
    }

    let mut max_score_clean: Option<MosaicAnalysis> = None;
    let center = frames.len() / 2;
    let frame_order = std::iter::once(center).chain((0..frames.len()).filter(|&i| i != center));

    for idx in frame_order {
        let mut analysis = analyze_frame_pixelation_with_config(&frames[idx], cfg);
        analysis.inter_frame_mad = inter_mad;
        if analysis.is_already_pixelated {
            return (false, analysis);
        }
        let replace = max_score_clean
            .as_ref()
            .is_none_or(|prev| analysis.blockiness_score > prev.blockiness_score);
        if replace {
            max_score_clean = Some(analysis);
        }
    }

    (
        true,
        max_score_clean.unwrap_or(MosaicAnalysis {
            is_already_pixelated: false,
            blockiness_score: 0.0,
            plateau_fraction: 0.0,
            suspected_block_size: None,
            global_std: 0.0,
            inter_frame_mad: inter_mad,
            reason: None,
        }),
    )
}

struct LumaFields<'a> {
    y: &'a [f32],
    gx: &'a [f32],
    gy: &'a [f32],
    w: usize,
    h: usize,
}

struct TileGridSpec {
    x0: usize,
    y0: usize,
    tile: usize,
    b: usize,
    ox: usize,
    oy: usize,
}

struct CellMaskGrid<'a> {
    active: &'a mut [bool],
    mw: usize,
    mh: usize,
}

fn mark_winning_grid_blocks(
    fields: &LumaFields<'_>,
    spec: &TileGridSpec,
    min_contrast: f32,
    mask: &mut CellMaskGrid<'_>,
) {
    let (w, h, tile, b) = (fields.w, fields.h, spec.tile, spec.b);
    let x1_lim = (spec.x0 + tile).min(w);
    let y1_lim = (spec.y0 + tile).min(h);
    let mut by = ((spec.y0 / b) * b + spec.oy).max(spec.y0.saturating_sub(b));
    while by + b <= y1_lim + b && by < y1_lim {
        let ys = by.max(spec.y0);
        let ye = (by + b).min(y1_lim);
        if ye > ys {
            let mut bx = ((spec.x0 / b) * b + spec.ox).max(spec.x0.saturating_sub(b));
            while bx + b <= x1_lim + b && bx < x1_lim {
                let xs = bx.max(spec.x0);
                let xe = (bx + b).min(x1_lim);
                if xe > xs {
                    let count = ((ye - ys) * (xe - xs)) as f32;
                    let mut sum = 0.0f32;
                    for py in ys..ye {
                        let off = py * w;
                        for px in xs..xe {
                            sum += fields.y[off + px];
                        }
                    }
                    let mean = sum / count;
                    let mut mad = 0.0f32;
                    for py in ys..ye {
                        let off = py * w;
                        for px in xs..xe {
                            mad += (fields.y[off + px] - mean).abs();
                        }
                    }
                    mad /= count;

                    if mad <= 0.025 {
                        let mut edge_hits = 0usize;
                        if bx > 0 {
                            let mut s = 0.0f32;
                            for py in ys..ye {
                                s += fields.gx[py * w + bx];
                            }
                            if (s / ((ye - ys) as f32)) >= min_contrast {
                                edge_hits += 1;
                            }
                        }
                        if bx + b < w {
                            let mut s = 0.0f32;
                            for py in ys..ye {
                                s += fields.gx[py * w + (bx + b)];
                            }
                            if (s / ((ye - ys) as f32)) >= min_contrast {
                                edge_hits += 1;
                            }
                        }
                        if by > 0 {
                            let mut s = 0.0f32;
                            let row = by * w;
                            for px in xs..xe {
                                s += fields.gy[row + px];
                            }
                            if (s / ((xe - xs) as f32)) >= min_contrast {
                                edge_hits += 1;
                            }
                        }
                        if by + b < h {
                            let mut s = 0.0f32;
                            let row = (by + b) * w;
                            for px in xs..xe {
                                s += fields.gy[row + px];
                            }
                            if (s / ((xe - xs) as f32)) >= min_contrast {
                                edge_hits += 1;
                            }
                        }

                        if edge_hits >= 2 {
                            let mx0 = (xs / 4).min(mask.mw.saturating_sub(1));
                            let mx1 = ((xe - 1) / 4).min(mask.mw.saturating_sub(1));
                            let my0 = (ys / 4).min(mask.mh.saturating_sub(1));
                            let my1 = ((ye - 1) / 4).min(mask.mh.saturating_sub(1));
                            for my in my0..=my1 {
                                for mx in mx0..=mx1 {
                                    mask.active[my * mask.mw + mx] = true;
                                }
                            }
                        }
                    }
                }
                bx += b;
            }
        }
        by += b;
    }
}

fn morph_cells(grid: &[bool], mw: usize, mh: usize, radius: usize, dilate: bool) -> Vec<bool> {
    if radius == 0 || mw == 0 || mh == 0 {
        return grid.to_vec();
    }
    let r = radius as isize;
    let mut out = vec![!dilate; mw * mh];
    for my in 0..mh {
        for mx in 0..mw {
            let mut acc = !dilate;
            let ys = (my as isize - r).max(0) as usize;
            let ye = (my as isize + r).min(mh as isize - 1) as usize;
            let xs = (mx as isize - r).max(0) as usize;
            let xe = (mx as isize + r).min(mw as isize - 1) as usize;
            'outer: for ny in ys..=ye {
                for nx in xs..=xe {
                    let v = grid[ny * mw + nx];
                    if v == dilate {
                        acc = dilate;
                        break 'outer;
                    }
                }
            }
            out[my * mw + mx] = acc;
        }
    }
    out
}

fn separable_box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut horiz = vec![0.0f32; w * h];
    let r = radius as isize;
    for y in 0..h {
        let off = y * w;
        for x in 0..w {
            let xs = (x as isize - r).max(0) as usize;
            let xe = (x as isize + r).min(w as isize - 1) as usize;
            let mut sum = 0.0f32;
            for ix in xs..=xe {
                sum += src[off + ix];
            }
            horiz[off + x] = sum / ((xe - xs + 1) as f32);
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let ys = (y as isize - r).max(0) as usize;
        let ye = (y as isize + r).min(h as isize - 1) as usize;
        let inv = 1.0 / ((ye - ys + 1) as f32);
        for x in 0..w {
            let mut sum = 0.0f32;
            for iy in ys..=ye {
                sum += horiz[iy * w + x];
            }
            out[y * w + x] = sum * inv;
        }
    }
    out
}

/// Detect localized mosaic regions on a single frame and return `[H * W]` soft mask in `[0.0, 1.0]`.
pub fn detect_mosaic_mask(frame: &RgbFrame, cfg: &MosaicFilterConfig, pad_px: usize) -> Vec<f32> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 16 || h < 16 || frame.data.len() != w * h * 3 {
        return vec![0.0; w.saturating_mul(h)];
    }

    let y = compute_luminance(frame);
    if luma_std(&y) < cfg.min_global_std {
        return vec![0.0; w * h];
    }

    let (gx, gy) = compute_gradients_xy(&y, w, h);
    let stats = compute_microblock_stats(&y, w, h, cfg.plateau_mad_max);
    let (mw, mh) = (stats.mw, stats.mh);
    if mw == 0 || mh == 0 {
        return vec![0.0; w * h];
    }

    let mut active_cells = vec![false; mw * mh];

    // 1. Mark periodic grid-aligned flat blocks across winning tiles.
    let base_tile = (cfg.tile_size as usize).min(w).min(h).max(16);
    for &b_u32 in &cfg.block_sizes {
        let b = b_u32 as usize;
        if b < 4 || b * 2 > w.min(h) {
            continue;
        }
        let tile = (b * 4).max(base_tile).min(w).min(h);
        let min_active_lines = if tile / b >= 3 { 3 } else { 2 };
        let stride = (tile / 2).max(16);
        let x_starts = axis_starts(w, tile, stride);
        let y_starts = axis_starts(h, tile, stride);
        let mut profiles = TileEdgeBuffers::new(tile);

        for &y0 in &y_starts {
            for &x0 in &x_starts {
                profiles.compute(&gx, &gy, w, x0, y0);

                let (best_x_ratio, best_x_eb, ox) = best_axis_grid_phase(
                    &profiles.col_mean,
                    x0,
                    b,
                    min_active_lines,
                    cfg.min_boundary_contrast,
                );
                if best_x_ratio < cfg.boundary_ratio_threshold
                    || best_x_eb < cfg.min_boundary_contrast
                {
                    continue;
                }
                let (best_y_ratio, best_y_eb, oy) = best_axis_grid_phase(
                    &profiles.row_mean,
                    y0,
                    b,
                    min_active_lines,
                    cfg.min_boundary_contrast,
                );
                if best_y_ratio >= cfg.boundary_ratio_threshold
                    && best_y_eb >= cfg.min_boundary_contrast
                {
                    let fields = LumaFields {
                        y: &y,
                        gx: &gx,
                        gy: &gy,
                        w,
                        h,
                    };
                    let spec = TileGridSpec {
                        x0,
                        y0,
                        tile,
                        b,
                        ox,
                        oy,
                    };
                    let mut mask_grid = CellMaskGrid {
                        active: &mut active_cells,
                        mw,
                        mh,
                    };
                    mark_winning_grid_blocks(
                        &fields,
                        &spec,
                        cfg.min_boundary_contrast,
                        &mut mask_grid,
                    );
                }
            }
        }
    }

    // 2. Mark flat stepped micro-blocks in plateau-triggered windows.
    let win_cells = (cfg.plateau_window_size as usize / 4)
        .max(4)
        .min(mw)
        .min(mh);
    let win_stride = (win_cells / 2).max(2);
    let mx_starts = axis_starts(mw, win_cells, win_stride);
    let my_starts = axis_starts(mh, win_cells, win_stride);
    let mut win_stepped = vec![false; win_cells * win_cells];

    for &my0 in &my_starts {
        for &mx0 in &mx_starts {
            win_stepped.fill(false);
            let mut x_steps = 0usize;
            let mut y_steps = 0usize;
            let mut active_cnt = 0usize;
            for dy in 0..win_cells {
                for dx in 0..win_cells {
                    let idx = (my0 + dy) * mw + (mx0 + dx);
                    if !stats.flat[idx] {
                        continue;
                    }
                    let m = stats.means[idx];
                    let mut stepped = false;
                    if dx + 1 < win_cells {
                        let r = idx + 1;
                        if stats.flat[r] && (m - stats.means[r]).abs() > cfg.plateau_step_min {
                            x_steps += 1;
                            stepped = true;
                        }
                    }
                    if dx > 0 {
                        let l = idx - 1;
                        if stats.flat[l] && (m - stats.means[l]).abs() > cfg.plateau_step_min {
                            stepped = true;
                        }
                    }
                    if dy + 1 < win_cells {
                        let d = idx + mw;
                        if stats.flat[d] && (m - stats.means[d]).abs() > cfg.plateau_step_min {
                            y_steps += 1;
                            stepped = true;
                        }
                    }
                    if dy > 0 {
                        let u = idx - mw;
                        if stats.flat[u] && (m - stats.means[u]).abs() > cfg.plateau_step_min {
                            stepped = true;
                        }
                    }
                    if stepped {
                        win_stepped[dy * win_cells + dx] = true;
                        active_cnt += 1;
                    }
                }
            }
            let frac = (active_cnt as f32) / ((win_cells * win_cells) as f32);
            if x_steps >= 2
                && y_steps >= 2
                && active_cnt >= cfg.min_plateau_cluster
                && frac >= cfg.plateau_fraction_threshold
            {
                for dy in 0..win_cells {
                    for dx in 0..win_cells {
                        if win_stepped[dy * win_cells + dx] {
                            active_cells[(my0 + dy) * mw + (mx0 + dx)] = true;
                        }
                    }
                }
            }
        }
    }

    if !active_cells.iter().any(|&v| v) {
        return vec![0.0; w * h];
    }

    // 1-cell morphological closing + pad_px dilation + separable 3px outer feathering.
    let dilated1 = morph_cells(&active_cells, mw, mh, 1, true);
    let closed = morph_cells(&dilated1, mw, mh, 1, false);
    let pad_cells = pad_px.div_ceil(4);
    let padded = morph_cells(&closed, mw, mh, pad_cells, true);

    let mut raw_mask = vec![0.0f32; w * h];
    for py in 0..h {
        let my = (py / 4).min(mh - 1);
        for px in 0..w {
            let mx = (px / 4).min(mw - 1);
            if padded[my * mw + mx] {
                raw_mask[py * w + px] = 1.0;
            }
        }
    }
    let blurred = separable_box_blur(&raw_mask, w, h, 3);
    for py in 0..h {
        let my = (py / 4).min(mh - 1);
        for px in 0..w {
            let mx = (px / 4).min(mw - 1);
            let idx = py * w + px;
            if closed[my * mw + mx] {
                raw_mask[idx] = 1.0;
            } else {
                raw_mask[idx] = blurred[idx].clamp(0.0, 1.0);
            }
        }
    }
    raw_mask
}

/// Detect localized mosaic masks across frames with 1-frame temporal max-dilation to avoid flicker.
pub fn detect_mosaic_masks_temporal(
    frames: &[RgbFrame],
    cfg: &MosaicFilterConfig,
    pad_px: usize,
) -> Vec<Vec<f32>> {
    let per_frame: Vec<Vec<f32>> = frames
        .iter()
        .map(|f| detect_mosaic_mask(f, cfg, pad_px))
        .collect();
    if per_frame.len() <= 1 {
        return per_frame;
    }

    let n = per_frame.len();
    let has_any: Vec<bool> = per_frame
        .iter()
        .map(|m| m.iter().any(|&v| v > 0.0))
        .collect();
    let mut out = Vec::with_capacity(n);
    for t in 0..n {
        let t0 = t.saturating_sub(1);
        let t1 = (t + 1).min(n - 1);
        if !(t0..=t1).any(|k| has_any[k]) {
            out.push(per_frame[t].clone());
            continue;
        }
        let mut combined = per_frame[t].clone();
        for k in t0..=t1 {
            if k == t || !has_any[k] {
                continue;
            }
            for (dst, &src) in combined.iter_mut().zip(per_frame[k].iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
        }
        out.push(combined);
    }
    out
}
