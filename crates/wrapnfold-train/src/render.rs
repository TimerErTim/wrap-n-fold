use anyhow::{Context, Result};
use wrapnfold_model::metrics::{align_coords, principal_axes};

const PANEL_SIZE: usize = 512;
const WIDTH: usize = PANEL_SIZE * 2;
const HEIGHT: usize = PANEL_SIZE;
const MARGIN: f32 = 32.0;

#[derive(Debug, Clone)]
pub struct RenderedImage {
    pub width: u32,
    pub height: u32,
    pub png_bytes: Vec<u8>,
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    (a as f32 + (b as f32 - a as f32) * t).round().clamp(0.0, 255.0) as u8
}

/// Blends foreground color toward white based on normalized depth (`0` = front, `1` = back).
fn depth_shade(rgb: [u8; 3], depth01: f32) -> [u8; 3] {
    let fog = (depth01.clamp(0.0, 1.0)) * 0.55;
    [
        lerp_u8(rgb[0], 255, fog),
        lerp_u8(rgb[1], 255, fog),
        lerp_u8(rgb[2], 255, fog),
    ]
}

fn pred_gradient(t: f32) -> [u8; 3] {
    // Deep orange (N-term) -> crimson/red (C-term) — high contrast on white background.
    [
        lerp_u8(230, 185, t),
        lerp_u8(125, 28, t),
        lerp_u8(10, 45, t),
    ]
}

#[allow(clippy::too_many_arguments)]
fn draw_sphere(
    rgb: &mut [u8],
    zbuf: &mut [f32],
    x_off: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    radius: f32,
    base_color: [u8; 3],
) {
    let min_x = (cx - radius).floor().max(0.0) as usize;
    let max_x = ((cx + radius).ceil() as usize).min(PANEL_SIZE - 1);
    let min_y = (cy - radius).floor().max(0.0) as usize;
    let max_y = ((cy + radius).ceil() as usize).min(HEIGHT - 1);
    let r2 = radius * radius;

    for y in min_y..=max_y {
        let dy = y as f32 - cy;
        for x in min_x..=max_x {
            let dx = x as f32 - cx;
            let d2 = dx * dx + dy * dy;
            if d2 > r2 {
                continue;
            }
            let nz = (1.0 - d2 / r2).max(0.0).sqrt();
            // Subtle directional shading from top-left for 3D readability.
            let light = (0.68 + 0.32 * (nz * 0.7 - (dx / radius) * 0.35 - (dy / radius) * 0.35))
                .clamp(0.45, 1.0);
            let z = cz + nz * 0.02;
            let idx = y * WIDTH + (x_off + x);
            if z > zbuf[idx] {
                zbuf[idx] = z;
                let base = idx * 3;
                rgb[base] = (base_color[0] as f32 * light).round().clamp(0.0, 255.0) as u8;
                rgb[base + 1] = (base_color[1] as f32 * light).round().clamp(0.0, 255.0) as u8;
                rgb[base + 2] = (base_color[2] as f32 * light).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_trace(
    rgb: &mut [u8],
    zbuf: &mut [f32],
    x_off: usize,
    pts: &[[f32; 3]],
    axis_x: [f32; 3],
    axis_y: [f32; 3],
    axis_z: [f32; 3],
    scale: f32,
    z_min: f32,
    z_span: f32,
    radius: f32,
    color_fn: impl Fn(f32) -> [u8; 3],
) {
    if pts.is_empty() {
        return;
    }
    let half = PANEL_SIZE as f32 * 0.5;
    let proj: Vec<[f32; 3]> = pts
        .iter()
        .map(|&p| {
            let px = half + dot(p, axis_x) * scale;
            let py = half - dot(p, axis_y) * scale;
            let pz = (dot(p, axis_z) - z_min) / z_span;
            [px, py, pz]
        })
        .collect();

    let denom = (pts.len().saturating_sub(1)).max(1) as f32;
    for i in 0..proj.len().saturating_sub(1) {
        let a = proj[i];
        let b = proj[i + 1];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let dist = (dx * dx + dy * dy).sqrt();
        let steps = (dist / 1.0).ceil().max(1.0) as usize;
        let t0 = i as f32 / denom;
        let t1 = (i + 1) as f32 / denom;
        for s in 0..=steps {
            let f = s as f32 / steps as f32;
            let cx = a[0] + dx * f;
            let cy = a[1] + dy * f;
            let cz = a[2] + (b[2] - a[2]) * f;
            let c = depth_shade(color_fn(t0 + (t1 - t0) * f), 1.0 - cz);
            draw_sphere(rgb, zbuf, x_off, cx, cy, cz, radius * 0.78, c);
        }
    }

    for (i, &p) in proj.iter().enumerate() {
        let c = depth_shade(color_fn(i as f32 / denom), 1.0 - p[2]);
        draw_sphere(rgb, zbuf, x_off, p[0], p[1], p[2], radius, c);
    }
}

/// Renders Kabsch-aligned predicted Cα trace (orange→crimson) over ground-truth target
/// (muted slate-teal) onto a white-background `1024×512` PNG showing front (`PC1×PC2`)
/// and side (`PC1×PC3`) PCA views.
pub fn render_backbone_overlay_png(
    pred_ca: &[[f32; 3]],
    target_ca: &[[f32; 3]],
) -> Result<RenderedImage> {
    let (aligned_pred, centered_target) = align_coords(pred_ca, target_ca);
    let axes = principal_axes(&centered_target);
    let [pc1, pc2, pc3] = axes;

    let mut rgb = vec![255u8; WIDTH * HEIGHT * 3];
    let mut zbuf = vec![f32::NEG_INFINITY; WIDTH * HEIGHT];

    // Subtle divider line between front and side panels.
    for y in 0..HEIGHT {
        let base = (y * WIDTH + PANEL_SIZE) * 3;
        rgb[base] = 225;
        rgb[base + 1] = 228;
        rgb[base + 2] = 232;
    }

    if !centered_target.is_empty() {
        let max_extent = centered_target
            .iter()
            .chain(aligned_pred.iter())
            .flat_map(|&p| [dot(p, pc1).abs(), dot(p, pc2).abs(), dot(p, pc3).abs()])
            .fold(1.0f32, f32::max);
        let scale = (PANEL_SIZE as f32 * 0.5 - MARGIN) / max_extent;

        let render_panel = |rgb: &mut [u8],
                            zbuf: &mut [f32],
                            x_off: usize,
                            ax: [f32; 3],
                            ay: [f32; 3],
                            az: [f32; 3]| {
            let mut z_min = f32::INFINITY;
            let mut z_max = f32::NEG_INFINITY;
            for &p in centered_target.iter().chain(aligned_pred.iter()) {
                let z = dot(p, az);
                z_min = z_min.min(z);
                z_max = z_max.max(z);
            }
            let z_span = (z_max - z_min).max(1e-3);

            // Target: muted slate/teal-gray
            draw_trace(rgb, zbuf, x_off, &centered_target, ax, ay, az, scale, z_min, z_span, 3.6, |_| {
                [88, 128, 146]
            });
            // Prediction: high-contrast orange -> crimson N->C gradient
            draw_trace(
                rgb,
                zbuf,
                x_off,
                &aligned_pred,
                ax,
                ay,
                az,
                scale,
                z_min,
                z_span,
                3.6,
                pred_gradient,
            );
        };

        render_panel(&mut rgb, &mut zbuf, 0, pc1, pc2, pc3);
        render_panel(&mut rgb, &mut zbuf, PANEL_SIZE, pc1, pc3, pc2);
    }

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, WIDTH as u32, HEIGHT as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().context("Failed to write PNG header")?;
        writer
            .write_image_data(&rgb)
            .context("Failed to write PNG image data")?;
    }

    Ok(RenderedImage {
        width: WIDTH as u32,
        height: HEIGHT as u32,
        png_bytes,
    })
}
