//! RGB image container and depixelization comparison-grid renderer.

/// Packed 8-bit RGB image (`data.len() == width * height * 3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbImage {
    /// Create a new [`RgbImage`], validating that `data.len() == width * height * 3`.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> std::io::Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "image dimensions overflow",
                )
            })?;
        if width == 0 || height == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "image width and height must be non-zero",
            ));
        }
        if data.len() != expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "rgb buffer length mismatch: expected {expected} bytes for {width}x{height}, got {}",
                    data.len()
                ),
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub(crate) fn validate(&self) -> std::io::Result<()> {
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "image dimensions overflow",
                )
            })?;
        if self.width == 0 || self.height == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "image width and height must be non-zero",
            ));
        }
        if self.data.len() != expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "rgb buffer length mismatch: expected {expected} bytes for {}x{}, got {}",
                    self.width,
                    self.height,
                    self.data.len()
                ),
            ));
        }
        Ok(())
    }
}

/// Renders a side-by-side RGB grid for `T` frames:
/// rows = frames `t = 0..T-1`, cols = `[Input | Target | Prediction]` or
/// `[Input | Target | Prediction | Mask]` when `masks` is `Some`.
///
/// Draws a 2px separator border between columns and rows.
pub fn build_depixy_comparison_grid(
    inputs: &[RgbImage],
    targets: &[RgbImage],
    predictions: &[RgbImage],
    masks: Option<&[Vec<f32>]>,
) -> RgbImage {
    let rows = inputs.len();
    assert_eq!(
        targets.len(),
        rows,
        "targets length ({}) must match inputs length ({rows})",
        targets.len()
    );
    assert_eq!(
        predictions.len(),
        rows,
        "predictions length ({}) must match inputs length ({rows})",
        predictions.len()
    );
    if let Some(m) = masks {
        assert_eq!(
            m.len(),
            rows,
            "masks length ({}) must match inputs length ({rows})",
            m.len()
        );
    }

    if rows == 0 {
        return RgbImage {
            width: 0,
            height: 0,
            data: Vec::new(),
        };
    }

    let frame_w = inputs[0].width as usize;
    let frame_h = inputs[0].height as usize;
    assert!(
        frame_w > 0 && frame_h > 0,
        "frame dimensions must be non-zero"
    );
    let expected_bytes = frame_w * frame_h * 3;
    let expected_pixels = frame_w * frame_h;

    for (t, ((inp, tgt), pred)) in inputs
        .iter()
        .zip(targets.iter())
        .zip(predictions.iter())
        .enumerate()
    {
        for (name, img) in [("input", inp), ("target", tgt), ("prediction", pred)] {
            assert_eq!(
                (img.width as usize, img.height as usize),
                (frame_w, frame_h),
                "{name} frame {t} dimensions ({}x{}) do not match {frame_w}x{frame_h}",
                img.width,
                img.height
            );
            assert_eq!(
                img.data.len(),
                expected_bytes,
                "{name} frame {t} data length ({}) != {expected_bytes}",
                img.data.len()
            );
        }
        if let Some(m) = masks {
            assert_eq!(
                m[t].len(),
                expected_pixels,
                "mask frame {t} length ({}) != {expected_pixels}",
                m[t].len()
            );
        }
    }

    const BORDER_PX: usize = 2;
    const BORDER_RGB: [u8; 3] = [32, 32, 32];

    let cols = if masks.is_some() { 4 } else { 3 };
    let grid_w = cols * frame_w + (cols - 1) * BORDER_PX;
    let grid_h = rows * frame_h + (rows - 1) * BORDER_PX;

    let mut data = Vec::with_capacity(grid_w * grid_h * 3);
    for _ in 0..(grid_w * grid_h) {
        data.extend_from_slice(&BORDER_RGB);
    }

    for row in 0..rows {
        let y0 = row * (frame_h + BORDER_PX);
        let panels = [&inputs[row], &targets[row], &predictions[row]];
        for (col, panel) in panels.iter().enumerate() {
            let x0 = col * (frame_w + BORDER_PX);
            blit_rgb(&mut data, grid_w, x0, y0, panel);
        }
        if let Some(m) = masks {
            let x0 = 3 * (frame_w + BORDER_PX);
            blit_mask(&mut data, grid_w, x0, y0, frame_w, frame_h, &m[row]);
        }
    }

    RgbImage {
        width: grid_w as u32,
        height: grid_h as u32,
        data,
    }
}

fn blit_rgb(dst: &mut [u8], dst_w: usize, x0: usize, y0: usize, src: &RgbImage) {
    let w = src.width as usize;
    let h = src.height as usize;
    let row_bytes = w * 3;
    for y in 0..h {
        let dst_off = ((y0 + y) * dst_w + x0) * 3;
        let src_off = y * row_bytes;
        dst[dst_off..dst_off + row_bytes].copy_from_slice(&src.data[src_off..src_off + row_bytes]);
    }
}

fn blit_mask(dst: &mut [u8], dst_w: usize, x0: usize, y0: usize, w: usize, h: usize, mask: &[f32]) {
    for y in 0..h {
        let dst_row_off = ((y0 + y) * dst_w + x0) * 3;
        let src_row_off = y * w;
        for x in 0..w {
            let v = (mask[src_row_off + x].clamp(0.0, 1.0) * 255.0).round() as u8;
            let px = dst_row_off + x * 3;
            dst[px] = v;
            dst[px + 1] = v;
            dst[px + 2] = v;
        }
    }
}
