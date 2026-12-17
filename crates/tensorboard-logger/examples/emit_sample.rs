use std::env;
use std::process;
use tensorboard_logger::{RgbImage, TensorBoardLogger, build_depixy_comparison_grid};

fn gradient_frame(w: u32, h: u32, tint: [u8; 3]) -> RgbImage {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let fx = (x * 255 / w.max(1)) as u8;
            let fy = (y * 255 / h.max(1)) as u8;
            data.push(tint[0].saturating_add(fx / 2));
            data.push(tint[1].saturating_add(fy / 2));
            data.push(tint[2]);
        }
    }
    RgbImage::new(w, h, data).expect("valid frame")
}

fn main() {
    let out_dir = env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: emit_sample <out_dir>");
        process::exit(2);
    });

    let mut logger = TensorBoardLogger::new(&out_dir).expect("create logger");
    logger.log_scalar("train/loss_total", 0.75, 0);
    logger.log_scalar("train/loss_total", 0.35, 10);
    logger.log_scalar("val/psnr_masked_pred", 28.5, 10);
    logger.log_text("run/info", "tensorboard-logger M2 sample", 0);
    logger.log_histogram("weights/stem", &[-0.5, -0.1, 0.0, 0.1, 0.5], 10);

    let inputs = vec![
        gradient_frame(16, 12, [100, 20, 20]),
        gradient_frame(16, 12, [120, 30, 30]),
    ];
    let targets = vec![
        gradient_frame(16, 12, [20, 100, 20]),
        gradient_frame(16, 12, [30, 120, 30]),
    ];
    let preds = vec![
        gradient_frame(16, 12, [20, 20, 100]),
        gradient_frame(16, 12, [30, 30, 120]),
    ];
    let masks = vec![vec![0.8f32; 16 * 12], vec![0.4f32; 16 * 12]];

    let grid = build_depixy_comparison_grid(&inputs, &targets, &preds, Some(&masks));
    logger
        .log_rgb_image("val/depixy_sample", &grid, 10)
        .expect("log rgb image");
    logger.flush_checked().expect("flush");
    println!("WROTE {}x{}", grid.width, grid.height);
}
