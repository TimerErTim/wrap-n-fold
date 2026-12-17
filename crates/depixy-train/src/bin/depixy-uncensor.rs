use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::{Parser, ValueEnum};
use depixy_data::MosaicFilterConfig;
use depixy_model::DepixyModelConfig;
use depixy_train::{InferConfig, MaskMode, run_video_uncensor};

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum MaskModeArg {
    Auto,
    Full,
    Rect,
}

fn parse_mask_rect(raw: &str) -> Result<(usize, usize, usize, usize), String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err(format!(
            "invalid --mask-rect '{raw}': expected 'X,Y,W,H' (4 comma-separated non-negative integers)"
        ));
    }
    let parse_one = |s: &str| {
        s.parse::<usize>()
            .map_err(|_| format!("invalid integer '{s}' in --mask-rect '{raw}'"))
    };
    let x = parse_one(parts[0])?;
    let y = parse_one(parts[1])?;
    let w = parse_one(parts[2])?;
    let h = parse_one(parts[3])?;
    if w == 0 || h == 0 {
        return Err(format!("--mask-rect '{raw}' width and height must be > 0"));
    }
    Ok((x, y, w, h))
}

#[derive(Parser, Debug)]
#[command(
    name = "depixy-uncensor",
    about = "Depixelize/uncensor a movie file using a trained DepixyNet checkpoint"
)]
struct UncensorArgs {
    /// Checkpoint file (e.g. out/checkpoints/quality/model_best.bpk) or checkpoint directory.
    #[arg(short = 'c', long)]
    checkpoint: PathBuf,

    /// Input pixelated movie file.
    #[arg(short = 'i', long)]
    input: PathBuf,

    /// Uncensored output movie file.
    #[arg(short = 'o', long)]
    output: PathBuf,

    /// Spatial masking strategy ('auto' mosaic detection, 'full' frame, or explicit 'rect').
    #[arg(long, value_enum, default_value_t = MaskModeArg::Auto)]
    mask_mode: MaskModeArg,

    /// Explicit mask box 'X,Y,W,H' (required when --mask-mode=rect).
    #[arg(long, value_parser = parse_mask_rect)]
    mask_rect: Option<(usize, usize, usize, usize)>,

    /// Padding pixels around detected or explicit masks.
    #[arg(long, default_value_t = 12)]
    mask_pad: usize,

    /// Consecutive frames processed per temporal sliding window.
    #[arg(long, default_value_t = 5)]
    window_frames: usize,

    /// Overlapping frames cross-faded between adjacent temporal windows.
    #[arg(long, default_value_t = 2)]
    temporal_overlap: usize,

    /// Spatial tile width & height (must be >= 64 and divisible by 8).
    #[arg(long, default_value_t = 384)]
    tile_size: usize,

    /// Spatial overlap between adjacent tiles in pixels (divisible by 8).
    #[arg(long, default_value_t = 48)]
    tile_overlap: usize,

    /// Optional pre-inference spatial scale factor in [0.1, 1.0].
    #[arg(long, default_value_t = 1.0)]
    process_scale: f32,

    /// Output ffmpeg video encoder ('auto', 'libx264', 'libopenh264', 'libsvtav1', 'mpeg4', 'ffv1').
    #[arg(long, default_value = "auto")]
    video_codec: String,

    /// Output quality / CRF target (lower = higher bitrate/quality).
    #[arg(long, default_value_t = 18)]
    crf: u8,

    /// Encoder speed preset (used when encoder supports -preset, e.g. libx264).
    #[arg(long, default_value = "medium")]
    preset: String,

    /// Audio stream handling ('auto', 'copy', 'none', or explicit codec like 'aac').
    #[arg(long, default_value = "auto")]
    audio_codec: String,

    /// Optional limit on total input frames to process.
    #[arg(long)]
    max_frames: Option<usize>,

    /// Disable FP16 mixed-precision inference on CUDA.
    #[arg(long)]
    no_amp: bool,

    /// Suppress progress bar output on stderr.
    #[arg(long)]
    no_progress: bool,

    /// Fallback base channels C0 if checkpoint lacks sibling meta_*.json.
    #[arg(long)]
    base_channels: Option<usize>,

    /// Fallback bottleneck temporal block count if checkpoint lacks sibling meta_*.json.
    #[arg(long)]
    num_temporal_blocks: Option<usize>,
}

fn main() -> Result<()> {
    let args = UncensorArgs::parse();

    let mask_mode = match args.mask_mode {
        MaskModeArg::Auto => MaskMode::Auto {
            pad_px: args.mask_pad,
            filter_cfg: MosaicFilterConfig::default(),
        },
        MaskModeArg::Full => MaskMode::Full,
        MaskModeArg::Rect => {
            let Some((x, y, w, h)) = args.mask_rect else {
                bail!("--mask-rect X,Y,W,H is required when --mask-mode=rect");
            };
            MaskMode::Rect {
                x,
                y,
                w,
                h,
                feather_px: args.mask_pad,
            }
        }
    };

    let fallback_model_config =
        if args.base_channels.is_some() || args.num_temporal_blocks.is_some() {
            let mut model_cfg = DepixyModelConfig::default();
            if let Some(c) = args.base_channels {
                model_cfg = model_cfg.with_base_channels(c);
            }
            if let Some(n) = args.num_temporal_blocks {
                model_cfg = model_cfg.with_num_temporal_blocks(n);
            }
            Some(model_cfg)
        } else {
            None
        };

    let cfg = InferConfig {
        checkpoint: args.checkpoint,
        fallback_model_config,
        input: args.input,
        output: args.output,
        amp_f16: cfg!(feature = "cuda") && !args.no_amp,
        mask_mode,
        window_frames: args.window_frames,
        temporal_overlap: args.temporal_overlap,
        tile_size: args.tile_size,
        tile_overlap: args.tile_overlap,
        process_scale: args.process_scale,
        video_codec: args.video_codec,
        crf: args.crf,
        preset: args.preset,
        audio_codec: args.audio_codec,
        max_frames: args.max_frames,
        show_progress: !args.no_progress,
    };

    let stats = {
        #[cfg(feature = "cuda")]
        {
            use burn::backend::{Cuda, cuda::CudaDevice};
            let device = CudaDevice::default();
            run_video_uncensor::<Cuda>(&cfg, &device)?
        }
        #[cfg(not(feature = "cuda"))]
        {
            use burn::backend::{Flex, flex::FlexDevice};
            let device = FlexDevice;
            run_video_uncensor::<Flex>(&cfg, &device)?
        }
    };

    let fps = if stats.elapsed_sec > 0.0 {
        (stats.total_frames as f64) / stats.elapsed_sec
    } else {
        0.0
    };
    println!(
        "checkpoint_step={} total_frames={} processed_frames={} passthrough_frames={} tiles_evaluated={} elapsed_sec={:.2} fps={:.2} resolution={}x{} output='{}'",
        stats.checkpoint_step,
        stats.total_frames,
        stats.processed_frames,
        stats.passthrough_frames,
        stats.tiles_evaluated,
        stats.elapsed_sec,
        fps,
        stats.width,
        stats.height,
        stats.output_path.display()
    );
    Ok(())
}
