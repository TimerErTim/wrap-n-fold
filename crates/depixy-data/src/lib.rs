//! Video data pipeline, mosaic filtering, synthetic pixelation, and anime augmentations.

pub mod augment;
pub mod cache;
pub mod degrade;
pub mod discovery;
pub mod loader;
pub mod mosaic_detect;
pub mod video;

use std::path::PathBuf;
use thiserror::Error;

pub use augment::{AugmentConfig, augment_clip};
pub use cache::{
    CacheBuildStats, ClipCacheIndex, build_clip_cache, compute_scene_bucket,
    downscale_frames_short_side, parse_clip_scene_meta, read_cached_clip, write_cached_clip,
};
pub use degrade::{DegradeConfig, DegradedClip, RegionShape, degrade_clip};
pub use discovery::{
    CANONICAL_DATASET_DIR, FALLBACK_LOCAL_DIR, FALLBACK_NAS_DIR, VideoIndex, resolve_dataset_dir,
    series_group_id, video_series_key,
};
pub use loader::{
    ClipBatchData, ClipBatchLoader, DataLoaderConfig, SyntheticClipSource,
    build_fixed_cached_val_batch, build_fixed_cached_val_batches, build_fixed_synthetic_val_batch,
    build_fixed_synthetic_val_batches, build_fixed_val_batch, build_fixed_val_batches,
};
pub use mosaic_detect::{
    MosaicAnalysis, MosaicFilterConfig, analyze_frame_pixelation,
    analyze_frame_pixelation_with_config, detect_mosaic_mask, detect_mosaic_masks_temporal,
    is_clip_clean,
};
pub use video::{
    RgbFrame, VideoEncodeConfig, VideoFrameReader, VideoFrameWriter, VideoMeta, VideoProbeCache,
    decode_clip_native, probe_video, sample_clip_start_sec,
};

#[derive(Debug, Error)]
pub enum DataError {
    #[error("dataset directory not found: {0}")]
    DatasetNotFound(String),

    #[error("no supported video files found under {0}")]
    NoVideosFound(PathBuf),

    #[error("ffprobe failed for {path}: {reason}")]
    ProbeFailed { path: PathBuf, reason: String },

    #[error("ffmpeg decode failed for {path}: {reason}")]
    DecodeFailed { path: PathBuf, reason: String },

    #[error("failed to sample a clean, decodable clip after {attempts} attempts")]
    NoCleanClipFound { attempts: usize },

    #[error("invalid clip or frame configuration: {0}")]
    InvalidConfig(String),

    #[error("image encode/decode error: {0}")]
    Image(String),

    #[error("data loader prefetch channel closed")]
    ChannelClosed,

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
