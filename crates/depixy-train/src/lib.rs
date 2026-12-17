//! Training, checkpointing, and validation utilities for `depixy`.

pub mod checkpoint;
pub mod infer;
pub mod trainer;
pub mod verify;

pub use checkpoint::{
    CheckpointMeta, CheckpointPaths, ResumeTarget, checkpoint_paths, list_complete_checkpoints,
    load_checkpoint, load_model_for_validation, load_model_from_path, prune_old_checkpoints,
    resolve_checkpoint, save_best_model, save_checkpoint, valid_model,
};
pub use infer::{InferConfig, InferStats, MaskMode, run_video_uncensor};
pub use trainer::{
    TrainConfig, TrainRunOutcome, ValidationSummary, clip_batch_to_tensors, compute_lr,
    mask_5d_to_frames, run_training, tensor_5d_to_rgb_frames,
};
pub use verify::{
    ValidateConfig, assert_loss_decreased, check_temporal_consistency, evaluate_batches,
    run_validation,
};
