use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use burn::module::AutodiffModule;
use burn::optim::Optimizer;
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn_store::{BurnpackStore, ModuleSnapshot};
use chrono::Utc;
use depixy_model::{DepixyModelConfig, DepixyNet};
use serde::{Deserialize, Serialize};

/// Metadata persisted alongside each checkpoint (`meta_{step}.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub step: usize,
    pub run_id: String,
    pub best_val_loss: f64,
    pub rng_seed: u64,
    pub model_config: DepixyModelConfig,
    pub timestamp_utc: String,
}

/// Target specification for `--resume` / `--checkpoint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeTarget {
    Latest,
    Best,
    Step(usize),
}

impl ResumeTarget {
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("latest") {
            Ok(Self::Latest)
        } else if trimmed.eq_ignore_ascii_case("best") {
            Ok(Self::Best)
        } else {
            let step = trimmed.parse::<usize>().with_context(|| {
                format!("invalid checkpoint target '{raw}': expected 'latest', 'best', or non-negative integer step")
            })?;
            Ok(Self::Step(step))
        }
    }
}

#[derive(Debug, Clone)]
pub struct CheckpointPaths {
    pub step: usize,
    pub model_path: PathBuf,
    pub optimizer_path: PathBuf,
    pub meta_path: PathBuf,
}

pub fn checkpoint_paths(checkpoint_dir: &Path, step: usize) -> CheckpointPaths {
    CheckpointPaths {
        step,
        model_path: checkpoint_dir.join(format!("model_{step}.bpk")),
        optimizer_path: checkpoint_dir.join(format!("optimizer_{step}.mpk")),
        meta_path: checkpoint_dir.join(format!("meta_{step}.json")),
    }
}

fn is_complete(paths: &CheckpointPaths) -> bool {
    paths.model_path.is_file() && paths.optimizer_path.is_file() && paths.meta_path.is_file()
}

/// Discover all complete checkpoint steps in `checkpoint_dir`, sorted ascending.
pub fn list_complete_checkpoints(checkpoint_dir: &Path) -> Result<Vec<usize>> {
    if !checkpoint_dir.is_dir() {
        return Ok(Vec::new());
    }

    let mut candidate_steps = BTreeSet::new();
    for entry in fs::read_dir(checkpoint_dir).with_context(|| {
        format!(
            "failed to read checkpoint directory '{}'",
            checkpoint_dir.display()
        )
    })? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if let Some(rest) = name_str.strip_prefix("meta_")
            && let Some(step_str) = rest.strip_suffix(".json")
            && let Ok(step) = step_str.parse::<usize>()
        {
            candidate_steps.insert(step);
        }
    }

    let complete = candidate_steps
        .into_iter()
        .filter(|&step| is_complete(&checkpoint_paths(checkpoint_dir, step)))
        .collect();
    Ok(complete)
}

/// Resolve a `ResumeTarget` (`Latest` or `Step(S)`) to complete training checkpoint paths.
pub fn resolve_checkpoint(checkpoint_dir: &Path, target: ResumeTarget) -> Result<CheckpointPaths> {
    let step = match target {
        ResumeTarget::Latest => {
            let steps = list_complete_checkpoints(checkpoint_dir)?;
            *steps.last().ok_or_else(|| {
                anyhow::anyhow!(
                    "no complete checkpoints found in '{}'",
                    checkpoint_dir.display()
                )
            })?
        }
        ResumeTarget::Best => {
            bail!(
                "cannot resume optimizer state from 'best' in '{}' (no optimizer record saved); use 'latest' or a step number",
                checkpoint_dir.display()
            );
        }
        ResumeTarget::Step(s) => s,
    };

    let paths = checkpoint_paths(checkpoint_dir, step);
    if !is_complete(&paths) {
        bail!(
            "incomplete checkpoint for step {step} in '{}' (expected {}, {}, {})",
            checkpoint_dir.display(),
            paths.model_path.display(),
            paths.optimizer_path.display(),
            paths.meta_path.display()
        );
    }
    Ok(paths)
}

/// Atomically save model (`model_{S}.bpk`), optimizer (`optimizer_{S}.mpk`), and metadata
/// (`meta_{S}.json`) via a `.staging_{S}/` directory, then prune old checkpoints.
#[allow(clippy::too_many_arguments)]
pub fn save_checkpoint<B, O>(
    checkpoint_dir: &Path,
    step: usize,
    run_id: &str,
    best_val_loss: f64,
    rng_seed: u64,
    model_config: &DepixyModelConfig,
    model: &DepixyNet<B>,
    optimizer: &O,
    keep_last: usize,
) -> Result<CheckpointPaths>
where
    B: AutodiffBackend,
    O: Optimizer<DepixyNet<B>, B>,
{
    fs::create_dir_all(checkpoint_dir).with_context(|| {
        format!(
            "failed to create checkpoint directory '{}'",
            checkpoint_dir.display()
        )
    })?;

    let staging_dir = checkpoint_dir.join(format!(".staging_{step}"));
    if staging_dir.exists() {
        fs::remove_dir_all(&staging_dir).with_context(|| {
            format!(
                "failed to clean stale staging directory '{}'",
                staging_dir.display()
            )
        })?;
    }
    fs::create_dir_all(&staging_dir).with_context(|| {
        format!(
            "failed to create staging directory '{}'",
            staging_dir.display()
        )
    })?;

    let result = (|| -> Result<CheckpointPaths> {
        let staging_model_path = staging_dir.join(format!("model_{step}.bpk"));
        let mut store = BurnpackStore::from_file(&staging_model_path)
            .auto_extension(false)
            .overwrite(true);
        model.save_into(&mut store).map_err(|e| {
            anyhow::anyhow!(
                "failed to save model burnpack to '{}': {e}",
                staging_model_path.display()
            )
        })?;

        let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
        let staging_opt_base = staging_dir.join(format!("optimizer_{step}"));
        Recorder::<B>::record(&recorder, optimizer.to_record(), staging_opt_base)
            .map_err(|e| anyhow::anyhow!("failed to save optimizer record for step {step}: {e}"))?;
        let staging_opt_path = staging_dir.join(format!("optimizer_{step}.mpk"));
        if !staging_opt_path.is_file() {
            bail!(
                "expected optimizer file '{}' was not created by NamedMpkFileRecorder",
                staging_opt_path.display()
            );
        }

        let meta = CheckpointMeta {
            step,
            run_id: run_id.to_string(),
            best_val_loss,
            rng_seed,
            model_config: model_config.clone(),
            timestamp_utc: Utc::now().to_rfc3339(),
        };
        let staging_meta_path = staging_dir.join(format!("meta_{step}.json"));
        let meta_json = serde_json::to_string_pretty(&meta)?;
        fs::write(&staging_meta_path, meta_json).with_context(|| {
            format!(
                "failed to write metadata to '{}'",
                staging_meta_path.display()
            )
        })?;

        let final_paths = checkpoint_paths(checkpoint_dir, step);
        fs::rename(&staging_model_path, &final_paths.model_path).with_context(|| {
            format!(
                "failed to move model checkpoint into '{}'",
                final_paths.model_path.display()
            )
        })?;
        fs::rename(&staging_opt_path, &final_paths.optimizer_path).with_context(|| {
            format!(
                "failed to move optimizer checkpoint into '{}'",
                final_paths.optimizer_path.display()
            )
        })?;
        // Rename meta_{S}.json last so partial checkpoints are never visible as complete.
        fs::rename(&staging_meta_path, &final_paths.meta_path).with_context(|| {
            format!(
                "failed to move metadata checkpoint into '{}'",
                final_paths.meta_path.display()
            )
        })?;

        Ok(final_paths)
    })();

    let _ = fs::remove_dir_all(&staging_dir);
    let saved = result?;

    if keep_last > 0 {
        prune_old_checkpoints(checkpoint_dir, keep_last)?;
    }

    Ok(saved)
}

/// Atomically persist the best validation model (`model_best.bpk`, `meta_best.json`) via `.staging_best/`.
#[allow(clippy::too_many_arguments)]
pub fn save_best_model<B: AutodiffBackend>(
    checkpoint_dir: &Path,
    step: usize,
    run_id: &str,
    best_val_loss: f64,
    rng_seed: u64,
    model_config: &DepixyModelConfig,
    model: &DepixyNet<B>,
) -> Result<()> {
    fs::create_dir_all(checkpoint_dir).with_context(|| {
        format!(
            "failed to create checkpoint directory '{}'",
            checkpoint_dir.display()
        )
    })?;

    let staging_dir = checkpoint_dir.join(".staging_best");
    if staging_dir.exists() {
        let _ = fs::remove_dir_all(&staging_dir);
    }
    fs::create_dir_all(&staging_dir).with_context(|| {
        format!(
            "failed to create best staging directory '{}'",
            staging_dir.display()
        )
    })?;

    let res = (|| -> Result<()> {
        let staging_model = staging_dir.join("model_best.bpk");
        let mut store = BurnpackStore::from_file(&staging_model)
            .auto_extension(false)
            .overwrite(true);
        model.save_into(&mut store).map_err(|e| {
            anyhow::anyhow!(
                "failed to save best model burnpack to '{}': {e}",
                staging_model.display()
            )
        })?;

        let meta = CheckpointMeta {
            step,
            run_id: run_id.to_string(),
            best_val_loss,
            rng_seed,
            model_config: model_config.clone(),
            timestamp_utc: Utc::now().to_rfc3339(),
        };
        let staging_meta = staging_dir.join("meta_best.json");
        fs::write(&staging_meta, serde_json::to_string_pretty(&meta)?)?;

        fs::rename(&staging_model, checkpoint_dir.join("model_best.bpk"))?;
        fs::rename(&staging_meta, checkpoint_dir.join("meta_best.json"))?;
        Ok(())
    })();

    let _ = fs::remove_dir_all(&staging_dir);
    res
}

/// Remove old checkpoints beyond `keep_last` most recent complete steps.
pub fn prune_old_checkpoints(checkpoint_dir: &Path, keep_last: usize) -> Result<Vec<usize>> {
    let keep = keep_last.max(1);
    let steps = list_complete_checkpoints(checkpoint_dir)?;
    if steps.len() <= keep {
        return Ok(Vec::new());
    }

    let remove_count = steps.len() - keep;
    let mut removed = Vec::with_capacity(remove_count);
    for &step in steps.iter().take(remove_count) {
        let paths = checkpoint_paths(checkpoint_dir, step);
        let _ = fs::remove_file(&paths.model_path);
        let _ = fs::remove_file(&paths.optimizer_path);
        let _ = fs::remove_file(&paths.meta_path);
        removed.push(step);
    }
    Ok(removed)
}

/// Load `CheckpointMeta`, `DepixyNet<B>`, and optimizer state for resuming training.
pub fn load_checkpoint<B, O>(
    checkpoint_dir: &Path,
    target: ResumeTarget,
    optimizer: O,
    device: &B::Device,
) -> Result<(DepixyNet<B>, O, CheckpointMeta)>
where
    B: AutodiffBackend,
    O: Optimizer<DepixyNet<B>, B>,
{
    let paths = resolve_checkpoint(checkpoint_dir, target)?;
    let meta_bytes = fs::read_to_string(&paths.meta_path).with_context(|| {
        format!(
            "failed to read checkpoint metadata '{}'",
            paths.meta_path.display()
        )
    })?;
    let meta: CheckpointMeta = serde_json::from_str(&meta_bytes).with_context(|| {
        format!(
            "failed to parse checkpoint metadata '{}'",
            paths.meta_path.display()
        )
    })?;

    let mut model = DepixyNet::<B>::new(&meta.model_config, device);
    let mut store = BurnpackStore::from_file(&paths.model_path).auto_extension(false);
    let apply = model.load_from(&mut store).map_err(|e| {
        anyhow::anyhow!(
            "failed to load model checkpoint '{}': {e}",
            paths.model_path.display()
        )
    })?;
    if !apply.errors.is_empty() || !apply.missing.is_empty() {
        bail!(
            "incomplete model restore from '{}': missing={:?}, errors={:?}",
            paths.model_path.display(),
            apply.missing,
            apply.errors
        );
    }

    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();
    let opt_base = checkpoint_dir.join(format!("optimizer_{}", paths.step));
    let record = Recorder::<B>::load(&recorder, opt_base, device).map_err(|e| {
        anyhow::anyhow!(
            "failed to load optimizer checkpoint '{}': {e}",
            paths.optimizer_path.display()
        )
    })?;
    let restored_optim = optimizer.load_record(record);

    Ok((model, restored_optim, meta))
}

fn apply_model_burnpack<B: Backend>(
    model_path: &Path,
    model_cfg: &DepixyModelConfig,
    device: &B::Device,
) -> Result<DepixyNet<B>> {
    let mut model = DepixyNet::<B>::new(model_cfg, device);
    let mut store = BurnpackStore::from_file(model_path).auto_extension(false);
    let apply = model.load_from(&mut store).map_err(|e| {
        anyhow::anyhow!(
            "failed to load model checkpoint '{}': {e}",
            model_path.display()
        )
    })?;
    if !apply.errors.is_empty() || !apply.missing.is_empty() {
        bail!(
            "incomplete model restore from '{}': missing={:?}, errors={:?}",
            model_path.display(),
            apply.missing,
            apply.errors
        );
    }
    Ok(model)
}

fn read_checkpoint_meta(meta_path: &Path) -> Result<CheckpointMeta> {
    let meta_bytes = fs::read_to_string(meta_path).with_context(|| {
        format!(
            "failed to read checkpoint metadata '{}'",
            meta_path.display()
        )
    })?;
    serde_json::from_str(&meta_bytes).with_context(|| {
        format!(
            "failed to parse checkpoint metadata '{}'",
            meta_path.display()
        )
    })
}

/// Load `DepixyNet<B>` (non-autodiff or autodiff backend) and metadata for validation.
pub fn load_model_for_validation<B: Backend>(
    checkpoint_dir: &Path,
    target: ResumeTarget,
    device: &B::Device,
) -> Result<(DepixyNet<B>, CheckpointMeta)> {
    let (model_path, meta_path) = match target {
        ResumeTarget::Best => {
            let model_path = checkpoint_dir.join("model_best.bpk");
            let meta_path = checkpoint_dir.join("meta_best.json");
            if !model_path.is_file() || !meta_path.is_file() {
                bail!(
                    "best checkpoint files not found in '{}' (expected {} and {})",
                    checkpoint_dir.display(),
                    model_path.display(),
                    meta_path.display()
                );
            }
            (model_path, meta_path)
        }
        other => {
            let paths = resolve_checkpoint(checkpoint_dir, other)?;
            (paths.model_path, paths.meta_path)
        }
    };

    let meta = read_checkpoint_meta(&meta_path)?;
    let model = apply_model_burnpack(&model_path, &meta.model_config, device)?;
    Ok((model, meta))
}

/// Load `DepixyNet<B>` directly from either a `.bpk` model file or a checkpoint directory
/// (preferring `model_best.bpk` over `latest`). Uses sibling `meta_*.json` when available,
/// falling back to `fallback_cfg` (or `DepixyModelConfig::default()`) otherwise.
pub fn load_model_from_path<B: Backend>(
    checkpoint: &Path,
    fallback_cfg: Option<&DepixyModelConfig>,
    device: &B::Device,
) -> Result<(DepixyNet<B>, CheckpointMeta)> {
    if checkpoint.is_dir() {
        if checkpoint.join("model_best.bpk").is_file()
            && checkpoint.join("meta_best.json").is_file()
        {
            return load_model_for_validation(checkpoint, ResumeTarget::Best, device);
        }
        return load_model_for_validation(checkpoint, ResumeTarget::Latest, device);
    }

    if !checkpoint.is_file() {
        bail!(
            "checkpoint path '{}' does not exist or is neither a file nor directory",
            checkpoint.display()
        );
    }

    let parent = checkpoint.parent().unwrap_or_else(|| Path::new("."));
    let sibling_meta = checkpoint
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|name| name.strip_prefix("model_"))
        .and_then(|rest| rest.strip_suffix(".bpk"))
        .map(|tag| parent.join(format!("meta_{tag}.json")))
        .filter(|p| p.is_file())
        .or_else(|| {
            let best_meta = parent.join("meta_best.json");
            best_meta.is_file().then_some(best_meta)
        });

    let meta = match sibling_meta {
        Some(meta_path) => read_checkpoint_meta(&meta_path)?,
        None => CheckpointMeta {
            step: 0,
            run_id: "standalone".to_string(),
            best_val_loss: f64::INFINITY,
            rng_seed: 42,
            model_config: fallback_cfg.cloned().unwrap_or_default(),
            timestamp_utc: Utc::now().to_rfc3339(),
        },
    };

    let model = apply_model_burnpack(checkpoint, &meta.model_config, device)?;
    Ok((model, meta))
}

/// Helper to load an autodiff model's inner inference model (`model.valid()`), verifying round-trip.
pub fn valid_model<B: AutodiffBackend>(model: &DepixyNet<B>) -> DepixyNet<B::InnerBackend> {
    model.valid()
}
