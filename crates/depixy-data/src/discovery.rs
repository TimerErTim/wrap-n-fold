use crate::DataError;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

pub const CANONICAL_DATASET_DIR: &str = "/mnt/chaotix-nas/tim.pe/resources/videos/anime/h-version";
pub const FALLBACK_NAS_DIR: &str =
    "/mnt/chaotix-nas/tim.pe/resources/assets/videos/misc/homework/Hentai";
pub const FALLBACK_LOCAL_DIR: &str = "/mnt/f/Videos/Anime/HVersion";

const SUPPORTED_EXTENSIONS: [&str; 4] = ["mp4", "mkv", "webm", "avi"];

/// Resolve the dataset root directory according to priority order:
/// 1. Explicit path (`--data-dir`)
/// 2. `DEPIXY_DATA_DIR` environment variable
/// 3. `/mnt/chaotix-nas/tim.pe/resources/videos/anime/h-version`
/// 4. `/mnt/f/Videos/Anime/HVersion`
/// 5. `/mnt/chaotix-nas/tim.pe/resources/assets/videos/misc/homework/Hentai`
pub fn resolve_dataset_dir(explicit: Option<&Path>) -> Result<PathBuf, DataError> {
    let env_dir = std::env::var_os("DEPIXY_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let defaults = [
        Path::new(CANONICAL_DATASET_DIR),
        Path::new(FALLBACK_LOCAL_DIR),
        Path::new(FALLBACK_NAS_DIR),
    ];
    resolve_dataset_dir_with_candidates(explicit, env_dir.as_deref(), &defaults)
}

pub fn resolve_dataset_dir_with_candidates(
    explicit: Option<&Path>,
    env_override: Option<&Path>,
    candidates: &[&Path],
) -> Result<PathBuf, DataError> {
    if let Some(path) = explicit {
        if path.is_dir() {
            return Ok(path.to_path_buf());
        }
        return Err(DataError::DatasetNotFound(format!(
            "explicit --data-dir '{}' does not exist or is not a directory",
            path.display()
        )));
    }

    if let Some(path) = env_override {
        if path.is_dir() {
            return Ok(path.to_path_buf());
        }
        return Err(DataError::DatasetNotFound(format!(
            "DEPIXY_DATA_DIR='{}' does not exist or is not a directory",
            path.display()
        )));
    }

    let canonical = candidates.first().copied();
    for (idx, candidate) in candidates.iter().enumerate() {
        if candidate.is_dir() {
            if idx > 0
                && let Some(canon) = canonical
            {
                eprintln!(
                    "[depixy-data] WARNING: canonical dataset path '{}' is absent; falling back to '{}'",
                    canon.display(),
                    candidate.display()
                );
            }
            return Ok(candidate.to_path_buf());
        }
    }

    let searched: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
    Err(DataError::DatasetNotFound(format!(
        "none of the candidate dataset directories exist: {}",
        searched.join(", ")
    )))
}

#[derive(Debug, Clone)]
pub struct VideoIndex {
    pub root: PathBuf,
    pub all_videos: Vec<PathBuf>,
    pub train_videos: Vec<PathBuf>,
    pub val_videos: Vec<PathBuf>,
    pub seed: u64,
}

impl VideoIndex {
    /// Recursively scan `root` for supported video files without running `ffprobe` upfront,
    /// and deterministically split into 95% train / 5% val by stable path hash.
    pub fn scan(root: &Path, seed: u64) -> Result<Self, DataError> {
        if !root.is_dir() {
            return Err(DataError::DatasetNotFound(format!(
                "'{}' is not an existing directory",
                root.display()
            )));
        }

        let mut all_videos: Vec<PathBuf> = WalkDir::new(root)
            .follow_links(true)
            .into_iter()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_type().is_file())
            .filter(|entry| is_supported_video(entry.path()))
            .map(|entry| entry.into_path())
            .collect();

        all_videos.sort();

        if all_videos.is_empty() {
            return Err(DataError::NoVideosFound(root.to_path_buf()));
        }

        let mut distinct_series = BTreeSet::new();
        for path in &all_videos {
            distinct_series.insert(video_series_key(path));
        }
        let stratify_by_series = distinct_series.len() >= 20;

        let mut train_videos = Vec::new();
        let mut val_videos = Vec::new();

        for path in &all_videos {
            let hash_key = if stratify_by_series {
                video_series_key(path)
            } else {
                path.strip_prefix(root)
                    .unwrap_or(path)
                    .to_string_lossy()
                    .into_owned()
            };
            let h = stable_fnv1a64(seed, hash_key.as_bytes());
            if h.is_multiple_of(20) {
                val_videos.push(path.clone());
            } else {
                train_videos.push(path.clone());
            }
        }

        if all_videos.len() >= 2
            && val_videos.is_empty()
            && let Some(last) = train_videos.pop()
        {
            val_videos.push(last);
        }
        if train_videos.is_empty()
            && let Some(last) = val_videos.pop()
        {
            train_videos.push(last);
        }

        Ok(Self {
            root: root.to_path_buf(),
            all_videos,
            train_videos,
            val_videos,
            seed,
        })
    }

    pub fn total_len(&self) -> usize {
        self.all_videos.len()
    }
}

pub fn is_supported_video(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| {
            let lower = ext.to_ascii_lowercase();
            SUPPORTED_EXTENSIONS.contains(&lower.as_str())
        })
        .unwrap_or(false)
}

/// Normalize a video path into its anime series identifier (parent series folder unless it is
/// a generic top-level bucket such as `HD`/`SD`, in which case the file stem is used).
pub fn video_series_key(path: &Path) -> String {
    if let Some(parent_name) = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
    {
        let norm = parent_name.trim().to_ascii_lowercase();
        if !norm.is_empty() && norm != "hd" && norm != "sd" {
            return norm;
        }
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| path.to_string_lossy().to_ascii_lowercase())
}

/// Deterministic 32-bit FNV-1a identifier for a video's anime series.
pub fn series_group_id(path: &Path) -> u32 {
    let key = video_series_key(path);
    (stable_fnv1a64(0x4450_5853, key.as_bytes()) & 0xffff_ffff) as u32
}

/// Stable 64-bit FNV-1a hash seeded with `seed` (independent of Rust toolchain/process hash seed).
fn stable_fnv1a64(seed: u64, bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325 ^ seed.wrapping_mul(0x9e3779b97f4a7c15);
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    // SplitMix64 finalizer for uniform modulo distribution across short paths
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58476d1ce4e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d049bb133111eb);
    hash ^ (hash >> 31)
}
