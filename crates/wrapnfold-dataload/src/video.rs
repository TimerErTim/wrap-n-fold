use crate::DataError;
use rand::{Rng, RngExt};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, JoinHandle};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, DataError> {
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(3);
        if width == 0 || height == 0 || data.len() != expected {
            return Err(DataError::InvalidConfig(format!(
                "RgbFrame dimension mismatch: {}x{}x3 ({} bytes) != {} bytes",
                width,
                height,
                expected,
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn blank(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; (width as usize) * (height as usize) * 3],
        }
    }
}

#[derive(Debug, Clone)]
pub struct VideoMeta {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_sec: f64,
    pub nb_frames: Option<u64>,
}

#[derive(Debug, Default)]
pub struct VideoProbeCache {
    inner: Mutex<HashMap<PathBuf, VideoMeta>>,
}

impl VideoProbeCache {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }

    pub fn get(&self, path: &Path) -> Option<VideoMeta> {
        self.inner
            .lock()
            .ok()
            .and_then(|map| map.get(path).cloned())
    }

    pub fn insert(&self, path: PathBuf, meta: VideoMeta) {
        if let Ok(mut map) = self.inner.lock() {
            map.insert(path, meta);
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map(|map| map.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

static GLOBAL_PROBE_CACHE: OnceLock<VideoProbeCache> = OnceLock::new();

pub fn global_probe_cache() -> &'static VideoProbeCache {
    GLOBAL_PROBE_CACHE.get_or_init(VideoProbeCache::new)
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    nb_frames: Option<String>,
    duration: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

/// Lazily probe `path` via `ffprobe` and cache metadata in an in-memory `HashMap<PathBuf, VideoMeta>`.
pub fn probe_video(path: &Path) -> Result<VideoMeta, DataError> {
    probe_video_with_cache(path, global_probe_cache())
}

pub fn probe_video_with_cache(
    path: &Path,
    cache: &VideoProbeCache,
) -> Result<VideoMeta, DataError> {
    if let Some(cached) = cache.get(path) {
        return Ok(cached);
    }

    let output = Command::new("ffprobe")
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg("v:0")
        .arg("-show_entries")
        .arg("stream=width,height,r_frame_rate,nb_frames,duration")
        .arg("-show_entries")
        .arg("format=duration")
        .arg("-of")
        .arg("json")
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| DataError::ProbeFailed {
            path: path.to_path_buf(),
            reason: format!("failed to spawn ffprobe: {e}"),
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(DataError::ProbeFailed {
            path: path.to_path_buf(),
            reason: if stderr.is_empty() {
                format!("exit status {}", output.status)
            } else {
                stderr
            },
        });
    }

    let parsed: FfprobeOutput =
        serde_json::from_slice(&output.stdout).map_err(|e| DataError::ProbeFailed {
            path: path.to_path_buf(),
            reason: format!("invalid ffprobe JSON: {e}"),
        })?;

    let stream = parsed
        .streams
        .into_iter()
        .next()
        .ok_or_else(|| DataError::ProbeFailed {
            path: path.to_path_buf(),
            reason: "no video stream found".to_string(),
        })?;

    let width = stream.width.unwrap_or(0);
    let height = stream.height.unwrap_or(0);
    if width == 0 || height == 0 {
        return Err(DataError::ProbeFailed {
            path: path.to_path_buf(),
            reason: format!("invalid stream dimensions {width}x{height}"),
        });
    }

    let fps = parse_frame_rate(stream.r_frame_rate.as_deref()).unwrap_or(24.0);
    let nb_frames = stream
        .nb_frames
        .as_deref()
        .and_then(|s| s.trim().parse::<u64>().ok());

    let format_dur = parsed
        .format
        .and_then(|f| f.duration)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|d| d.is_finite() && *d > 0.0);
    let stream_dur = stream
        .duration
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|d| d.is_finite() && *d > 0.0);
    let fallback_dur = nb_frames.map(|n| (n as f64) / fps.max(1.0));

    let duration_sec = format_dur.or(stream_dur).or(fallback_dur).unwrap_or(0.0);

    let meta = VideoMeta {
        width,
        height,
        fps,
        duration_sec,
        nb_frames,
    };

    cache.insert(path.to_path_buf(), meta.clone());
    Ok(meta)
}

fn parse_frame_rate(raw: Option<&str>) -> Option<f64> {
    let raw = raw?.trim();
    if let Some((num_s, den_s)) = raw.split_once('/') {
        let num = num_s.parse::<f64>().ok()?;
        let den = den_s.parse::<f64>().ok()?;
        if den > 0.0 && num > 0.0 {
            return Some(num / den);
        }
        None
    } else {
        let v = raw.parse::<f64>().ok()?;
        (v > 0.0 && v.is_finite()).then_some(v)
    }
}

/// Sample clip start timestamp in `[12%, 88%]` of video duration when `duration_sec > 60.0`
/// (heuristically skipping opening/ending credits).
pub fn sample_clip_start_sec(
    duration_sec: f64,
    clip_duration_sec: f64,
    rng: &mut (impl Rng + ?Sized),
) -> f64 {
    if !duration_sec.is_finite() || duration_sec <= clip_duration_sec {
        return 0.0;
    }
    if duration_sec > 60.0 {
        let low = duration_sec * 0.12;
        let high = (duration_sec * 0.88 - clip_duration_sec).max(low);
        if high > low {
            return rng.random_range(low..=high);
        }
        return low;
    }
    let max_start = (duration_sec - clip_duration_sec).max(0.0);
    if max_start > 0.0 {
        rng.random_range(0.0..=max_start)
    } else {
        0.0
    }
}

struct ChildReaper(Option<Child>);

impl ChildReaper {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn take(&mut self) -> Option<Child> {
        self.0.take()
    }
}

impl Drop for ChildReaper {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Decode `num_frames` consecutive native-resolution `rgb24` frames starting at `start_sec`.
/// Uses `Stdio::null()` on stdin/stderr to prevent pipe deadlocks and reaps `ffmpeg` on drop/error.
pub fn decode_clip_native(
    path: &Path,
    start_sec: f64,
    num_frames: usize,
) -> Result<Vec<RgbFrame>, DataError> {
    if num_frames == 0 {
        return Ok(Vec::new());
    }

    let meta = probe_video(path)?;
    let frame_bytes = (meta.width as usize)
        .checked_mul(meta.height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| DataError::DecodeFailed {
            path: path.to_path_buf(),
            reason: "frame dimensions overflow".to_string(),
        })?;

    let child = Command::new("ffmpeg")
        .arg("-v")
        .arg("error")
        .arg("-ss")
        .arg(format!("{start_sec:.3}"))
        .arg("-i")
        .arg(path)
        .arg("-frames:v")
        .arg(num_frames.to_string())
        .arg("-f")
        .arg("rawvideo")
        .arg("-pix_fmt")
        .arg("rgb24")
        .arg("-")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| DataError::DecodeFailed {
            path: path.to_path_buf(),
            reason: format!("failed to spawn ffmpeg: {e}"),
        })?;

    let mut reaper = ChildReaper::new(child);
    let mut stdout = reaper
        .0
        .as_mut()
        .and_then(|c| c.stdout.take())
        .ok_or_else(|| DataError::DecodeFailed {
            path: path.to_path_buf(),
            reason: "ffmpeg stdout was not captured".to_string(),
        })?;

    let mut frames = Vec::with_capacity(num_frames);
    for idx in 0..num_frames {
        let mut buf = vec![0u8; frame_bytes];
        if let Err(err) = stdout.read_exact(&mut buf) {
            drop(stdout);
            return Err(DataError::DecodeFailed {
                path: path.to_path_buf(),
                reason: format!(
                    "short/truncated stream at frame {idx}/{num_frames} (start={start_sec:.2}s): {err}"
                ),
            });
        }
        frames.push(RgbFrame {
            width: meta.width,
            height: meta.height,
            data: buf,
        });
    }

    drop(stdout);
    let mut child = reaper.take().expect("child must still exist");
    let status = child.wait().map_err(|e| DataError::DecodeFailed {
        path: path.to_path_buf(),
        reason: format!("failed waiting on ffmpeg: {e}"),
    })?;

    if !status.success() {
        return Err(DataError::DecodeFailed {
            path: path.to_path_buf(),
            reason: format!("ffmpeg exited with non-zero status {status}"),
        });
    }

    Ok(frames)
}

fn spawn_stderr_drain(stderr: Option<std::process::ChildStderr>) -> JoinHandle<String> {
    thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut err) = stderr {
            let _ = err.read_to_string(&mut s);
        }
        s
    })
}

/// Streaming frame reader backed by an `ffmpeg` raw `rgb24` pipe with bounded constant memory.
pub struct VideoFrameReader {
    path: PathBuf,
    meta: VideoMeta,
    frame_bytes: usize,
    stdout: Option<ChildStdout>,
    stderr_thread: Option<JoinHandle<String>>,
    reaper: ChildReaper,
}

impl VideoFrameReader {
    pub fn open(path: &Path) -> Result<Self, DataError> {
        Self::open_with_max_frames(path, None)
    }

    pub fn open_with_max_frames(path: &Path, max_frames: Option<usize>) -> Result<Self, DataError> {
        let meta = probe_video(path)?;
        let frame_bytes = (meta.width as usize)
            .checked_mul(meta.height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| DataError::DecodeFailed {
                path: path.to_path_buf(),
                reason: "frame dimensions overflow".to_string(),
            })?;

        let mut cmd = Command::new("ffmpeg");
        cmd.arg("-v").arg("error").arg("-i").arg(path);
        if let Some(limit) = max_frames {
            cmd.arg("-frames:v").arg(limit.to_string());
        }
        let child = cmd
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgb24")
            .arg("-")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| DataError::DecodeFailed {
                path: path.to_path_buf(),
                reason: format!("failed to spawn ffmpeg reader: {e}"),
            })?;

        let mut reaper = ChildReaper::new(child);
        let stdout = reaper
            .0
            .as_mut()
            .and_then(|c| c.stdout.take())
            .ok_or_else(|| DataError::DecodeFailed {
                path: path.to_path_buf(),
                reason: "ffmpeg reader stdout was not captured".to_string(),
            })?;
        let stderr = reaper.0.as_mut().and_then(|c| c.stderr.take());
        let stderr_thread = spawn_stderr_drain(stderr);

        Ok(Self {
            path: path.to_path_buf(),
            meta,
            frame_bytes,
            stdout: Some(stdout),
            stderr_thread: Some(stderr_thread),
            reaper,
        })
    }

    pub fn meta(&self) -> &VideoMeta {
        &self.meta
    }

    pub fn read_frame(&mut self) -> Result<Option<RgbFrame>, DataError> {
        let stdout = self
            .stdout
            .as_mut()
            .ok_or_else(|| DataError::DecodeFailed {
                path: self.path.clone(),
                reason: "reader already finished".to_string(),
            })?;
        let mut buf = vec![0u8; self.frame_bytes];
        let mut pos = 0usize;
        while pos < self.frame_bytes {
            match stdout.read(&mut buf[pos..]) {
                Ok(0) => {
                    if pos == 0 {
                        return Ok(None);
                    }
                    return Err(DataError::DecodeFailed {
                        path: self.path.clone(),
                        reason: format!(
                            "truncated stream after {pos}/{} bytes in frame",
                            self.frame_bytes
                        ),
                    });
                }
                Ok(n) => pos += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(DataError::DecodeFailed {
                        path: self.path.clone(),
                        reason: format!("failed reading raw frame from ffmpeg: {e}"),
                    });
                }
            }
        }
        Ok(Some(RgbFrame {
            width: self.meta.width,
            height: self.meta.height,
            data: buf,
        }))
    }

    pub fn finish(mut self) -> Result<(), DataError> {
        drop(self.stdout.take());
        let mut child = self.reaper.take().expect("child must still exist");
        let status = child.wait().map_err(|e| DataError::DecodeFailed {
            path: self.path.clone(),
            reason: format!("failed waiting on ffmpeg reader: {e}"),
        })?;
        let stderr_text = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            return Err(DataError::DecodeFailed {
                path: self.path.clone(),
                reason: if stderr_text.trim().is_empty() {
                    format!("ffmpeg reader exited with {status}")
                } else {
                    format!("ffmpeg reader exited with {status}: {}", stderr_text.trim())
                },
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct VideoEncodeConfig {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub source_for_audio: Option<PathBuf>,
    pub audio_limit_sec: Option<f64>,
    pub video_codec: String,
    pub crf: u8,
    pub preset: String,
    pub audio_codec: String,
}

impl VideoEncodeConfig {
    pub fn from_meta(meta: &VideoMeta) -> Self {
        Self {
            width: meta.width,
            height: meta.height,
            fps: meta.fps,
            source_for_audio: None,
            audio_limit_sec: None,
            video_codec: "auto".to_string(),
            crf: 18,
            preset: "medium".to_string(),
            audio_codec: "auto".to_string(),
        }
    }
}

fn available_video_encoders() -> &'static HashSet<String> {
    static ENCODERS: OnceLock<HashSet<String>> = OnceLock::new();
    ENCODERS.get_or_init(|| {
        let mut set = HashSet::new();
        let Ok(out) = Command::new("ffmpeg")
            .arg("-hide_banner")
            .arg("-encoders")
            .stdin(Stdio::null())
            .output()
        else {
            return set;
        };
        if !out.status.success() {
            return set;
        }
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let trimmed = line.trim_start();
            let mut parts = trimmed.split_whitespace();
            let Some(flags) = parts.next() else {
                continue;
            };
            if flags.len() == 6
                && flags.starts_with('V')
                && let Some(name) = parts.next()
            {
                set.insert(name.to_string());
            }
        }
        set
    })
}

fn libopenh264_kbps(width: u32, height: u32, fps: f64, crf: u8) -> u32 {
    let base = (f64::from(width) * f64::from(height) * fps.max(1.0) * 0.14) / 1000.0;
    let scale = 2.0_f64.powf((18.0 - f64::from(crf)) / 6.0);
    (base * scale).round().clamp(1500.0, 25000.0) as u32
}

fn resolve_video_encoder_args(
    cfg: &VideoEncodeConfig,
    available: &HashSet<String>,
) -> Result<Vec<String>, DataError> {
    let requested = cfg.video_codec.trim();
    let codec = if requested.eq_ignore_ascii_case("auto") || requested.is_empty() {
        ["libx264", "libopenh264", "libsvtav1", "mpeg4"]
            .into_iter()
            .find(|c| available.is_empty() || available.contains(*c))
            .ok_or_else(|| {
                DataError::InvalidConfig(
                    "no supported ffmpeg H.264/AV1/MPEG4 video encoder found".to_string(),
                )
            })?
            .to_string()
    } else {
        requested.to_string()
    };

    let crf_str = cfg.crf.to_string();
    let args = match codec.as_str() {
        "libx264" | "libx265" => vec![
            "-c:v".to_string(),
            codec,
            "-crf".to_string(),
            crf_str,
            "-preset".to_string(),
            cfg.preset.clone(),
            "-pix_fmt".to_string(),
            "yuv420p".to_string(),
        ],
        "libopenh264" => vec![
            "-c:v".to_string(),
            codec,
            "-rc_mode".to_string(),
            "quality".to_string(),
            "-b:v".to_string(),
            format!(
                "{}k",
                libopenh264_kbps(cfg.width, cfg.height, cfg.fps, cfg.crf)
            ),
            "-pix_fmt".to_string(),
            "yuv420p".to_string(),
        ],
        "libsvtav1" => vec![
            "-c:v".to_string(),
            codec,
            "-crf".to_string(),
            crf_str,
            "-preset".to_string(),
            "8".to_string(),
            "-pix_fmt".to_string(),
            "yuv420p".to_string(),
        ],
        "libvpx-vp9" => vec![
            "-c:v".to_string(),
            codec,
            "-crf".to_string(),
            crf_str,
            "-b:v".to_string(),
            "0".to_string(),
            "-pix_fmt".to_string(),
            "yuv420p".to_string(),
        ],
        "mpeg4" => vec![
            "-c:v".to_string(),
            codec,
            "-q:v".to_string(),
            (cfg.crf / 2).clamp(2, 15).to_string(),
            "-pix_fmt".to_string(),
            "yuv420p".to_string(),
        ],
        "ffv1" => vec!["-c:v".to_string(), codec],
        _ => vec![
            "-c:v".to_string(),
            codec,
            "-pix_fmt".to_string(),
            "yuv420p".to_string(),
        ],
    };
    Ok(args)
}

fn resolve_audio_args(audio_codec: &str, src_path: &Path, out_path: &Path) -> Vec<String> {
    let trimmed = audio_codec.trim();
    if trimmed.eq_ignore_ascii_case("none") {
        return vec!["-an".to_string()];
    }
    if trimmed.eq_ignore_ascii_case("copy") {
        return vec![
            "-map".to_string(),
            "1:a?".to_string(),
            "-c:a".to_string(),
            "copy".to_string(),
        ];
    }
    if trimmed.eq_ignore_ascii_case("auto") || trimmed.is_empty() {
        let src_ext = src_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        let out_ext = out_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if out_ext == "mkv" || (!src_ext.is_empty() && src_ext == out_ext) {
            return vec![
                "-map".to_string(),
                "1:a?".to_string(),
                "-c:a".to_string(),
                "copy".to_string(),
            ];
        }
        return vec![
            "-map".to_string(),
            "1:a?".to_string(),
            "-c:a".to_string(),
            "aac".to_string(),
            "-b:a".to_string(),
            "192k".to_string(),
        ];
    }
    vec![
        "-map".to_string(),
        "1:a?".to_string(),
        "-c:a".to_string(),
        trimmed.to_string(),
    ]
}

/// Streaming video encoder backed by an `ffmpeg` pipe (`rawvideo rgb24 -> encoded output`).
pub struct VideoFrameWriter {
    output_path: PathBuf,
    width: u32,
    height: u32,
    frame_bytes: usize,
    stdin: Option<BufWriter<ChildStdin>>,
    stderr_thread: Option<JoinHandle<String>>,
    reaper: ChildReaper,
}

impl VideoFrameWriter {
    pub fn create(output_path: &Path, cfg: &VideoEncodeConfig) -> Result<Self, DataError> {
        if cfg.width == 0 || cfg.height == 0 || !cfg.fps.is_finite() || cfg.fps <= 0.0 {
            return Err(DataError::InvalidConfig(format!(
                "invalid VideoEncodeConfig dimensions/fps: {}x{} @ {} fps",
                cfg.width, cfg.height, cfg.fps
            )));
        }
        let frame_bytes = (cfg.width as usize)
            .checked_mul(cfg.height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| DataError::InvalidConfig("output frame size overflow".to_string()))?;

        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let encoder_args = resolve_video_encoder_args(cfg, available_video_encoders())?;

        let mut cmd = Command::new("ffmpeg");
        cmd.arg("-y")
            .arg("-v")
            .arg("error")
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgb24")
            .arg("-s")
            .arg(format!("{}x{}", cfg.width, cfg.height))
            .arg("-r")
            .arg(format!("{:.6}", cfg.fps))
            .arg("-i")
            .arg("pipe:0");

        if let Some(src) = &cfg.source_for_audio {
            if let Some(limit_sec) = cfg.audio_limit_sec {
                cmd.arg("-t").arg(format!("{limit_sec:.6}"));
            }
            cmd.arg("-i").arg(src);
            cmd.arg("-map").arg("0:v:0");
            for a in resolve_audio_args(&cfg.audio_codec, src, output_path) {
                cmd.arg(a);
            }
        }

        cmd.arg("-vf").arg("pad=ceil(iw/2)*2:ceil(ih/2)*2");
        for arg in encoder_args {
            cmd.arg(arg);
        }
        if matches!(
            output_path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .as_deref(),
            Some("mp4" | "mov" | "m4v")
        ) {
            cmd.arg("-movflags").arg("+faststart");
        }
        cmd.arg(output_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let child = cmd.spawn().map_err(|e| {
            DataError::Io(std::io::Error::other(format!(
                "failed to spawn ffmpeg encoder for '{}': {e}",
                output_path.display()
            )))
        })?;
        let mut reaper = ChildReaper::new(child);
        let stdin = reaper
            .0
            .as_mut()
            .and_then(|c| c.stdin.take())
            .ok_or_else(|| {
                DataError::Io(std::io::Error::other(
                    "ffmpeg encoder stdin was not captured",
                ))
            })?;
        let stderr = reaper.0.as_mut().and_then(|c| c.stderr.take());
        let stderr_thread = spawn_stderr_drain(stderr);

        Ok(Self {
            output_path: output_path.to_path_buf(),
            width: cfg.width,
            height: cfg.height,
            frame_bytes,
            stdin: Some(BufWriter::with_capacity(
                Self::frame_bytes_cap(frame_bytes),
                stdin,
            )),
            stderr_thread: Some(stderr_thread),
            reaper,
        })
    }

    fn frame_bytes_cap(frame_bytes: usize) -> usize {
        frame_bytes.clamp(64 * 1024, 4 * 1024 * 1024)
    }

    pub fn write_frame(&mut self, frame: &RgbFrame) -> Result<(), DataError> {
        if frame.width != self.width
            || frame.height != self.height
            || frame.data.len() != self.frame_bytes
        {
            return Err(DataError::InvalidConfig(format!(
                "writer expects {}x{} ({} bytes), got {}x{} ({} bytes)",
                self.width,
                self.height,
                self.frame_bytes,
                frame.width,
                frame.height,
                frame.data.len()
            )));
        }
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| DataError::Io(std::io::Error::other("video writer already finished")))?;
        stdin.write_all(&frame.data)?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), DataError> {
        if let Some(mut stdin) = self.stdin.take() {
            stdin.flush()?;
            drop(stdin);
        }
        let mut child = self.reaper.take().expect("child must still exist");
        let status = child.wait()?;
        let stderr_text = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            return Err(DataError::DecodeFailed {
                path: self.output_path.clone(),
                reason: if stderr_text.trim().is_empty() {
                    format!("ffmpeg encoder exited with {status}")
                } else {
                    format!(
                        "ffmpeg encoder exited with {status}: {}",
                        stderr_text.trim()
                    )
                },
            });
        }
        Ok(())
    }
}
