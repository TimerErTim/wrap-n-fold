# Project Memory & Learnings (`depixy`)

## 1. Repository & Workspace Architecture
- Replaced scaffolded `plagiarinator` template crates/scripts with a 4-crate Burn `0.21.0` Rust workspace (`resolver = "2"`, `edition = "2024"`):
  - `crates/tensorboard-logger`: Pure-Rust TFRecord/TFEvent writer (`crc32c 0.6.8`, `png 0.18`).
  - `crates/depixy-data`: Video discovery, `ffprobe`/`ffmpeg` raw RGB clip streaming, mosaic detection/filtering, temporally-stable random-region pixelation, JPEG simulation, and clip-consistent anime augmentations.
  - `crates/depixy-model`: Spatio-temporal U-Net (`DepixyNet<B>`) with `cuda = ["burn/cuda"]`.
  - `crates/depixy-train`: Custom infinite/bounded CUDA training loop, atomic checkpointing, validation, and TensorBoard logging (`cuda = ["burn/cuda", "depixy-model/cuda"]`).
- `mise.toml` manages `CUDA_PATH`, `LD_LIBRARY_PATH`, `TENSORBOARD_LOG_DIR`, and all build/test/train/TensorBoard tasks.

## 2. Environment & User-Local CUDA NVRTC Provisioning
- **Host**: openSUSE Tumbleweed on WSL2, NVIDIA GeForce RTX 2080 (8192 MiB VRAM), `/usr/lib/wsl/lib/libcuda.so.1`, Rust nightly (`rustc 1.101.0-nightly`).
- **No system CUDA Toolkit / no passwordless sudo**: `/usr/local/cuda` and `nvcc` are absent.
- **NVRTC runtime requirement**: `cubecl-cuda 0.10.0` + `cudarc 0.19.8` compile PTX kernels at runtime via NVRTC and fail unless:
  1. `CUDA_PATH` points to a directory with `include/` (`cuda_fp16.h`, `cuda_bf16.h`, `nvrtc.h`, etc.) and `include/cccl/`.
  2. `LD_LIBRARY_PATH` contains `libnvrtc.so` (symlinked to `libnvrtc.so.12`) and `libnvrtc-builtins.so.12.9`, plus `/usr/lib/wsl/lib`.
- **Idempotent `uv` solution**: `mise run setup:cuda` installs `nvidia-cuda-nvrtc-cu12`, `nvidia-cuda-runtime-cu12`, `nvidia-cuda-cccl-cu12`, and `nvidia-cuda-nvcc-cu12` (`12.9.86`, providing `crt/mma.h` required by `mma.h` for WMMA Tensor Core compilation) into `.cuda-env/pkgs` via `uv pip install --target`, then links `.cuda-env/cuda_home/include` (including `cccl/` -> `cuda_cccl/include` and `cuda_nvcc/include/*`) and `.cuda-env/nvrtc_lib/libnvrtc.so`.
- **CubeCL autotune cache scope**: CubeCL writes tuned kernel caches under `<nearest-Cargo.toml-dir>/target/autotune/0.10.0/device-0-0-cuda/`, meaning workspace binaries and per-crate integration tests use separate directories (`target/autotune`, `crates/depixy-model/target/autotune`, `crates/depixy-train/target/autotune`). Clear **all three** after changing NVRTC headers, patched CubeCL/CubeK crates, or CUDA setup; otherwise poisoned `Err` winners remain sticky.
- **WSL2 GPU telemetry (`nvidia-smi`)**: Use `/usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv,noheader` (do not query `name` or `clocks.sm`, which fail on WSL2).

## 3. Burn 0.21.0 Constraints & APIs
- **`InterpolateMode::Nearest` autodiff constraint**: In `burn-cubecl-0.21.0/src/kernel/interpolate/base.rs`, `interpolate_backward` panics for `Bilinear`, `Bicubic`, and `Lanczos3` on JIT/CUDA backends. Only `InterpolateMode::Nearest` supports backward autodiff; all decoder upsampling must use `InterpolateMode::Nearest` followed by `Conv2d`.
- **Checkpointing APIs**:
  - Models save/load via `burn_store::BurnpackStore::from_file(...).auto_extension(false)` (`model_{step}.bpk`).
  - Optimizers (`OptimizerAdaptor`) implement `Optimizer::to_record()` and `Optimizer::load_record()`, **not** `ModuleSnapshot`.
  - `burn::record::NamedMpkFileRecorder::<FullPrecisionSettings>::new()` calls `PathBuf::set_extension("mpk")`, which strips a `.tmp` suffix if appended directly. Atomic checkpointing must stage files in a temporary `.staging_{step}/` directory before `std::fs::rename` into `<checkpoint_dir>/`.

## 4. Video Decoding (`libopenh264`) & Dataset Paths
- **FFmpeg / `libopenh264`**: `ffmpeg` / `ffprobe` (`9.1`) use `libopenh264`. Some SD `.mp4` files emit `[libopenh264] DecodeFrame failed` on corrupted frames/packets. Decoders must pipe `rawvideo -pix_fmt rgb24`, avoid pipe deadlocks (`Stdio::null()` on stdin/stderr), explicitly `.kill()`/`.wait()` child processes, and skip truncated/corrupted clips gracefully on short reads.
- **Dataset path resolution**:
  - Literal `/mnt/chaotix-nas/tim.pe/resources/videos/anime/h-version` is not mounted at that exact path on this host.
  - Identical dataset exists at `/mnt/chaotix-nas/tim.pe/resources/assets/videos/misc/homework/Hentai` and local mirror `/mnt/f/Videos/Anime/HVersion` (3,454 `.mp4` files across `HD/` and `SD/`).
  - Discovery priority: `--data-dir` / `DEPIXY_DATA_DIR` -> `/mnt/chaotix-nas/tim.pe/resources/videos/anime/h-version` -> `/mnt/chaotix-nas/tim.pe/resources/assets/videos/misc/homework/Hentai` -> `/mnt/f/Videos/Anime/HVersion`.
  - Never fall back silently to synthetic clips in production `train` / `validate`.

## 5. TensorBoard & `jj` Workflow
- TensorBoard `2.22.0` runs cleanly via `uvx --from tensorboard tensorboard --bind_all --logdir $TENSORBOARD_LOG_DIR` (note: on WSL2, `--bind_all` avoids loopback-only SYN timeout issues from Windows host browsers).
- Pure-Rust `TensorBoardLogger` encodes `Summary.Image` (`field 4`, `colorspace=3` RGB PNG) using collision-safe `events.out.tfevents.{timestamp}.{hostname}.{pid}.{seq}` filenames with atomic `OpenOptions::create_new(true)` so concurrent or same-second runs never overwrite prior event files.
- `build_depixy_comparison_grid` renders `[Input | Target | Prediction | Mask]` across `T` frames; independent `EventAccumulator` verification confirmed 17 scalar tags and `968x774` / `1030x1288` PNG payloads (`val/depixy_sample`) decode cleanly.
- Version control uses `jj` (`0.45.1`) with bookmark `main` and git remotes `chaotix` and `github` (always pass `--no-pager` on `jj`).

## 6. M3/M4/M5 Implementation & Repair Learnings
- **Mosaic detection & calibration (`depixy-data`)**:
  - Must run on native-resolution decoded frames (`decode_clip_native`) before crop/Lanczos downscaling, because resizing blurs grid boundaries.
  - Adaptive tile window `(b * 4).max(tile_size)` prevents isolated anime line edges from false-triggering at large `b` (`24, 32`), while tiled `48x48` `4x4` micro-block plateau density catches localized `20%`-area and JPEG-compressed mosaics.
  - Rejects near-solid fades (`global_std < 0.03`) and static title cards (`inter_frame_mad < 0.002`).
  - `DegradeConfig::default().jpeg_quality_range` calibrated to `[62, 92]` so unmasked input vs target fidelity stays cleanly `>= 34 dB` while preserving realistic JPEG ringing.
- **Model init & Burn 0.21.0 optimizer behavior (`depixy-model`, `depixy-train`)**:
  - `head_conv` uses `with_bias(false)` + `Initializer::Normal { mean: 0.0, std: 1e-4 }` so step-0 predictions start near exact identity (`mean|pred - in| < 0.001`).
  - Burn 0.21.0 `AdamWConfig` defaults to `epsilon = 1e-5` (1000x larger than PyTorch's `1e-8`). With `head_conv` `std = 1e-4`, initial backbone gradients are `~1.4e-5` (`stem_conv`) vs `~2.6e-2` (`head_conv`), so `depixy-train` sets `.with_epsilon(1e-8)` to keep backbone gradients active.
  - Atomic checkpoint staging in `<checkpoint_dir>/.staging_{step}/` writes `model_{step}.bpk`, `optimizer_{step}.mpk` (passing path without `.mpk` to `NamedMpkFileRecorder`), and `meta_{step}.json`, renaming `meta_{step}.json` last before pruning old steps.
  - On resume, seeding the training `ClipBatchLoader` with `seed + start_step * golden_ratio` avoids replaying step 1 batches while keeping `val_batch` deterministically fixed (`seed ^ 0x5641_4c01`).
- **Bounded smoke training dynamics (`train:smoke`)**:
  - Keeping `warmup_steps` small relative to `max_steps` (`warmup_steps = 8` vs `max_steps = 100`) avoids starving post-warmup optimization.
  - However, in 100-step `192x192` real-dataset `train:smoke` (`--lr 8e-4`), `lr = 8e-4` overshoots unmasked regions early (`unmasked` drops to `33.33 dB` at step 25) before `loss_unmasked` pushes `delta` back toward zero (`val 100`: `psnr_masked_gain = -0.00 dB`, `mean|pred-inp|_masked = 0.00279`, `psnr_unmasked_pred = 36.64 dB`, `tce = 0.0250`).
  - Controlled single-batch `192x192` ablation confirms `lr = 2e-4, eps = 1e-8` avoids overshoot and reaches `+1.40 dB` masked gain (`38.77 dB` unmasked) by step 100, whereas 100 steps on 3,307 diverse real videos with cosine decay (`lr -> 1e-5` by step 100) needs either mask-gated residuals or longer step budgets (`>= 250` steps at `lr = 2e-4..3e-4`) to exceed `+0.25 dB` on validation.

## 7. RTX 2080 Turing Performance Optimization & Burn 0.21 / CubeCL 0.10 Learnings
- **Bottleneck diagnosis (`192x192, B=2, T=5, base_channels=32` on RTX 2080 `sm_75`)**:
  - Baseline (`F32` + `Conv3d` + `stride=2 Conv2d` + live video streaming) ran at `~3,467 ms/step` (`97-100%` GPU util, `8-11%` memory util, `101-128 W`), proving execution was GPU scalar `F32` / slow-kernel compute-bound rather than NAS-streaming-bound (prefetch worker pool hid `ffmpeg` decode latency).
  - Profiling also found `train` stalled on CPU every step when reading `loss.total.into_scalar()` before `backward()` + `optimizer.step()`, and `Conv2d(stride=[2, 2])` rejected implicit-GEMM `dgrad` (forcing `conv_transpose2d` fallback), while `Conv3d` executed a scalar loop on CUDA.
- **Upstream Burn `0.21.0` / CubeCL `0.10.0` / CubeK `0.2.0` Turing `sm_75` Tensor Core fixes**:
  - `Cuda<f32>` has no TF32 on Turing `sm_75`; `Cuda<flex32>` fails with `Conv2dOpIr::create` `DTypeMismatch`; pure `Cuda<f16>` overflows `GroupNorm`/reductions.
  - **`patches/cubecl-cpp` (`[patch.crates-io]`)**: In `src/cuda/mma/ptx_wmma_compiler.rs`, `arch >= 70 && arch < 80` enabled experimental `m16n8k8` `Mma` PTX instructions that produced `loss=NaN, unmasked=5.48dB` and `CUDA_ERROR_ILLEGAL_ADDRESS` on RTX 2080. Disabling that block falls back cleanly to NVIDIA `nvcuda::wmma` (`Cmma`), enabling `20/20` F16 `Cmma` matmul winners and `simple_sync_cmma` conv forward/backward kernels.
  - **`patches/cubek-matmul` (`[patch.crates-io]`)**: Multi-stage double-buffered matmul routines (`OrderedDoubleBufferingMatmul`, `DoubleBufferingMatmul`, `SpecializedMatmul`, double vecmat/unit) round stage counts up to an even number (`num_stage_matmuls = needed + needed % 2`), reading `2 * elements_per_stage_along_k()`. `TilingBlueprint::builder` only enabled `check_k_bounds` when `problem.k` was not divisible by `1 * stage_k`, causing out-of-bounds reads and `NaN` on odd multiples (e.g., `K = 96` in `base_channels=16` `temporal_blocks[1].spatial_res.conv2` `col2im` `dgrad` with `OrderedDoubleCmma` `stage_k=32`, or `K = 192/288/576`). Added `TilingBlueprint::ensure_even_stage_k_bounds(problem)` in all 5 double-buffered `expand_blueprint` paths.
- **PyTorch-style AMP `F16` + Dynamic `GradScaler` (`depixy-model`, `depixy-train`)**:
  - `AmpF16Mapper` + `conv2d_amp`/`linear_amp` cast weights and activations to `F16` while keeping `F32` master weights, `GroupNorm`, `LayerNorm`, `softmax`, losses, AdamW, and checkpoints.
  - Boundary precision stability requires keeping `stem_conv`, `head_conv` (`std = 2e-4`), and `ChannelSE` in `F32`.
  - **Lazy `Param` cloning gotcha**: `layer.clone().map(&mut AmpF16Mapper)` detaches/re-initializes unmaterialized lazy `Param`s unless `.weight.val()` (and `.bias.val()`) are called beforehand.
  - Dynamic `GradScaler` (`AMP_INIT_LOSS_SCALE = 4096.0`, max `16384.0`, growth interval `200`) with single GPU scalar finite probe (`GradScaleAndCheckVisitor`) prevents gradient underflow below F16 normal (`~6.1e-5`) without per-parameter host sync.
  - **Negative A/B finding (`residual_gate`)**: Gating `delta` with `masks * 0.95 + 0.05` attenuated unmasked `head_conv` gradients 20x and degraded masked L1 (`0.0435 -> 0.0445`) on both `F32` and `F16`; reverted to `inputs.clone() + delta` (while keeping `DepixyOutput::blended` exact on unmasked pixels).
- **Architecture & Data Pipeline Optimizations**:
  - Replaced `Conv2d(stride=[2, 2])` downsampling with `SpaceToDepthDownsample<B>` (`2x2` pixel unshuffle + `Conv2d(1x1)`), keeping backward pass on Tensor Core `Cmma` kernels.
  - Replaced `Conv3d` with `SpatioTemporalWindowBlock<B>` (`ResBlock2d` + `LayerNorm` + windowed multi-head self-attention `ws` in `{4, 2, 1}` over rank <= 5 reshapes + zero-init-scale `proj`).
  - Data pipeline (`depixy-data`): prioritized local mirror `/mnt/f/Videos/Anime/HVersion` ahead of NAS mount; added center-frame early-exit to native mosaic filter; replaced Lanczos3 with `FilterType::Triangle` + 1024-entry gamma LUT; added `.dpxc` pre-extracted clip cache (`prepare-cache` / `--cache-dir`).
- **Verified RTX 2080 Progression (`192x192, B=2, T=5, base_channels=32`)**:
  - Baseline (`F32`, `Conv3d`, stride-2 `Conv2d`, live video): `~3,467 ms/step`.
  - New architecture + `--cache-dir` + `--no-amp` (`F32`): `~2,889 ms/step` (`2,883-3,171 ms`).
  - New architecture + AMP `F16` without `crt/mma.h` (`--cache-dir`): `~1,926 ms/step` (`1,863-1,963 ms`, same as live `train:smoke` `~1,940 ms/step`).
  - Final (`SpaceToDepth` + `SpatioTemporalWindowBlock` + AMP `F16` + `crt/mma.h` + `cubecl-cpp` + `cubek-matmul` Turing `Cmma` Tensor Cores):
    - Cached (`--cache-dir`, 30 steps): **`656.1-744.6 ms/step`, mean `681.3 ms/step` (`5.09x` speedup)**, `0` AMP overflows.
    - Live video (`mise run train:smoke`, 120 steps, `3,306 train / 148 val` on `/mnt/f/Videos/Anime/HVersion`): **`649.1-860.1 ms/step`, mean `719.8 ms/step` (`4.82x` speedup)**, GPU telemetry `83% util, 35% mem util, 4421/8192 MiB VRAM, 101.85 W`, `0` AMP overflows, total wall clock `129.19 s`, `val 0 -> 120`: `loss 0.0863 -> 0.0854`, `l1_pred 0.0660 -> 0.0654`, `unmasked 37.11 -> 37.27 dB`, `tce 0.0229 -> 0.0227`, `psnr_masked_gain +0.0108 dB`.

## 8. Release-Only Workflow, Cache Diversity & Quality Training (v1 -> v2.1)
- **Release-only enforcement (`mise.toml`)**:
  - Updated `build`, `test`, `test:cuda`, and `clippy:rust` to always use `--release`, and added `[tasks."train:quality"]` targeting `--cache-dir out/clip-cache`.
- **Series-stratified, scene-diverse cache (`out/clip-cache`, `depixy-data`)**:
  - Built `3.8G` local clip cache via `prepare-cache` (`attempts=6044 rejected=3424 decode_errors=144` in `7m24s`) using round-robin series + temporal-quartile sampling:
    - `train`: `2,400` `.dpxc` clips across `1,025` distinct anime series, covering `16/16` luma/chroma scene buckets.
    - `val`: `64` `.dpxc` clips across `51` held-out anime series (`13/16` buckets), `0` series overlap with train.
  - `CachedClipDeck` performs per-worker Fisher-Yates epoch shuffling + 64-lookahead distinct-series and distinct-bucket selection + 50% random temporal flip, ensuring every `batch_size=4` training step mixes 4 distinct anime scenes/series.
- **RTX 2080 VRAM & batch sweet spot (`192x192, AMP F16`)**:
  - `B=4, T=4` reaches `7,811 / 8,192 MiB` VRAM (`1,733-1,775 ms/step`, WDDM paging).
  - `B=4, T=3` fits cleanly without paging at `5,339 MiB` (`num_temporal_blocks=2`, `~795 ms/step`) and `5,845-5,853 MiB` (`num_temporal_blocks=4` + `H/4 dec3_attn`, `~850-900 ms/step`, `90-93%` GPU util).
- **Architecture & stability learnings (v1 -> v2 -> v2.1)**:
  - **Residual TSM vs in-place TSM**: Applying `temporal_shift_5d` in-place before `ResBlock2d` on all 5 scales (including full-res `H x W`) injected misaligned adjacent-frame edges into the identity skip path and failed 60-step synthetic CUDA L1 convergence (`0.0438 > 0.0435`). Placing `temporal_shift_5d` strictly inside the residual conv branch (`ResBlock2d::forward_amp_tsm` after `norm1 -> act1`) at downsampled `H/2` and `H/4` scales preserved exact current-frame skips and fixed L1 convergence.
  - **H/4 windowed attention & hybrid loss**: Added `dec3_attn` (`SpatioTemporalWindowBlock` at `H/4`, window size `8` at `192x192`), `4` alternating Swin-shifted bottleneck blocks, `charbonnier + 0.5 * diff2` masked hybrid loss, and `spatial_grad_l1` multi-scale `0.6 * grad1 + 0.4 * grad2` seam-free (`max_pair`) gradient loss.
  - **AMP `F16` + attention stability**: Allowing `AMP_MAX_LOSS_SCALE = 1_048_576.0` with unnormalized pre-F16 `q.matmul(k^T)` at `--lr 6e-4` triggered 6 AMP overflows and an optimizer spike at steps `839-875` (`unmasked 38.00 -> 35.11 dB`, stalling v2 around `+1.02 dB`). Adding parameter-free F32 RMS QK-Norm + symmetric `(dh)^-0.25` scaling before F16 matmul, capping `AMP_INIT_LOSS_SCALE = 32768.0` / `AMP_MAX_LOSS_SCALE = 65536.0` (interval `200`), tightening `GradientClippingConfig::Norm(0.5)`, and using `--lr 4e-4` with `--warmup-steps 150` eliminated all AMP overflows (`0` overflows across `4,200` steps).
- **v1 vs v2.1 Training & Held-Out Quality (`out/clip-cache`, `192x192`)**:
  - **v1** (`base_channels=32, num_temporal_blocks=2`, `lr=3e-4`, SGDR restart at 4100): best `val 3750` (`seq_len=3`, 8 batches) `loss=0.0785`, `masked_in=18.82 -> masked_pred=20.42 dB (+1.60 dB)`, `l1_masked_pred=0.0601 (-19.8%)`, `unmasked=39.07 dB`, `tce=0.0195` (`val 5000` dropped to `+1.55 dB`, `temporal_flicker_ratio=3.807`).
  - **v2.1** (`num_temporal_blocks=4`, `dec3_attn`, Residual TSM, RMS QK-Norm, `lr=4e-4`, single cosine decay, early-stopped cleanly at step `4200` after 2 consecutive validations >= `+2.20 dB`):
    - `val 0 -> 4200` (`seq_len=3`, 8 batches): `loss 0.1058 -> 0.0782`, `masked_in=18.82 -> masked_pred=21.08 dB` (**`+2.26 dB`**, beating v1 peak by `+0.66 dB`), `l1_in=0.0749 -> l1_pred=0.0549` (**`-26.7%`**), `unmasked=39.38 dB`, `tce=0.0146` (`-25.9%` vs init).
    - **5-frame held-out validation** (`validate --checkpoint best --num-batches 16 --batch-size 2 --seq-len 5 --image-size 192` on `checkpoint_step=4200`): `loss_total=0.07135`, `psnr_masked_input=19.83 dB -> psnr_masked_pred=22.50 dB` (**`+2.67 dB` gain**), `l1_masked_input=0.06607 -> l1_masked_pred=0.04715` (**`-28.65%`**), `psnr_unmasked_pred=38.24 dB` (`psnr_unmasked_vs_input=44.54 dB`), `temporal_consistency_error=0.0212`, `temporal_flicker_ratio=1.0183` (down from `3.807` in v1).

## 9. Streaming Movie Uncensoring CLI (`depixy-uncensor`)
- **Binary & `mise` task**: Added [depixy-uncensor.rs](crates/depixy-train/src/bin/depixy-uncensor.rs) and `[tasks."uncensor"]` in `mise.toml` (`cargo run --release -p depixy-train --bin depixy-uncensor --features cuda -- "$@"`).
- **Direct checkpoint loading**: `load_model_from_path` accepts either a `.bpk` model file (resolving sibling `meta_<tag>.json` or `meta_best.json`, falling back to CLI `--base-channels` / `--num-temporal-blocks`) or a checkpoint directory (preferring `model_best.bpk`).
- **Localized mask detection (`depixy-data`)**: `detect_mosaic_mask` + `detect_mosaic_masks_temporal` localize periodic grid blocks (`edge_hits >= 2`, `mad <= 0.025`) and flat stepped plateaus, morphologically close + pad + outer-ring feather, and skip clean windows (`0.0` mask -> GPU passthrough).
- **Streaming `ffmpeg` I/O & codec portability (`video.rs`)**:
  - Host `ffmpeg` lacks `libx264` but ships `libopenh264`, `libsvtav1`, `libvpx-vp9`, `mpeg4`, and `ffv1`. `VideoFrameWriter` probes `-encoders` once (`OnceLock`) and maps `"auto"` cleanly to `libopenh264` (`-rc_mode quality -b:v <kbps>k`, omitting `-crf`/`-preset` which `libopenh264` rejects).
  - Never pass unconditional `-shortest` when muxing piped video with source audio: a slightly shorter AAC stream drops trailing video frames (`11` vs `12` frames). Only apply `-t <audio_limit_sec>` when `--max-frames` limits video.
  - Drain child `stderr` on a background thread in both `VideoFrameReader` and `VideoFrameWriter` to prevent pipe deadlocks.
- **Verified inference (`infer.rs`, RTX 2080)**:
  - Overlapping temporal windows (`window_frames=5, temporal_overlap=2`) with cross-faded tails, 8-px aligned spatial tiling (`tile_size=384, tile_overlap=48`) with active-tile skipping, bilinear `process_scale`, and exact unmasked `u8` preservation (`max_unmasked_diff == 0` verified in `cpu_uncensor_video_end_to_end`).
  - CUDA smoke run on `480x360` 12-frame pixelated anime clip (`model_best.bpk`, step `4200`, `--mask-mode auto`): `total_frames=12`, `processed_frames=12`, `tiles_evaluated=16`, `13.59s`, exact `ffprobe nb_frames=12` (`h264`) and `nb_frames=22` (`aac`) preserved.
  - Added TTY-aware stderr progress reporting (`InferConfig::show_progress`, `--no-progress`, frame ETA) and `-frames:v` bounded decoding via `VideoFrameReader::open_with_max_frames`.

## 10. Stage 2 Perceptual & Higher-Resolution Fine-Tuning (Laplacian + PatchGAN)
- **Stage 2 Architecture & Training Pipeline**:
  - **2nd-order Laplacian edge loss**: Added `spatial_laplacian_l1` and `DepixyLossConfig::w_laplacian` in [loss.rs](crates/depixy-model/src/loss.rs) (excluded from the autodiff graph when `w_laplacian <= 0.0` so Stage 1 numerics remain identical).
  - **Turing-WMMA-safe `PatchDiscriminator`**: Added [discriminator.rs](crates/depixy-model/src/discriminator.rs) (`stem[4->32 F32] -> s1[H/2,64] -> s2[H/4,128] -> s3[H/8,192] -> s4[H/8,256] -> head[256->1 F32]`) using `SpaceToDepthDownsample` instead of `stride=2 Conv2d` so all intermediate convolutions stay on CUDA `Cmma` Tensor Cores under AMP `F16`. Uses mask-weighted LSGAN (`0.8 * mask + 0.2` after 3x `2x2` `downsample_mask_x8`) and multi-scale L1 feature matching across `[f1..f4]`.
  - **Warm-start & G/D scheduling**: Added `--init-weights` warm-start (`load_model_from_path`, fresh step=1 optimizer) and sequential G-then-detached-D micro-batch updates in [trainer.rs](crates/depixy-train/src/trainer.rs) + `[tasks."train:stage2"]` in [mise.toml](mise.toml) and `default-run = "depixy-train"` in [Cargo.toml](crates/depixy-train/Cargo.toml).
- **Large `320px` Clip Cache (`out/clip-cache-320`)**:
  - `6000` train / `128` val `.dpxc` clips (`seq_len=5`, `max_side=320`, `seed=42`, `15 GiB`, built in `17m34s`): `1057` distinct train series across all `16/16` scene buckets (`00..0f`), `57` val series across `13` buckets, `0` series overlap with `out/clip-cache-320/val` or `out/clip-cache/val`.
- **RTX 2080 VRAM & Step Time Probe (`256x256`)**:
  - `B=2, T=5, A=2`: hit `7972-7973 MiB / 8192 MiB` (spilled over 8 GB limit; cancelled).
  - `B=1, T=5, A=4`: `6422 MiB` peak VRAM, `3390.3-3636.5ms/step` steady state (`211.54s` for 12 steps).
  - `B=2, T=4, A=2` (selected): `6158 MiB / 8192 MiB` peak VRAM, `98%` GPU utilization, `2668.5-2690.1ms/step` with PatchGAN active (`1951-2052ms/step` pre-GAN).
- **Stage 2 Training (`out/checkpoints/stage2`, `2400` steps, `lr=1.5e-4`, `w_laplacian=0.12`, `w_adv=0.015`, `w_fm=0.05`, `gan_start_step=200`, `gan_ramp_steps=250`, `disc_lr_ratio=0.5`, `1h 47m 52s`)**:
  - Warm-started from Stage 1 `model_best.bpk` (`step=4200`), zero generator AMP overflows, `loss_scale_d >= 8192`, healthy discriminator (`d=0.0995..0.2656`).
  - `val 0 -> 2200 (best) -> 2400` (`seq_len=4`, 8 batches, `256px`): `val_loss 0.0569 -> 0.0558 (step 2200) -> 0.0559`, `masked_pred 24.14 -> 24.27 dB` (`+2.12 -> +2.25 dB` gain), `l1_pred 0.0357 -> 0.0347`, `unmasked 41.47 -> 41.63 dB`, `tce 0.0191 -> 0.0186`.
- **5-Frame Held-Out Comparison (`validate --checkpoint best --seq-len 5 --batch-size 2 --num-batches 8`, shared `DepixyLossConfig::default()`)**:
  - **`out/clip-cache-320` (`256x256`)**:
    - Stage 1 (`step=4200`): `loss=0.0499`, `masked_in=22.82 -> pred=25.01 dB (+2.19 dB)`, `unmasked=40.17 dB`, `tce=0.0208`.
    - **Stage 2 (`step=2200`)**: `loss=0.0484`, `masked_in=22.82 -> pred=25.28 dB (+2.46 dB, +0.27 dB vs Stage 1)`, `l1_in=0.04209 -> l1_pred=0.03070 (-27.0%)`, `unmasked=40.34 dB` (`46.68 dB` vs input), `tce=0.0204`, `temporal_flicker_ratio=0.8108`.
  - **`out/clip-cache` (`192x192`)**: Stage 2 (`step=2200`) `loss=0.0734`, `masked_in=19.22 -> pred=22.55 dB (+3.33 dB)`, `unmasked=38.00 dB`, `tce=0.0215`.
  - Visual inspection (`val/depixy_sample` at step `2400` and `480x360` `depixy-uncensor` smoke clip): cleaner cel-shaded contours, sharper horizontal/structural line continuation across mask borders, zero checkerboard artifacts, and preserved unmasked sharpness (`nb_frames=12 h264`, `nb_frames=22 aac`).


