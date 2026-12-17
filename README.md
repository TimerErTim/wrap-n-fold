# depixy

Anime video depixelizer built in pure Rust with [Burn](https://burn.dev/) (`0.21`), CUDA acceleration, custom TensorBoard event logging (`crates/tensorboard-logger`), and `mise` task management.

## Workspace Crates

- `crates/tensorboard-logger`: Pure-Rust TFRecord / TFEvent writer for scalars, text, histograms, and PNG image comparison grids.
- `crates/depixy-data`: Video discovery, `ffprobe`/`ffmpeg` raw RGB clip streaming, pre-existing mosaic filtering, temporally-stable random-region pixelation, JPEG simulation, and clip-consistent anime augmentations.
- `crates/depixy-model`: Spatio-temporal residual U-Net (`DepixyNet<B>`) with channel attention, 3D temporal bottleneck, autodiff-safe `InterpolateMode::Nearest` + `Conv2d` upsampling, and composite masked/edge/temporal losses.
- `crates/depixy-train`: Infinite/bounded CUDA training loop, atomic `BurnpackStore` + `NamedMpkFileRecorder` checkpointing and resume, validation, and TensorBoard logging.

## Quickstart

```bash
# 1. Provision user-local CUDA NVRTC + headers (no sudo required)
mise run setup:cuda

# 2. Build workspace with CUDA support
mise run build

# 3. Run CPU unit tests
mise run test

# 4. Run CUDA integration tests
mise run test:cuda

# 5. Run bounded CUDA smoke training
mise run train:smoke

# 6. Inspect TensorBoard metrics and depixelation comparison grids
mise run run:tensorboard
```
