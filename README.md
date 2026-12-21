# wrap-n-fold

Flow-matching diffusion model for sequence-guided protein backbone folding in pure Rust with Burn (`0.22`), coarse-to-fine dihedral refinement, and TensorBoard logging.

## Workspace Crates

- `crates/wrapnfold-model`: Torus math, protein chain representations, NeRF-style backbone reconstruction, coarse-to-fine Transformer flow model (`WrapnfoldModel`), geodesic/distogram losses, and structural accuracy metrics (RMSD, TM-score, lDDT, Ramachandran, Rama-Z).
- `crates/wrapnfold-dataload`: CATH domain dataset loading, cluster-aware train/test splitting, dihedral/coordinate extraction, and variable-length batching with flow-matching interpolation.
- `crates/wrapnfold-train`: Training loop wiring, `tboard`-based TensorBoard `MetricLogger`, dataset inspection binary, and CLI.

## Commands

```bash
# Build workspace
mise run build

# Run tests
mise run test

# Inspect CATH dataset splits
cargo run --release -p wrapnfold-train --bin inspect_dataset

# Format and lint
mise run fmt:rust
mise run clippy:rust

# Start TensorBoard
mise run run:tensorboard
```
