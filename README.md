# Multi-Stream Transformer with Learned Timescales

PyTorch implementation of a shared-backbone Multi-Stream Transformer with:

- **Manifold-Constrained Hyper-Connections (mHC)** for dynamic $N \to 1$ read, shared Attention/MLP compute, and doubly stochastic ($N \times N$ Sinkhorn-Knopp) $1 \to N$ stream mixing across depth.
- **Learned Per-Stream Temporal Gating** ($S_{t,i} = (1 - g_{t,i}) S_{t-1,i} + g_{t,i} \tilde{S}_{t,i}$) computed via a chunked Tensor-Core associative scan with custom autograd backward, configurable across all layers, mid-stack layers, or disabled for pure mHC ablations.
- **Modern Transformer Backbone**: RoPE, Flash Attention (`F.scaled_dot_product_attention`), SwiGLU MLP, RMSNorm, tied embeddings, chunked unembed + cross-entropy, activation/gradient checkpointing, `bf16` mixed precision (with `fp32` master weights), Muon + AdamW hybrid optimization, and per-layer `torch.compile`.

## Setup

```bash
uv sync
```

## Project Scripts

All scripts are registered under `[project.scripts]` in `pyproject.toml`:
- `prepare-data` — stream, mix, tokenize (`tiktoken` `gpt2`), and optionally upload `uint16` shards to HF Hub
- `train` — pretrain with Muon+AdamW, atomic checkpointing, `metrics.jsonl` logging, and optional HF Hub sync/resume
- `test` — evaluate validation loss/perplexity, inspect per-layer stream gate distributions, and sample text
- `compare-runs` — print a side-by-side summary table from `metrics.jsonl` logs
- `colab-run` — provision a Colab GPU VM, upload cached HF token + repo, stream a remote command live, and auto-stop the VM

---

## Workflow

### 1. Prepare Tokenized Shards (`prepare-data`)
Streams and tokenizes with `tiktoken` (`gpt2`) into flat `uint16` memory-mapped `train.bin` and `val.bin` shards.
- `--preset mix` *(default)*: 65% `HuggingFaceFW/fineweb-edu` (`sample-10BT`), 25% `codeparrot/codeparrot-clean` (Python), 10% `HuggingFaceTB/finemath` (`finemath-4plus`)
- `--preset fineweb`: 100% `HuggingFaceFW/fineweb-edu` (`sample-10BT`)

```bash
# Quick local smoke shard (10M train / 1M val)
uv run prepare-data --out-dir data --train-tokens 10000000 --val-tokens 1000000

# FineWeb-Edu only
uv run prepare-data --out-dir data_fw --preset fineweb --train-tokens 100000000 --val-tokens 2000000

# Full 2B-token mix pushed once to a private HF dataset repo
uv run prepare-data --out-dir data --preset mix --train-tokens 2000000000 --val-tokens 5000000 --hf-repo <user>/mst-data --hf-subdir mix-2b
```

### 2. Pretrain with Checkpointing, Metrics & HF Hub Sync (`train`)
Uses Muon + AdamW by default (`--optimizer muon|adamw`; Muon runs only on shared 2D Attention/MLP weights while embeddings, norms, and stream routing/gating stay on AdamW). Saves:
- `latest.pt` every `--save-every` steps & `best.pt` on improved validation loss (atomic writes)
- `metrics.jsonl` every `--log-every` steps (`step`, `tokens_seen`, `wall_time_s`, `train_loss`, `val_loss`, `val_ppl`, `lr`, `tok_per_sec`, `stream_gates_mean`, `stream_gates_per_layer`)
- Optional automatic HF Hub push (`--hf-repo`), shard pull (`--hf-data-repo`), and auto-resume (`--resume-hf`)

```bash
# 1) Multi-Stream (mid-stack recurrence — best performing in quick A100 comparison)
uv run train --hf-data-repo <user>/mst-data --hf-data-subdir mix-2b --hf-repo <user>/mst-runs --checkpoint-dir checkpoints/multistream_mid --recurrent-layers mid --steps 30000 --batch-size 32 --grad-accum 4 --seq-len 512 --resume-hf

# 2) Multi-Stream (all layers recurrent)
uv run train --hf-data-repo <user>/mst-data --hf-data-subdir mix-2b --hf-repo <user>/mst-runs --checkpoint-dir checkpoints/multistream_all --recurrent-layers all --steps 30000 --batch-size 32 --grad-accum 4 --seq-len 512 --resume-hf

# 3) mHC-only ablation (4 streams, no temporal gating)
uv run train --hf-data-repo <user>/mst-data --hf-data-subdir mix-2b --hf-repo <user>/mst-runs --checkpoint-dir checkpoints/mhc_only --n-streams 4 --recurrent-layers none --steps 30000 --batch-size 32 --grad-accum 4 --seq-len 512 --resume-hf

# 4) Parameter-matched single-stream baseline (1 stream, no temporal gates)
uv run train --hf-data-repo <user>/mst-data --hf-data-subdir mix-2b --hf-repo <user>/mst-runs --checkpoint-dir checkpoints/baseline_1stream --n-streams 1 --recurrent-layers none --d-ff 1472 --steps 30000 --batch-size 32 --grad-accum 4 --seq-len 512 --resume-hf

# Local resume, gradient checkpointing (lower VRAM), or pure AdamW:
uv run train --data-dir data --checkpoint-dir checkpoints/multistream_mid --resume checkpoints/multistream_mid/latest.pt --grad-checkpointing --optimizer adamw
```

### 3. Evaluate, Inspect Gate Dynamics & Compare Runs (`test`, `compare-runs`)

```bash
# Evaluate a local checkpoint
uv run test --checkpoint checkpoints/multistream_mid/best.pt --data-dir data --prompt "def binary_search(arr, target):"

# Pull and evaluate directly from HF Hub
uv run test --hf-repo <user>/mst-runs --run-name multistream_mid --data-dir data --prompt "def binary_search(arr, target):"

# Compare saved metrics.jsonl logs side by side
uv run compare-runs runs/colab_quick/baseline_1stream.jsonl runs/colab_quick/multistream_mid.jsonl runs/colab_quick/multistream_all.jsonl
```

### 4. One-Command Colab A100 Runs (`colab-run`)

Install `google-colab-cli` once (`uv tool install google-colab-cli`) and log into Hugging Face locally (`uv run hf auth login`).

`colab-run` provisions the GPU VM, uploads your cached `~/.cache/huggingface/token` directly to `/root/.cache/huggingface/token` (never putting the token in shell args or CLI history logs), bundles & installs the repo, streams live training output to your terminal, and **always stops the VM on exit** (pass `--keep` to leave it running, or `--reuse` to attach to an existing session):

```bash
# Step 1: Prepare a 2B-token shard on Colab and push once to HF Hub
uv run colab-run --gpu A100 -- prepare-data --out-dir /content/data --preset mix --train-tokens 2000000000 --val-tokens 5000000 --hf-repo <user>/mst-data --hf-subdir mix-2b

# Step 2: Pretrain on Colab A100 (pulls shard from HF, syncs checkpoints & metrics.jsonl back to HF, auto-stops VM)
uv run colab-run --gpu A100 -- train --data-dir /content/data --hf-data-repo <user>/mst-data --hf-data-subdir mix-2b --hf-repo <user>/mst-runs --checkpoint-dir /content/ckpts/multistream_mid --recurrent-layers mid --steps 30000 --batch-size 32 --grad-accum 4 --seq-len 512 --resume-hf
```

### 5. Unit Tests & Profiling

```bash
# Run unit tests, lint, and type checks
uv run python -m unittest discover -s tests -v
uv run ruff check src tests
uv run ty check src tests

# Profile GPU kernels locally with NVIDIA Nsight Compute (requires elevated shell on Windows)
ncu --nvtx --nvtx-include "train_step/" --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed uv run python <profile_script.py>
```
