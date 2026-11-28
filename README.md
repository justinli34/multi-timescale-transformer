# Multi-Stream Transformer with Learned Timescales

PyTorch implementation of a shared-backbone Multi-Stream Transformer with:

- **Manifold-Constrained Hyper-Connections (mHC)** for dynamic $N \to 1$ read, shared Attention/MLP compute, and doubly stochastic ($N \times N$ Sinkhorn-Knopp) $1 \to N$ stream mixing across depth.
- **Learned Per-Stream Temporal Gating** ($S_{t,i} = (1 - g_{t,i}) S_{t-1,i} + g_{t,i} \tilde{S}_{t,i}$) computed via a chunked Tensor-Core associative scan with custom autograd backward, configurable across middle-half layers (`mid`, default), all layers (`all`), or disabled (`none`) for pure mHC ablations.
- **Modern Transformer Backbone**: RoPE, Flash Attention (`F.scaled_dot_product_attention`), SwiGLU MLP, RMSNorm, tied embeddings, chunked unembed + cross-entropy, activation/gradient checkpointing, `bf16` mixed precision (`fp32` master weights), Muon + AdamW hybrid optimization, and per-layer `torch.compile`.

## Setup

```bash
uv sync
```

For Colab + Hugging Face Hub runs (one-time setup):
```bash
uv tool install google-colab-cli
uv run hf auth login
```

## Project Scripts

All scripts are registered under `[project.scripts]` in `pyproject.toml`:
- `prepare-data` — stream, mix, tokenize (`tiktoken` `gpt2`), and optionally upload `uint16` shards to HF Hub
- `train` — pretrain with Muon+AdamW, atomic checkpointing, `metrics.jsonl` logging, and optional HF Hub sync/resume
- `test` — evaluate validation loss/perplexity, inspect per-layer stream gate distributions, and sample text
- `compare-runs` — print a side-by-side summary table from `metrics.jsonl` logs
- `colab-run` — provision a Colab VM, upload cached HF token + repo, stream a remote command live, and auto-stop the VM

---

## Default Architecture & Pretraining Config (~125M Params, 3B Tokens)

| Parameter | Default | Notes |
| --- | --- | --- |
| Model size | `d_model=768, n_heads=12, d_ff=2048, n_layers=12` | **125.4M** total (**86.8M** non-embedding, tied `gpt2` vocab padded to `50304`) |
| Streams & recurrence | `n_streams=4, recurrent_layers=mid` | Middle half: layers `(3, 4, 5, 6, 7, 8)` |
| Context & batch | `seq_len=1024, batch_size=16, grad_accum=8` | **131,072 tok/step** $\times$ `23,000` steps $\approx$ **3.01B tokens** |
| Optimizer & schedule | `optimizer=muon, lr=6e-4, warmup=500, min_lr_ratio=0.1` | Muon (`match_rms_adamw`) on shared 2D Attention/MLP weights; fused AdamW on embeddings, norms, and stream routing/gating |
| Checkpointing & logs | `save_every=1000, eval_every=500, log_every=25` | Atomic `latest.pt`, `best.pt`, and `metrics.jsonl` synced to HF Hub |

---

## End-to-End Pretraining Example (125M × 3B Tokens on Colab + HF Hub)

`colab-run` automatically uploads `~/.cache/huggingface/token` to `/root/.cache/huggingface/token` (never putting your token in shell args or CLI history), installs the repo on the VM, streams live output to your terminal, and tears down the VM in `finally:` when done.

### Step 1: Prepare & Upload the 3B-Token Mix Shard Once (Colab CPU, ~0.05 CUs)
Uses a cheap CPU VM (`--gpu none --high-mem`, ~0.08 CU/hr) to stream & tokenize 65% `fineweb-edu` + 25% `codeparrot-python` + 10% `finemath` (3B train + 10M val $\approx$ 6.0 GB) and push once to a private HF dataset repo:

```bash
uv run colab-run --gpu none --high-mem -- prepare-data --out-dir /content/data --preset mix --hf-repo <hf-user>/mst-data --hf-subdir mix-3b
```

*(Other options: `--preset fineweb` for 100% FineWeb-Edu, or `--train-tokens 5000000000 --hf-subdir mix-5b` for a 5B shard.)*

### Step 2: Pretrain the 3 Parameter-Matched 125M Models on Colab A100
Each command pulls `mix-3b` from HF Hub, syncs `latest.pt`, `best.pt`, and `metrics.jsonl` back to `<hf-user>/mst-runs/<run_name>/` every 1,000 steps, and auto-resumes from HF if re-run after a disconnect (`--resume-hf`). Pass `--wait` to poll through `503` capacity gaps, `--gpu A100,L4` for fallback priority, and `--auto-resume` to automatically recover from mid-run Colab preemptions or WebSocket drops until training finishes:

```bash
# 1) Flagship: Multi-Stream with mid-stack temporal gating (125.39M params, layers 3..8 recurrent)
uv run colab-run --gpu A100 --auto-resume -- train --data-dir /content/data --hf-data-repo <hf-user>/mst-data --hf-data-subdir mix-3b --hf-repo <hf-user>/mst-runs --checkpoint-dir /content/ckpts/multistream_mid --resume-hf

# 2) Ablation: 4-stream mHC only, no temporal gating (125.37M params)
uv run colab-run --gpu A100 --auto-resume -- train --data-dir /content/data --hf-data-repo <hf-user>/mst-data --hf-data-subdir mix-3b --hf-repo <hf-user>/mst-runs --checkpoint-dir /content/ckpts/mhc_only --recurrent-layers none --resume-hf

# 3) Baseline: Matched single-stream Transformer (125.41M params; d_ff=2112 matches total params)
uv run colab-run --gpu A100 --auto-resume -- train --data-dir /content/data --hf-data-repo <hf-user>/mst-data --hf-data-subdir mix-3b --hf-repo <hf-user>/mst-runs --checkpoint-dir /content/ckpts/baseline_1stream --n-streams 1 --recurrent-layers none --d-ff 2112 --resume-hf
```

*(Additional variants/flags: `--gpu A100,L4` for GPU fallback order, `--retry-interval 120` / `--max-restarts N` to tune `colab-run` polling and restarts, `--recurrent-layers all` for all-layer recurrence, `--grad-checkpointing` to reduce VRAM, `--optimizer adamw` for pure AdamW, or `--resume checkpoints/<run>/latest.pt` for local resume.)*

### Step 3: Evaluate, Inspect Gate Dynamics & Compare Runs
Pull checkpoints or `metrics.jsonl` from HF Hub anytime (locally on your GPU or on Colab):

```bash
# Pull best.pt from HF Hub, compute val loss/ppl, print per-layer gate stats, and sample code
uv run test --hf-repo <hf-user>/mst-runs --run-name multistream_mid --data-dir data --prompt "def binary_search(arr, target):"

# Or evaluate a local checkpoint
uv run test --checkpoint checkpoints/multistream_mid/best.pt --data-dir data --prompt "def binary_search(arr, target):"

# Print side-by-side summary table from metrics.jsonl logs
uv run compare-runs runs/colab_quick/baseline_1stream.jsonl runs/colab_quick/multistream_mid.jsonl runs/colab_quick/multistream_all.jsonl
```

---

## Local Smoke Test, Unit Tests & Profiling

```bash
# Quick local smoke shard & short run
uv run prepare-data --out-dir data --train-tokens 10000000 --val-tokens 1000000
uv run train --data-dir data --checkpoint-dir checkpoints/smoke --d-model 512 --n-heads 8 --d-ff 1408 --n-layers 10 --seq-len 512 --batch-size 8 --grad-accum 2 --steps 50

# Unit tests, lint, and type checks
uv run python -m unittest discover -s tests -v
uv run ruff check src tests
uv run ty check src tests

# Profile GPU kernels locally with NVIDIA Nsight Compute (requires elevated shell on Windows)
ncu --nvtx --nvtx-include "train_step/" --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed uv run python <profile_script.py>
```
