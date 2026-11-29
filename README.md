# Multi-Stream Transformer with Learned Timescales

PyTorch implementation of a shared-backbone Multi-Stream Transformer with:

- **Manifold-Constrained Hyper-Connections (mHC)** for dynamic $N \to 1$ read, shared Attention/MLP compute, and doubly stochastic ($N \times N$ Sinkhorn-Knopp) $1 \to N$ stream mixing across depth.
- **Learned Per-Stream Temporal Gating** ($S_{t,i} = (1 - g_{t,i}) S_{t-1,i} + g_{t,i} \tilde{S}_{t,i}$) computed via a chunked Tensor-Core associative scan with custom autograd backward, configurable across middle-half layers (`mid`, default), all layers (`all`), or disabled (`none`) for pure mHC ablations.
- **Modern Transformer Backbone**: RoPE, Flash Attention (`F.scaled_dot_product_attention`), SwiGLU MLP, RMSNorm, tied embeddings, chunked unembed + cross-entropy, activation/gradient checkpointing, `bf16` mixed precision (`fp32` master weights), Muon + AdamW hybrid optimization, and per-layer `torch.compile`.

## Setup

```bash
uv sync
```

For syncing shards and checkpoints with Hugging Face Hub (used by cloud runs or optional local backup):
```bash
uv run hf auth login
```

Then install the cloud CLI you plan to use (none needed for local GPU runs):
- **Modal:** `uv tool install modal && modal setup`
- **Google Colab:** `uv tool install google-colab-cli`

## Project Scripts

All scripts are registered under `[project.scripts]` in `pyproject.toml`:
- `prepare-data` — stream, mix, tokenize (`tiktoken` `gpt2`), and optionally upload `uint16` shards to HF Hub
- `train` — pretrain with Muon+AdamW, atomic checkpointing, `metrics.jsonl` logging, and optional HF Hub sync/resume
- `test` — evaluate validation loss/perplexity, inspect per-layer stream gate distributions, and sample text
- `compare-runs` — print a side-by-side summary table from `metrics.jsonl` logs
- `modal-run` — *(optional)* run commands on a Modal GPU/CPU container with a persistent Volume, cached HF token secret, and preemption retries
- `colab-run` — *(optional)* provision a Colab VM, upload cached HF token + repo, stream output live, and auto-stop the VM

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

## End-to-End Pretraining (125M × 2B Tokens)

Pick **Modal**, **Google Colab**, or **Local GPU** below—all three train the exact same 3 parameter-matched 125M models (`131,072 tok/step × 15,260 steps ≈ 2.00B tokens`, `--warmup-steps 400`, 819k-token validation slice) and can resume from each other seamlessly via `--resume-hf`. Both `modal-run` and `colab-run` forward `~/.cache/huggingface/token` securely without exposing it in shell args or history.

### Step 1: Prepare & Upload the 5B-Token Mix Shard Once
Streams & tokenizes 65% `fineweb-edu` + 25% `codeparrot-python` + 10% `finemath` (5B train + 10M val $\approx$ 10.0 GB) and optionally pushes once to a private HF dataset repo:

<details>
<summary><strong>Modal CPU</strong> (caches directly on the <code>/vol</code> Volume and pushes to HF Hub)</summary>

```bash
uv run modal-run --app mst-data --gpu none --cpu 8 --memory 32768 -- prepare-data --out-dir /vol/data/mix-5b --preset mix --train-tokens 5000000000 --hf-repo justinli34/mst-data --hf-subdir mix-5b
```

</details>

<details>
<summary><strong>Google Colab CPU</strong> (<code>--gpu none --high-mem</code>, ~0.08 CU/hr)</summary>

```bash
uv run colab-run --gpu none --high-mem -- prepare-data --out-dir /content/data --preset mix --train-tokens 5000000000 --hf-repo justinli34/mst-data --hf-subdir mix-5b
```

</details>

<details>
<summary><strong>Local</strong> (writes to <code>data/mix-5b/</code>; omit <code>--hf-repo</code> to keep local-only)</summary>

```bash
uv run prepare-data --out-dir data/mix-5b --preset mix --train-tokens 5000000000 --hf-repo justinli34/mst-data --hf-subdir mix-5b
```

</details>

*(Other options: `--preset fineweb` for 100% FineWeb-Edu, or omit `--train-tokens` for the 3B default.)*

### Step 2: Pretrain the 3 Parameter-Matched 125M Models

<details>
<summary><strong>Option A: Modal (4×H100 DDP)</strong> — fast ~45–55 min run (<code>32×1×4</code> batch, <code>/vol</code> cache, detached + preemption retries)</summary>

Uses `modal-run`'s default `--gpu H100:4` (auto-launches `torchrun` DDP across all 4 GPUs), matching the exact `131,072 tok/step` global batch (`4 × 32 × 1 × 1024`) and `819k`-token validation slice (`32 × 25 = 16 × 50`), caching `mix-5b` and checkpoints on the persistent Modal Volume (`/vol`), and saving an emergency `latest.pt` on `SIGINT` preemption before Modal retries:

```bash
# 1) Flagship: Multi-Stream with mid-stack temporal gating (125.39M params, layers 3..8 recurrent)
uv run modal-run --app mst-mid --gpu H100:4 --detach -- train --batch-size 32 --grad-accum 1 --eval-batches 25 --save-every 2000 --data-dir /vol/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b --hf-repo justinli34/mst-runs --checkpoint-dir /vol/ckpts/multistream_mid_mix5b_2b --steps 15260 --warmup-steps 400 --resume-hf

# 2) Ablation: 4-stream mHC only, no temporal gating (125.37M params)
uv run modal-run --app mst-mhc --gpu H100:4 --detach -- train --batch-size 32 --grad-accum 1 --eval-batches 25 --save-every 2000 --data-dir /vol/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b --hf-repo justinli34/mst-runs --checkpoint-dir /vol/ckpts/mhc_only_mix5b_2b --recurrent-layers none --steps 15260 --warmup-steps 400 --resume-hf

# 3) Baseline: Matched single-stream Transformer (125.41M params; d_ff=2112 matches total params)
uv run modal-run --app mst-base --gpu H100:4 --detach -- train --batch-size 32 --grad-accum 1 --eval-batches 25 --save-every 2000 --data-dir /vol/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b --hf-repo justinli34/mst-runs --checkpoint-dir /vol/ckpts/baseline_1stream_mix5b_2b --n-streams 1 --recurrent-layers none --d-ff 2112 --steps 15260 --warmup-steps 400 --resume-hf
```

*(Other GPU counts keep identical math: **1×H100** → `--gpu H100` with `--batch-size 32 --grad-accum 4 --eval-batches 25 --save-every 1000`; **8×H100** → `--gpu H100:8` with `--batch-size 16 --grad-accum 1 --eval-batches 50 --save-every 2500`. Extra flags: `--gpu H100:4,A100-80GB:4`, `--max-retries N`, `--volume <name>`.)*

</details>

<details>
<summary><strong>Option B: Google Colab (A100)</strong> — <code>16×8</code> batch, <code>--auto-resume</code> across disconnects</summary>

Pulls `mix-5b` from HF Hub, syncs `latest.pt`, `best.pt`, and `metrics.jsonl` every 500 steps, and polls/restarts automatically across Colab capacity gaps or preemptions:

```bash
# 1) Flagship: Multi-Stream with mid-stack temporal gating (125.39M params, layers 3..8 recurrent)
uv run colab-run --session mst-mid --gpu A100 --auto-resume --retry-interval 60 -- train --save-every 500 --data-dir /content/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b --hf-repo justinli34/mst-runs --checkpoint-dir /content/ckpts/multistream_mid_mix5b_2b --steps 15260 --warmup-steps 400 --resume-hf

# 2) Ablation: 4-stream mHC only, no temporal gating (125.37M params)
uv run colab-run --session mst-mhc --gpu A100 --auto-resume --retry-interval 60 -- train --save-every 500 --data-dir /content/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b --hf-repo justinli34/mst-runs --checkpoint-dir /content/ckpts/mhc_only_mix5b_2b --recurrent-layers none --steps 15260 --warmup-steps 400 --resume-hf

# 3) Baseline: Matched single-stream Transformer (125.41M params; d_ff=2112 matches total params)
uv run colab-run --session mst-base --gpu A100 --auto-resume --retry-interval 60 -- train --save-every 500 --data-dir /content/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b --hf-repo justinli34/mst-runs --checkpoint-dir /content/ckpts/baseline_1stream_mix5b_2b --n-streams 1 --recurrent-layers none --d-ff 2112 --steps 15260 --warmup-steps 400 --resume-hf
```

*(Extra flags: `--gpu A100,L4` for GPU fallback order, `--retry-interval N`, `--max-restarts N`.)*

</details>

<details>
<summary><strong>Option C: Local GPU</strong> — direct <code>uv run train</code> (with optional HF Hub sync)</summary>

Runs directly on your local CUDA GPU (pulls `mix-5b` into `data/mix-5b/` if not already present, and syncs checkpoints to HF Hub; omit `--hf-data-repo`, `--hf-repo`, and `--resume-hf` and pass `--resume checkpoints/<run>/latest.pt` for fully offline local runs):

```bash
# 1) Flagship: Multi-Stream with mid-stack temporal gating (125.39M params, layers 3..8 recurrent)
uv run train --save-every 500 --data-dir data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b --hf-repo justinli34/mst-runs --checkpoint-dir checkpoints/multistream_mid_mix5b_2b --steps 15260 --warmup-steps 400 --resume-hf

# 2) Ablation: 4-stream mHC only, no temporal gating (125.37M params)
uv run train --save-every 500 --data-dir data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b --hf-repo justinli34/mst-runs --checkpoint-dir checkpoints/mhc_only_mix5b_2b --recurrent-layers none --steps 15260 --warmup-steps 400 --resume-hf

# 3) Baseline: Matched single-stream Transformer (125.41M params; d_ff=2112 matches total params)
uv run train --save-every 500 --data-dir data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b --hf-repo justinli34/mst-runs --checkpoint-dir checkpoints/baseline_1stream_mix5b_2b --n-streams 1 --recurrent-layers none --d-ff 2112 --steps 15260 --warmup-steps 400 --resume-hf
```

*(For 12–16 GB consumer GPUs, add `--batch-size 4 --grad-accum 32 --eval-batches 200 --grad-checkpointing` to keep the exact same `131,072 tok/step` batch size and `819k` val slice within VRAM. For local multi-GPU DDP, replace `uv run train` with `uv run torchrun --standalone --nproc_per_node=N -m multi_timescale_transformer.cli` and divide `--grad-accum` by `N`.)*

</details>

*(Common training flags across all backends: `--recurrent-layers all` for all-layer recurrence, `--grad-checkpointing` to reduce VRAM, `--optimizer adamw` for pure AdamW, or `--resume checkpoints/<run>/latest.pt` for local-only resume.)*

### Step 3: Evaluate, Inspect Gate Dynamics & Compare Runs
Pull checkpoints or `metrics.jsonl` from HF Hub anytime (locally on your GPU or on a cloud VM):

```bash
# Pull best.pt from HF Hub, compute val loss/ppl, print per-layer gate stats, and sample code
uv run test --hf-repo justinli34/mst-runs --run-name multistream_mid_mix5b_2b --data-dir data/mix-5b --prompt "def binary_search(arr, target):"

# Or evaluate a local checkpoint
uv run test --checkpoint checkpoints/multistream_mid_mix5b_2b/best.pt --data-dir data/mix-5b --prompt "def binary_search(arr, target):"

# Print side-by-side summary table from metrics.jsonl logs
uv run compare-runs checkpoints/baseline_1stream_mix5b_2b/metrics.jsonl checkpoints/mhc_only_mix5b_2b/metrics.jsonl checkpoints/multistream_mid_mix5b_2b/metrics.jsonl
```

---

## v2 4k Context 2×2 Experiments (Full Attention vs. 3:1 SWA)

See [docs/writeup.pdf](docs/writeup.pdf) ([docs/writeup.typ](docs/writeup.typ)) for the full writeup, tables, and figures. All four 4k runs (`131,072 tok/step × 15,260 steps = 2.000B tokens`, `lr=1e-3`, `readout_mode=linear`) were launched on Modal `4×H100` from commit `0150153`:

```bash
# 1) mHC Full Attention (125.37M params)
uv run modal-run --app mst-mhc-4k --gpu H100:4 --detach -- train \
  --seq-len 4096 --batch-size 8 --grad-accum 1 --eval-batches 25 --save-every 2000 \
  --lr 1e-3 --data-dir /vol/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b \
  --hf-repo justinli34/mst-runs --checkpoint-dir /vol/ckpts/mhc_full_4k_2b \
  --recurrent-layers none --readout-mode linear --steps 15260 --warmup-steps 400 --resume-hf

# 2) MST v2 Full Attention (125.15M params; per-channel rank-64, Chrono init, EOT reset, learned s_init)
uv run modal-run --app mst-v2-4k --gpu H100:4 --detach -- train \
  --seq-len 4096 --batch-size 8 --grad-accum 1 --eval-batches 25 --save-every 2000 \
  --lr 1e-3 --data-dir /vol/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b \
  --hf-repo justinli34/mst-runs --checkpoint-dir /vol/ckpts/mst_v2_full_4k_2b \
  --d-ff 1968 --recurrent-layers 2,3,4,5,6 --gate-mode channel --gate-rank 64 \
  --learned-init-state --reset-on-eot --readout-mode linear --steps 15260 --warmup-steps 400 --resume-hf

# 3) mHC 3:1 SWA (W=512, global every 4th layer, 125.37M params)
uv run modal-run --app mst-mhc-swa-4k --gpu H100:4 --detach -- train \
  --seq-len 4096 --batch-size 8 --grad-accum 1 --eval-batches 25 --save-every 2000 \
  --lr 1e-3 --data-dir /vol/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b \
  --hf-repo justinli34/mst-runs --checkpoint-dir /vol/ckpts/mhc_swa3to1_4k_2b \
  --recurrent-layers none --readout-mode linear --swa-window 512 --swa-full-every 4 \
  --steps 15260 --warmup-steps 400 --resume-hf

# 4) MST v2 3:1 SWA (W=512, global every 4th layer, 125.15M params)
uv run modal-run --app mst-v2-swa-4k --gpu H100:4 --detach -- train \
  --seq-len 4096 --batch-size 8 --grad-accum 1 --eval-batches 25 --save-every 2000 \
  --lr 1e-3 --data-dir /vol/data --hf-data-repo justinli34/mst-data --hf-data-subdir mix-5b \
  --hf-repo justinli34/mst-runs --checkpoint-dir /vol/ckpts/mst_v2_swa3to1_4k_2b \
  --d-ff 1968 --recurrent-layers 2,3,4,5,6 --gate-mode channel --gate-rank 64 \
  --learned-init-state --reset-on-eot --readout-mode linear --swa-window 512 --swa-full-every 4 \
  --steps 15260 --warmup-steps 400 --resume-hf
```

### Evaluation & Writeup Reproduction

```bash
# Compare training logs (wall time, tok/s, spikes, step-by-step 819k val loss)
uv run python scripts/analyze_logs.py \
  checkpoints/mhc_full_4k_2b checkpoints/mst_v2_full_4k_2b \
  checkpoints/mhc_swa3to1_4k_2b checkpoints/mst_v2_swa3to1_4k_2b

# Full 9.81M validation eval + paired t-tests + 8k/16k extrapolation + 2x1536 ICL copy + gate ablations
uv run python scripts/eval_suite.py \
  --val-path data/mix-5b/val.bin \
  --checkpoints checkpoints/mhc_swa3to1_4k_2b/best.pt checkpoints/mst_v2_swa3to1_4k_2b/best.pt \
  --seq-len 4096 --extrap-lengths 8192 16384 --icl-copy --gate-ablations \
  --out eval_swa_results.json

# Regenerate vector figures and recompile the Typst writeup
uv run python scripts/generate_figures.py
typst compile docs/writeup.typ docs/writeup.pdf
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
