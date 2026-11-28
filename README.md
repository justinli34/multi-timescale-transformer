# Multi-Stream Transformer with Learned Timescales

PyTorch implementation of a shared-backbone Multi-Stream Transformer with:

- **Manifold-Constrained Hyper-Connections (mHC)** for dynamic $N \to 1$ read, shared Attention/MLP compute, and doubly stochastic ($N \times N$ Sinkhorn-Knopp) $1 \to N$ stream mixing across depth.
- **Learned Per-Stream Temporal Gating** ($S_{t,i} = (1 - g_{t,i}) S_{t-1,i} + g_{t,i} \tilde{S}_{t,i}$) computed via an $O(\log T)$ parallel associative scan across time, configurable across all layers, mid-stack layers, or disabled for pure mHC ablations.
- **Modern Transformer Backbone**: RoPE, Flash Attention (`F.scaled_dot_product_attention`), SwiGLU MLP, RMSNorm, tied embeddings, activation/gradient checkpointing, `bf16` mixed precision, and `torch.compile`.

## Setup

```bash
uv sync
```

## Workflow

### 1. Prepare Tokenized Shards (`prepare-data`)
Streams and tokenizes with `tiktoken` (`gpt2`) into flat `uint16` memory-mapped `train.bin` and `val.bin` shards. Default `--preset mix` blends 65% `HuggingFaceFW/fineweb-edu` (`sample-10BT`), 25% `codeparrot/codeparrot-clean` (Python), and 10% `HuggingFaceTB/finemath` (`finemath-4plus`). Pass `--hf-repo` to upload once to a private Hugging Face dataset repo.

```bash
# Quick local smoke shard (10M train / 1M val)
uv run prepare-data --out-dir data --train-tokens 10000000 --val-tokens 1000000

# Full 2B-token pretraining mix pushed to a private HF dataset repo
uv run prepare-data --out-dir data --preset mix --train-tokens 2000000000 --val-tokens 5000000 --hf-repo <user>/mst-data --hf-subdir mix-2b
```

### 2. Pretrain with Checkpointing, Metrics & HF Hub Sync (`train`)
Uses Muon + AdamW by default (`--optimizer muon|adamw`), chunked unembed + cross-entropy, and saves:
- `latest.pt` every `--save-every` steps & `best.pt` on improved validation loss (atomic writes for Colab safety)
- `metrics.jsonl` every `--log-every` steps (`step`, `tokens_seen`, `wall_time_s`, `train_loss`, `val_loss`, `val_ppl`, `lr`, `tok_per_sec`, `stream_gates_mean`, `stream_gates_per_layer`)
- Optional automatic push to a private Hugging Face model repo (`--hf-repo <user>/mst-runs`) on every save, plus `--hf-data-repo` to auto-pull shards and `--resume-hf` to auto-resume after Colab disconnects.

```bash
# Multi-Stream (mid-stack) pulling data from HF and syncing checkpoints/logs back to HF
uv run train --hf-data-repo <user>/mst-data --hf-data-subdir mix-2b --hf-repo <user>/mst-runs --checkpoint-dir checkpoints/multistream_mid --recurrent-layers mid --steps 30000 --batch-size 32 --grad-accum 4 --seq-len 512 --resume-hf

# Matched single-stream baseline (1 stream, no temporal gates)
uv run train --hf-data-repo <user>/mst-data --hf-data-subdir mix-2b --hf-repo <user>/mst-runs --checkpoint-dir checkpoints/baseline_1stream --n-streams 1 --recurrent-layers none --d-ff 1472 --steps 30000 --batch-size 32 --grad-accum 4 --seq-len 512 --resume-hf
```

### 3. Evaluate & Inspect Gate Dynamics (`test`)

```bash
uv run test --checkpoint checkpoints/multistream_mid/best.pt --data-dir data --prompt "def binary_search(arr, target):"
# Or pull directly from HF Hub:
uv run test --hf-repo <user>/mst-runs --run-name multistream_mid --data-dir data --prompt "def binary_search(arr, target):"
```

### 4. Running on Colab A100 via `google-colab-cli`

Install the CLI once (`uv tool install google-colab-cli`) and sign in locally to Hugging Face (`uv run hf auth login`). To pass your HF credentials to an ephemeral Colab VM without putting the token in shell args or CLI history logs, upload the cached token file directly:

```bash
# 1. Provision an A100 runtime
colab new -s mst-run --gpu A100

# 2. Upload your cached HF token (automatically read by huggingface_hub and wiped on `colab stop`)
colab upload -s mst-run ~/.cache/huggingface/token /root/.cache/huggingface/token

# 3. Upload/install the repo, run prepare-data / train with --hf-repo, then tear down the VM when done
colab stop -s mst-run
```

### 5. Unit Tests

```bash
uv run python -m unittest discover -s tests -v
```
