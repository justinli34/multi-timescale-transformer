import contextlib
import importlib.util
import json
import math
import os
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from multi_timescale_transformer.data import BatchPrefetcher, TokenDataset
from multi_timescale_transformer.hub import push_run_files
from multi_timescale_transformer.transformer import MultiStreamTransformer

OptimizerName = Literal["muon", "adamw"]


def compile_model(model: MultiStreamTransformer) -> nn.Module:
    """Compile transformer layers with torch.compile when Inductor is available, else return eager model.

    Compiling per-layer avoids unrolling N_layers x Sinkhorn x chunked-CE into one giant FX graph,
    giving fast compile times (~5-10s) and full Triton fusion across Attention, SwiGLU, mHC, and norms.
    """
    device = next(model.parameters()).device
    if device.type == "cuda" and importlib.util.find_spec("triton") is None:
        print("torch.compile skipped on CUDA (triton is not installed); running eager mode.", flush=True)
        return model
    # Heterogeneous layers (recurrent/non-recurrent x SWA/full x train/eval) can exceed Dynamo's default 8-entry limit
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
    for layer in model.layers:
        layer.compile()
    model.readout.compile()
    return model


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def build_optimizers(
    model: MultiStreamTransformer,
    *,
    optimizer: OptimizerName = "muon",
    lr: float = 6e-4,
    muon_lr: float | None = None,
    weight_decay: float = 0.1,
) -> list[tuple[torch.optim.Optimizer, float]]:
    """Build optimizer(s) paired with their peak LR.

    With optimizer='muon':
      - torch.optim.Muon (adjust_lr_fn='match_rms_adamw') on shared 2D Attention/MLP matrices
      - fused AdamW on embeddings, norms, biases, and multi-stream routing/gating weights
    """
    device = next(model.parameters()).device
    fused = device.type == "cuda"
    muon_params, adamw_decay, adamw_nodecay = model.parameter_groups()

    if optimizer == "muon" and muon_params:
        effective_muon_lr = lr if muon_lr is None else muon_lr
        muon_opt = torch.optim.Muon(
            muon_params,
            lr=effective_muon_lr,
            weight_decay=weight_decay,
            momentum=0.95,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw",
        )
        adamw_opt = torch.optim.AdamW(
            [
                {"params": adamw_decay, "weight_decay": weight_decay},
                {"params": adamw_nodecay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),
            fused=fused,
        )
        return [(muon_opt, effective_muon_lr), (adamw_opt, lr)]

    adamw_opt = torch.optim.AdamW(
        [
            {"params": muon_params + adamw_decay, "weight_decay": weight_decay},
            {"params": adamw_nodecay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=fused,
    )
    return [(adamw_opt, lr)]


def save_checkpoint(
    path: Path,
    model: MultiStreamTransformer,
    optimizers: torch.optim.Optimizer | list[torch.optim.Optimizer] | None = None,
    *,
    step: int = 0,
    tokens_seen: int = 0,
    wall_time_s: float = 0.0,
    val_loss: float | None = None,
    best_val_loss: float = float("inf"),
    train_config: dict[str, Any] | None = None,
) -> None:
    """Atomically save model, optimizer(s), and training state so disconnects never corrupt checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "model_config": model.config,
        "step": step,
        "tokens_seen": tokens_seen,
        "wall_time_s": wall_time_s,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "train_config": train_config or {},
    }
    if isinstance(optimizers, list):
        payload["optimizers"] = [opt.state_dict() for opt in optimizers]
    elif optimizers is not None:
        payload["optimizers"] = [optimizers.state_dict()]

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _append_metrics(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class _AsyncHubPusher:
    """Background HF Hub uploader so GPUs never block on checkpoint uploads."""

    def __init__(self, checkpoint_dir: Path, hf_repo: str, run_name: str, *, private: bool = True) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.hf_repo = hf_repo
        self.run_name = run_name
        self.private = private
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf-push")
        self._pending: Future[bool] | None = None
        self._pending_had_best = False

    def _stage_files(self, filenames: list[str]) -> tuple[Path, list[str]]:
        stage_dir = self.checkpoint_dir / ".hf_stage"
        shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged: list[str] = []
        for name in filenames:
            src = self.checkpoint_dir / name
            if not src.exists():
                continue
            dst = stage_dir / name
            # Copy append-only logs (mutated in-place); hardlink immutable atomic checkpoints when possible.
            if name.endswith(".jsonl"):
                shutil.copy2(src, dst)
            else:
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            staged.append(name)
        return stage_dir, staged

    def _push_worker(self, stage_dir: Path, filenames: list[str], step: int) -> bool:
        try:
            push_run_files(stage_dir, self.hf_repo, self.run_name, filenames, step=step, private=self.private)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[hub] warning: failed to push step {step} to {self.hf_repo}/{self.run_name}: {exc}", flush=True)
            return False
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def _drain_pending(self) -> bool:
        """Wait for any in-flight upload; returns True if a failed push contained best.pt."""
        if self._pending is None:
            return False
        ok = self._pending.result()
        retry_best = self._pending_had_best and not ok
        self._pending = None
        self._pending_had_best = False
        return retry_best

    def submit(self, filenames: list[str], *, step: int) -> None:
        retry_best = self._drain_pending()
        files = list(filenames)
        if retry_best and "best.pt" not in files:
            files.append("best.pt")
        stage_dir, staged = self._stage_files(files)
        if not staged:
            shutil.rmtree(stage_dir, ignore_errors=True)
            return
        self._pending_had_best = "best.pt" in staged
        self._pending = self._executor.submit(self._push_worker, stage_dir, staged, step)

    def close(self, *, wait: bool = True) -> None:
        if wait:
            self._drain_pending()
        self._executor.shutdown(wait=wait, cancel_futures=not wait)


def load_checkpoint(
    path: Path,
    device: torch.device,
    *,
    gradient_checkpointing: bool = False,
) -> tuple[MultiStreamTransformer, dict[str, Any]]:
    """Load a MultiStreamTransformer and checkpoint metadata from disk."""
    ckpt: dict[str, Any] = torch.load(path, map_location=device, weights_only=True)
    model = MultiStreamTransformer(
        **ckpt["model_config"],
        gradient_checkpointing=gradient_checkpointing,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def pretrain(
    model: MultiStreamTransformer,
    train_dataset: TokenDataset,
    val_dataset: TokenDataset,
    *,
    seq_len: int,
    batch_size: int,
    grad_accum_steps: int = 1,
    total_steps: int = 10_000,
    optimizer: OptimizerName = "muon",
    lr: float = 6e-4,
    muon_lr: float | None = None,
    min_lr_ratio: float = 0.1,
    warmup_steps: int = 200,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    log_every: int = 25,
    eval_every: int = 250,
    eval_batches: int = 50,
    save_every: int = 500,
    keep_step_checkpoints: bool = False,
    checkpoint_dir: Path = Path("checkpoints"),
    resume_from: Path | None = None,
    hf_repo: str | None = None,
    run_name: str | None = None,
    hf_private: bool = True,
    use_amp: bool = True,
    compile: bool = True,
    seed: int = 42,
    rank: int = 0,
    local_rank: int = 0,
    world_size: int = 1,
) -> dict[str, float]:
    """Step-based pretraining loop with Muon+AdamW, optional DDP, chunked CE, JSONL metrics, and atomic checkpointing."""
    is_distributed = world_size > 1 and dist.is_available() and dist.is_initialized()
    is_main = rank == 0

    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_enabled = use_amp and device.type == "cuda"

    opt_specs = build_optimizers(model, optimizer=optimizer, lr=lr, muon_lr=muon_lr, weight_decay=weight_decay)
    optimizers = [opt for opt, _ in opt_specs]

    start_step = 0
    tokens_seen = 0
    prior_wall_time_s = 0.0
    best_val_loss = float("inf")
    if resume_from is not None:
        ckpt: dict[str, Any] = torch.load(resume_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        saved_opts = ckpt.get("optimizers")
        if saved_opts is None and "optimizer" in ckpt:
            saved_opts = [ckpt["optimizer"]]
        if saved_opts is not None and len(saved_opts) == len(optimizers):
            for opt, state in zip(optimizers, saved_opts, strict=True):
                opt.load_state_dict(state)
        start_step = int(ckpt.get("step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", start_step * batch_size * grad_accum_steps * world_size * seq_len))
        prior_wall_time_s = float(ckpt.get("wall_time_s", 0.0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if is_main:
            print(f"Resumed from {resume_from} at step {start_step} (best val loss {best_val_loss:.4f})", flush=True)

    run_model: nn.Module = compile_model(model) if compile else model
    ddp_model: DDP | None = None
    if is_distributed:
        ddp_kwargs: dict[str, Any] = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        ddp_model = DDP(run_model, **ddp_kwargs)
    train_model: nn.Module = ddp_model if ddp_model is not None else run_model

    prefetcher = BatchPrefetcher(
        train_dataset,
        batch_size,
        seq_len,
        device,
        start_offset=tokens_seen,
        rank=rank,
        world_size=world_size,
    )
    metrics_path = checkpoint_dir / "metrics.jsonl"

    train_config = {
        "seq_len": seq_len,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "world_size": world_size,
        "total_steps": total_steps,
        "optimizer": optimizer,
        "lr": lr,
        "muon_lr": muon_lr,
        "min_lr_ratio": min_lr_ratio,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
    }
    tokens_per_step = batch_size * grad_accum_steps * world_size * seq_len
    n_params = sum(p.numel() for p in model.parameters())
    if is_main:
        world_suffix = f" x {world_size} GPUs" if world_size > 1 else ""
        batch_desc = (
            f"{batch_size}x{grad_accum_steps}x{world_size}x{seq_len}"
            if world_size > 1
            else f"{batch_size}x{grad_accum_steps}x{seq_len}"
        )
        print(
            f"Training {n_params / 1e6:.2f}M params ({optimizer}) on {device}{world_suffix} | "
            f"{tokens_per_step:,} tok/step ({batch_desc}) | "
            f"steps {start_step} -> {total_steps}",
            flush=True,
        )

    last_train_loss = float("nan")
    last_val_loss = best_val_loss
    best_updated_since_push = False
    hf_run_name = run_name or checkpoint_dir.name
    hub_pusher = (
        _AsyncHubPusher(checkpoint_dir, hf_repo, hf_run_name, private=hf_private)
        if (hf_repo is not None and is_main)
        else None
    )
    t_run_start = time.perf_counter()
    t_interval = t_run_start
    steps_since_log = 0
    accum_loss = torch.zeros((), device=device)
    window_loss = torch.zeros((), device=device)

    last_completed_step = start_step
    completed = False
    try:
        for step in range(start_step + 1, total_steps + 1):
            step_lr_scale = cosine_lr(step - 1, total_steps, 1.0, min_lr_ratio, warmup_steps)
            for opt, peak_lr in opt_specs:
                for group in opt.param_groups:
                    group["lr"] = peak_lr * step_lr_scale

            train_model.train()
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            accum_loss.zero_()

            for micro_step in range(grad_accum_steps):
                sync_ctx = (
                    ddp_model.no_sync()
                    if (ddp_model is not None and micro_step < grad_accum_steps - 1)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    inputs, targets = prefetcher.next()
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        loss = train_model(inputs, targets) / grad_accum_steps
                    loss.backward()
                    # Keep loss on GPU to avoid CUDA-CPU sync on every micro-batch
                    accum_loss.add_(loss.detach())

            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            for opt in optimizers:
                opt.step()

            window_loss.add_(accum_loss)
            tokens_seen += tokens_per_step
            steps_since_log += 1
            last_completed_step = step

            is_last = step == total_steps
            do_eval = (eval_every > 0 and step % eval_every == 0) or is_last
            do_log = do_eval or (log_every > 0 and step % log_every == 0)
            do_save = (save_every > 0 and step % save_every == 0) or is_last

            if do_log:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if is_distributed:
                    dist.all_reduce(window_loss, op=dist.ReduceOp.AVG)
                now = time.perf_counter()
                wall_time_s = prior_wall_time_s + (now - t_run_start)
                last_train_loss = (window_loss / steps_since_log).item()
                window_loss.zero_()
                elapsed = max(now - t_interval, 1e-6)
                tok_per_sec = (steps_since_log * tokens_per_step) / elapsed
                current_lr = lr * step_lr_scale

                if is_main:
                    record: dict[str, Any] = {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "wall_time_s": round(wall_time_s, 3),
                        "train_loss": round(last_train_loss, 6),
                        "lr": current_lr,
                        "tok_per_sec": round(tok_per_sec, 1),
                    }

                    if do_eval:
                        last_val_loss = evaluate_dataset(
                            run_model, val_dataset, batch_size, seq_len, max_batches=eval_batches, use_amp=use_amp
                        )
                        record["val_loss"] = round(last_val_loss, 6)
                        record["val_ppl"] = round(math.exp(min(last_val_loss, 20.0)), 4)

                        msg = (
                            f"step {step:6d}/{total_steps} | train loss {last_train_loss:.4f} | "
                            f"val loss {last_val_loss:.4f} | lr {current_lr:.2e} | {tok_per_sec:,.0f} tok/s"
                        )
                        gate_mean, _ = measure_dataset_gates(
                            model,
                            val_dataset,
                            batch_size,
                            seq_len,
                            max_batches=min(eval_batches, 10),
                            use_amp=use_amp,
                        )
                        if gate_mean.numel() > 0:
                            overall_gates = [round(v, 5) for v in gate_mean.mean(dim=0).tolist()]
                            record["stream_gates_mean"] = overall_gates
                            record["stream_gates_per_layer"] = [
                                [round(v, 5) for v in row] for row in gate_mean.tolist()
                            ]
                            gates_str = ", ".join(f"{v:.3f}" for v in overall_gates)
                            msg += f" | stream gates [{gates_str}]"
                        print(msg, flush=True)

                        if last_val_loss < best_val_loss:
                            best_val_loss = last_val_loss
                            best_updated_since_push = True
                            save_checkpoint(
                                checkpoint_dir / "best.pt",
                                model,
                                optimizers,
                                step=step,
                                tokens_seen=tokens_seen,
                                wall_time_s=wall_time_s,
                                val_loss=last_val_loss,
                                best_val_loss=best_val_loss,
                                train_config=train_config,
                            )
                    else:
                        print(
                            f"step {step:6d}/{total_steps} | train loss {last_train_loss:.4f} | "
                            f"lr {current_lr:.2e} | {tok_per_sec:,.0f} tok/s",
                            flush=True,
                        )

                    _append_metrics(metrics_path, record)

                steps_since_log = 0

            if do_save and is_main:
                wall_time_s = prior_wall_time_s + (time.perf_counter() - t_run_start)
                save_checkpoint(
                    checkpoint_dir / "latest.pt",
                    model,
                    optimizers,
                    step=step,
                    tokens_seen=tokens_seen,
                    wall_time_s=wall_time_s,
                    val_loss=last_val_loss,
                    best_val_loss=best_val_loss,
                    train_config=train_config,
                )
                pushed_files = ["latest.pt", "metrics.jsonl"]
                if best_updated_since_push:
                    pushed_files.append("best.pt")
                    best_updated_since_push = False
                if keep_step_checkpoints:
                    step_file = f"step_{step:07d}.pt"
                    save_checkpoint(
                        checkpoint_dir / step_file,
                        model,
                        optimizers,
                        step=step,
                        tokens_seen=tokens_seen,
                        wall_time_s=wall_time_s,
                        val_loss=last_val_loss,
                        best_val_loss=best_val_loss,
                        train_config=train_config,
                    )
                    pushed_files.append(step_file)
                print(f"saved checkpoint -> {checkpoint_dir / 'latest.pt'} (step {step})", flush=True)
                if hub_pusher is not None:
                    hub_pusher.submit(pushed_files, step=step)

            if do_log or do_save:
                if is_distributed and (do_eval or do_save):
                    dist.barrier()
                t_interval = time.perf_counter()
        completed = True
    except KeyboardInterrupt:
        if is_main and last_completed_step > start_step:
            wall_time_s = prior_wall_time_s + (time.perf_counter() - t_run_start)
            save_checkpoint(
                checkpoint_dir / "latest.pt",
                model,
                optimizers,
                step=last_completed_step,
                tokens_seen=tokens_seen,
                wall_time_s=wall_time_s,
                val_loss=last_val_loss,
                best_val_loss=best_val_loss,
                train_config=train_config,
            )
            print(
                f"interrupted; saved emergency checkpoint -> {checkpoint_dir / 'latest.pt'} (step {last_completed_step})",
                flush=True,
            )
        raise
    finally:
        if hub_pusher is not None:
            hub_pusher.close(wait=completed)

    return {"train_loss": last_train_loss, "val_loss": last_val_loss, "best_val_loss": best_val_loss}


@torch.inference_mode()
def evaluate_dataset(
    model: nn.Module,
    dataset: TokenDataset,
    batch_size: int,
    seq_len: int,
    *,
    max_batches: int | None = None,
    use_amp: bool = True,
) -> float:
    """Evaluate average cross-entropy loss over deterministic batches from a TokenDataset."""
    model.eval()
    device = next(model.parameters()).device
    amp_enabled = use_amp and device.type == "cuda"

    total_loss = torch.zeros((), device=device)
    n_batches = 0
    for inputs, targets in dataset.iter_batches(batch_size, seq_len, device, max_batches=max_batches):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            loss = model(inputs, targets)
        total_loss.add_(loss)
        n_batches += 1

    return (total_loss / max(n_batches, 1)).item()


@torch.inference_mode()
def measure_dataset_gates(
    model: MultiStreamTransformer,
    dataset: TokenDataset,
    batch_size: int,
    seq_len: int,
    *,
    max_batches: int | None = None,
    use_amp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mean, std) of update gates with shape (n_recurrent_layers, n_streams)."""
    model.eval()
    device = next(model.parameters()).device
    amp_enabled = use_amp and device.type == "cuda"

    sum_g: torch.Tensor | None = None
    sum_sq: torch.Tensor | None = None
    total_tokens = 0

    for inputs, _ in dataset.iter_batches(batch_size, seq_len, device, max_batches=max_batches):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            _, gates = model(inputs, return_gates=True)
        if gates.size(0) == 0:
            empty = torch.empty((0, model.n_streams), device=device)
            return empty, empty

        active = gates[:, :, 1:, :].float() if gates.size(2) > 1 else gates.float()
        batch_sum = active.sum(dim=(1, 2))
        batch_sq = active.pow(2).sum(dim=(1, 2))
        sum_g = batch_sum if sum_g is None else sum_g + batch_sum
        sum_sq = batch_sq if sum_sq is None else sum_sq + batch_sq
        total_tokens += active.size(1) * active.size(2)

    assert sum_g is not None and sum_sq is not None and total_tokens > 0
    mean = sum_g / total_tokens
    var = (sum_sq / total_tokens - mean.pow(2)).clamp(min=0.0)
    return mean, var.sqrt()


@torch.inference_mode()
def generate(
    model: MultiStreamTransformer,
    tokens: torch.Tensor,
    max_new_tokens: int,
    *,
    temperature: float = 0.8,
    top_k: int | None = 50,
    valid_vocab_size: int | None = None,
    use_amp: bool = True,
) -> torch.Tensor:
    """Autoregressive sampling from (batch_size, prompt_len) token ids."""
    model.eval()
    device = next(model.parameters()).device
    amp_enabled = use_amp and device.type == "cuda"
    out = tokens.to(device)

    for _ in range(max_new_tokens):
        ctx = out[:, -model.max_seq_len :]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(ctx)[:, -1, :].float()

        if valid_vocab_size is not None and valid_vocab_size < logits.size(-1):
            logits[:, valid_vocab_size:] = float("-inf")

        if temperature <= 0.0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits = logits.masked_fill(logits < v[:, -1:], float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        out = torch.cat((out, next_token), dim=1)
    return out


# --- Simple in-memory tensor training helpers (matching vanilla transformer API) ---


def train(
    model: MultiStreamTransformer,
    train_data: torch.Tensor,
    test_data: torch.Tensor,
    batch_size: int,
    lr: float,
    epochs: int,
    save_path: Path,
    *,
    optimizer: OptimizerName = "muon",
    weight_decay: float = 0.0,
    grad_clip: float = 1.0,
    use_amp: bool = True,
    compile: bool = True,
    save_every: int = 0,
    resume_from: Path | None = None,
) -> None:
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_enabled = use_amp and device.type == "cuda"
    optimizers = [opt for opt, _ in build_optimizers(model, optimizer=optimizer, lr=lr, weight_decay=weight_decay)]

    start_epoch = 0
    best_val_loss = float("inf")
    if resume_from is not None:
        ckpt: dict[str, Any] = torch.load(resume_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        saved_opts = ckpt.get("optimizers")
        if saved_opts is not None and len(saved_opts) == len(optimizers):
            for opt, state in zip(optimizers, saved_opts, strict=True):
                opt.load_state_dict(state)
        start_epoch = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    run_model: nn.Module = compile_model(model) if compile else model
    n = train_data.size(0)
    test_loss: float | None = None
    train_config = {
        "batch_size": batch_size,
        "optimizer": optimizer,
        "lr": lr,
        "epochs": epochs,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
    }

    for epoch in range(start_epoch, epochs):
        run_model.train()
        perm = torch.randperm(n, device=train_data.device)
        total = torch.zeros((), device=device)
        for i in range(0, n, batch_size):
            batch = train_data[perm[i : i + batch_size]]
            inputs, targets = batch[:, :-1], batch[:, 1:]
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                logits = run_model(inputs)
                loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            for opt in optimizers:
                opt.step()
            total.add_(loss.detach() * len(batch))

        test_loss = evaluate(run_model, test_data, batch_size, use_amp=use_amp)
        best_val_loss = min(best_val_loss, test_loss)
        msg = f"epoch {epoch} | train loss {(total / n).item():.4f} | test loss {test_loss:.4f}"

        stream_gates = measure_stream_gates(model, test_data, batch_size, use_amp=use_amp)
        if stream_gates.numel() > 0:
            gates_str = ", ".join(f"{v:.3f}" for v in stream_gates.tolist())
            msg += f" | stream gates [{gates_str}]"
        print(msg, flush=True)

        if save_every > 0 and (epoch + 1) % save_every == 0:
            save_checkpoint(
                save_path,
                model,
                optimizers,
                step=epoch + 1,
                val_loss=test_loss,
                best_val_loss=best_val_loss,
                train_config=train_config,
            )

    save_checkpoint(
        save_path,
        model,
        optimizers,
        step=epochs,
        val_loss=test_loss,
        best_val_loss=best_val_loss,
        train_config=train_config,
    )
    print(f"saved to {save_path}")


@torch.inference_mode()
def evaluate(model: nn.Module, test: torch.Tensor, batch_size: int, *, use_amp: bool = True) -> float:
    model.eval()
    device = next(model.parameters()).device
    amp_enabled = use_amp and device.type == "cuda"
    n = test.size(0)

    total = torch.zeros((), device=device)
    for i in range(0, n, batch_size):
        batch = test[i : i + batch_size]
        inputs, targets = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(inputs)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        total.add_(loss * len(batch))

    return (total / n).item()


@torch.inference_mode()
def measure_stream_gates(
    model: MultiStreamTransformer,
    data: torch.Tensor,
    batch_size: int,
    *,
    use_amp: bool = True,
) -> torch.Tensor:
    """Return mean update gate per stream of shape (n_streams,) across all recurrent layers and tokens."""
    model.eval()
    device = next(model.parameters()).device
    amp_enabled = use_amp and device.type == "cuda"
    n = data.size(0)

    gate_sum: torch.Tensor | None = None
    count = 0
    for i in range(0, n, batch_size):
        batch = data[i : i + batch_size]
        inputs = batch[:, :-1]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            _, gates = model(inputs, return_gates=True)
        if gates.size(0) == 0:
            return torch.empty(0, device=device)
        active_gates = gates[:, :, 1:, :] if gates.size(2) > 1 else gates
        batch_mean = active_gates.float().mean(dim=(0, 1, 2))
        gate_sum = batch_mean * len(batch) if gate_sum is None else gate_sum + batch_mean * len(batch)
        count += len(batch)

    assert gate_sum is not None
    return gate_sum / count
