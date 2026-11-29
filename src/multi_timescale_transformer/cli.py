import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from multi_timescale_transformer.data import PRESETS, TokenDataset, get_tokenizer, pad_vocab_size, prepare_data
from multi_timescale_transformer.hub import pull_data_dir, pull_run_checkpoint, push_data_dir
from multi_timescale_transformer.train import (
    evaluate_dataset,
    generate,
    load_checkpoint,
    measure_dataset_gates,
    pretrain,
)
from multi_timescale_transformer.transformer import MultiStreamTransformer


def parse_recurrent_layers(spec: str, n_layers: int) -> tuple[int, ...]:
    """Parse 'all', 'mid', 'none', or comma-separated layer indices (e.g. '4,5,6,7')."""
    s = spec.strip().lower()
    if s == "all":
        return tuple(range(n_layers))
    if s == "none":
        return ()
    if s == "mid":
        start = n_layers // 4
        end = max(start + 1, (3 * n_layers + 1) // 4)
        return tuple(range(start, end))
    return tuple(int(part.strip()) for part in s.split(",") if part.strip())


def _checkpoint_step(path: Path) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return int(ckpt.get("step", -1))


def _resolve_resume_hf(hf_repo: str, run_name: str, checkpoint_dir: Path) -> Path | None:
    """Resolve the newest latest.pt across local checkpoint_dir (e.g. Modal Volume) and HF Hub."""
    local_latest = checkpoint_dir / "latest.pt"
    if not local_latest.exists():
        return pull_run_checkpoint(hf_repo, run_name, checkpoint_dir, filename="latest.pt")

    local_step = _checkpoint_step(local_latest)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        hf_latest = pull_run_checkpoint(hf_repo, run_name, tmp_dir, filename="latest.pt")
        if hf_latest is None:
            print(f"Resuming from local checkpoint {local_latest} (step {local_step}; none on HF Hub)", flush=True)
            return local_latest
        hf_step = _checkpoint_step(hf_latest)
        if local_step >= hf_step:
            print(
                f"Keeping newer local checkpoint {local_latest} (local step {local_step} >= HF step {hf_step})",
                flush=True,
            )
            return local_latest
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(hf_latest, local_latest)
        hf_metrics = tmp_dir / "metrics.jsonl"
        if hf_metrics.exists():
            shutil.copy2(hf_metrics, checkpoint_dir / "metrics.jsonl")
        print(
            f"Using newer HF checkpoint (HF step {hf_step} > local step {local_step}) -> {local_latest}",
            flush=True,
        )
        return local_latest


def _init_distributed(device_arg: str) -> tuple[torch.device, int, int, int, bool]:
    """Initialize torch.distributed when launched under torchrun (WORLD_SIZE > 1), else single-device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return _resolve_device(device_arg), 0, 0, 1, False

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = (device_arg == "auto" and torch.cuda.is_available()) or device_arg.startswith("cuda")
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(backend=backend)
    return device, rank, local_rank, world_size, True


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def prepare_data_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stream & tokenize pretraining data into uint16 .bin shards.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--preset", choices=sorted(PRESETS), default="mix")
    parser.add_argument("--train-tokens", type=int, default=3_000_000_000)
    parser.add_argument("--val-tokens", type=int, default=10_000_000)
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-repo", default=None, help="Optional HF dataset repo (e.g. user/mst-data) to push shard.")
    parser.add_argument("--hf-subdir", default="", help="Optional subdirectory inside the HF dataset repo.")
    parser.add_argument("--public", action="store_true", help="Create HF repo as public (private by default).")
    args = parser.parse_args(argv)

    prepare_data(
        args.out_dir,
        preset=args.preset,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
        tokenizer_name=args.tokenizer,
        seed=args.seed,
    )
    if args.hf_repo is not None:
        push_data_dir(args.out_dir, args.hf_repo, subdir=args.hf_subdir, private=not args.public)
    # HF streaming datasets can leave background httpx/fsspec threads open at interpreter teardown
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def train_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pretrain a MultiStreamTransformer with periodic checkpointing.")
    # Data & checkpointing
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--hf-data-repo", default=None, help="Pull train.bin/val.bin from HF dataset repo if missing.")
    parser.add_argument("--hf-data-subdir", default="", help="Subdirectory inside --hf-data-repo.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/run"))
    parser.add_argument(
        "--hf-repo", default=None, help="HF model repo (e.g. user/mst-runs) to sync checkpoints & logs."
    )
    parser.add_argument(
        "--run-name", default=None, help="Subfolder inside --hf-repo (defaults to checkpoint-dir name)."
    )
    parser.add_argument("--public", action="store_true", help="Create --hf-repo as public (private by default).")
    parser.add_argument("--resume", type=Path, default=None, help="Local checkpoint path to resume training from.")
    parser.add_argument(
        "--resume-hf", action="store_true", help="Pull latest.pt & metrics.jsonl from --hf-repo if present."
    )
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-step-checkpoints", action="store_true")
    parser.add_argument(
        "--log-every", type=int, default=25, help="Print train metrics and append to metrics.jsonl every N steps."
    )
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=50)

    # Model architecture (~125M params default with tied gpt2 embeddings: d_model=768, n_layers=12)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--n-streams", type=int, default=4)
    parser.add_argument(
        "--recurrent-layers",
        default="mid",
        help="Which layers have temporal gating: 'mid' (middle half, default), 'all', 'none', or comma-separated indices.",
    )
    parser.add_argument("--sinkhorn-iters", type=int, default=15)
    parser.add_argument("--rope-base", type=float, default=10000.0)
    parser.add_argument(
        "--gate-mode",
        choices=("scalar", "channel"),
        default="scalar",
        help="Temporal gate granularity: 'scalar' (1 gate/stream, v1) or 'channel' (per-channel low-rank, v2).",
    )
    parser.add_argument("--gate-rank", type=int, default=64, help="Bottleneck rank for --gate-mode channel.")
    parser.add_argument(
        "--learned-init-state",
        action="store_true",
        help="Use learned per-stream initial state s_init at sequence starts and EOT resets.",
    )
    parser.add_argument(
        "--reset-on-eot",
        action="store_true",
        help="Reset temporal recurrent state after every <|endoftext|> document boundary token.",
    )
    parser.add_argument(
        "--readout-mode",
        choices=("softmax", "linear"),
        default="softmax",
        help="Stream readout collapse: 'softmax' (v1) or 'linear' (unconstrained sigmoid weights, v2).",
    )
    parser.add_argument(
        "--swa-window",
        type=int,
        default=None,
        help="Optional causal sliding-window attention size (e.g. 512). None uses full causal attention.",
    )
    parser.add_argument(
        "--swa-full-every",
        type=int,
        default=0,
        help="When --swa-window is set, use full causal attention every K-th layer (e.g. 4 for 3:1 SWA:Full).",
    )
    parser.add_argument("--no-tie-embeddings", action="store_true")
    parser.add_argument("--grad-checkpointing", action="store_true")

    # Optimization (131,072 tok/step x 23,000 steps = ~3.01B tokens)
    parser.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    parser.add_argument("--steps", type=int, default=23_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument(
        "--muon-lr", type=float, default=None, help="Override Muon LR (defaults to --lr via match_rms_adamw)."
    )
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device, rank, local_rank, world_size, is_distributed = _init_distributed(args.device)
    is_main = rank == 0

    failed = False
    try:
        data_dir = args.data_dir
        if args.hf_data_repo is not None:
            clean_sub = args.hf_data_subdir.strip("/")
            cached_subdir = data_dir / clean_sub if clean_sub else data_dir
            if (data_dir / "train.bin").exists():
                pass
            elif (cached_subdir / "train.bin").exists():
                data_dir = cached_subdir
            else:
                if is_main:
                    data_dir = pull_data_dir(args.hf_data_repo, data_dir, subdir=args.hf_data_subdir)
                if is_distributed:
                    dist.barrier()
                if not is_main:
                    data_dir = cached_subdir if (cached_subdir / "train.bin").exists() else data_dir

        resume_path = args.resume
        run_name = args.run_name or args.checkpoint_dir.name
        if resume_path is None and args.resume_hf and args.hf_repo is not None:
            if is_main:
                resume_path = _resolve_resume_hf(args.hf_repo, run_name, args.checkpoint_dir)
            if is_distributed:
                dist.barrier()
            if not is_main:
                local_latest = args.checkpoint_dir / "latest.pt"
                resume_path = local_latest if local_latest.exists() else None

        meta_path = data_dir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        tok_name = str(meta.get("tokenizer", "gpt2"))
        tok = get_tokenizer(tok_name)
        raw_vocab_size = int(meta.get("vocab_size", tok.n_vocab))
        # Pad vocab to a multiple of 64 (e.g. 50257 -> 50304) for Tensor Core-aligned output GEMMs
        vocab_size = pad_vocab_size(raw_vocab_size)
        eot_token_id = tok.eot_token if args.reset_on_eot else None

        with (
            TokenDataset(data_dir / "train.bin") as train_dataset,
            TokenDataset(data_dir / "val.bin") as val_dataset,
        ):
            if resume_path is not None:
                model, _ = load_checkpoint(resume_path, device, gradient_checkpointing=args.grad_checkpointing)
            else:
                recurrent_layers = parse_recurrent_layers(args.recurrent_layers, args.n_layers)
                model = MultiStreamTransformer(
                    d_model=args.d_model,
                    n_heads=args.n_heads,
                    d_ff=args.d_ff,
                    n_layers=args.n_layers,
                    vocab_size=vocab_size,
                    max_seq_len=args.seq_len,
                    n_streams=args.n_streams,
                    recurrent_layers=recurrent_layers,
                    sinkhorn_iters=args.sinkhorn_iters,
                    rope_base=args.rope_base,
                    tie_embeddings=not args.no_tie_embeddings,
                    gradient_checkpointing=args.grad_checkpointing,
                    gate_mode=args.gate_mode,
                    gate_rank=args.gate_rank,
                    learned_init_state=args.learned_init_state,
                    eot_token_id=eot_token_id,
                    readout_mode=args.readout_mode,
                    swa_window=args.swa_window,
                    swa_full_every=args.swa_full_every,
                ).to(device)

            pretrain(
                model,
                train_dataset,
                val_dataset,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                total_steps=args.steps,
                optimizer=args.optimizer,
                lr=args.lr,
                muon_lr=args.muon_lr,
                min_lr_ratio=args.min_lr_ratio,
                warmup_steps=args.warmup_steps,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                log_every=args.log_every,
                eval_every=args.eval_every,
                eval_batches=args.eval_batches,
                save_every=args.save_every,
                keep_step_checkpoints=args.keep_step_checkpoints,
                checkpoint_dir=args.checkpoint_dir,
                resume_from=resume_path,
                hf_repo=args.hf_repo,
                run_name=run_name,
                hf_private=not args.public,
                use_amp=not args.no_amp,
                compile=not args.no_compile,
                seed=args.seed,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
            )
    except BaseException:
        failed = True
        raise
    finally:
        # Skip collective teardown on unhandled errors so torchrun terminates peer ranks immediately
        # instead of hanging for the 600s NCCL watchdog timeout.
        if is_distributed and dist.is_initialized() and not failed:
            dist.destroy_process_group()


def test_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint on validation data, inspect stream gate dynamics, and sample text."
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--hf-repo", default=None, help="Pull checkpoint from HF model repo instead of local file.")
    parser.add_argument("--run-name", default=None, help="Subfolder inside --hf-repo.")
    parser.add_argument("--hf-file", default="best.pt", help="Checkpoint filename inside --hf-repo/<run-name>/.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=None, help="Defaults to model's max_seq_len.")
    parser.add_argument("--max-batches", type=int, default=100)
    parser.add_argument("--prompt", type=str, default=None, help="Optional prompt to sample completion from.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    device = _resolve_device(args.device)
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        assert args.hf_repo is not None and args.run_name is not None, (
            "Provide either --checkpoint <path> or both --hf-repo and --run-name."
        )
        pulled = pull_run_checkpoint(
            args.hf_repo,
            args.run_name,
            Path("checkpoints") / args.run_name,
            filename=args.hf_file,
            include_metrics=False,
        )
        assert pulled is not None, f"Checkpoint {args.run_name}/{args.hf_file} not found in {args.hf_repo}"
        ckpt_path = pulled

    model, ckpt = load_checkpoint(ckpt_path, device)
    seq_len = args.seq_len or model.max_seq_len
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"Loaded {ckpt_path} (step {ckpt.get('step', '?')}, {n_params / 1e6:.2f}M params, "
        f"streams={model.n_streams}, recurrent_layers={model.config['recurrent_layers']})",
        flush=True,
    )

    val_path = args.data_dir / "val.bin"
    if val_path.exists():
        with TokenDataset(val_path) as val_dataset:
            val_loss = evaluate_dataset(
                model,
                val_dataset,
                args.batch_size,
                seq_len,
                max_batches=args.max_batches,
                use_amp=not args.no_amp,
            )
            ppl = math.exp(min(val_loss, 20.0))
            print(f"val loss: {val_loss:.4f} | perplexity: {ppl:.2f}", flush=True)

            gate_mean, gate_std = measure_dataset_gates(
                model,
                val_dataset,
                args.batch_size,
                seq_len,
                max_batches=min(args.max_batches, 20),
                use_amp=not args.no_amp,
            )
            if gate_mean.numel() > 0:
                print("Per-layer update gates (mean +/- std per stream):", flush=True)
                for layer_idx, (m_row, s_row) in zip(
                    model.config["recurrent_layers"],
                    zip(gate_mean, gate_std, strict=True),
                    strict=True,
                ):
                    entries = ", ".join(
                        f"{m:.3f}+/-{s:.3f}" for m, s in zip(m_row.tolist(), s_row.tolist(), strict=True)
                    )
                    print(f"  layer {layer_idx:2d}: [{entries}]", flush=True)
                overall = ", ".join(f"{v:.3f}" for v in gate_mean.mean(dim=0).tolist())
                print(f"  overall : [{overall}]", flush=True)
    elif args.prompt is None:
        raise FileNotFoundError(f"Validation shard not found at {val_path} (pass --data-dir or --prompt)")

    if args.prompt is not None:
        enc = get_tokenizer(args.tokenizer)
        prompt_ids = enc.encode_ordinary(args.prompt)
        tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = generate(
            model,
            tokens,
            args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            valid_vocab_size=enc.n_vocab,
            use_amp=not args.no_amp,
        )
        print("\n--- Sample ---")
        print(enc.decode(out[0].tolist()), flush=True)


def compare_runs_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize and compare one or more metrics.jsonl training logs.")
    parser.add_argument("files", nargs="+", type=Path, help="Paths to metrics.jsonl files.")
    args = parser.parse_args(argv)

    print(
        f"{'run':22s} | {'steps':>6s} | {'tokens':>8s} | {'wall':>7s} | {'tok/s':>9s} | {'best val':>8s} | {'final val':>9s} | gates"
    )
    print("-" * 104)
    for path in args.files:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not records:
            continue
        last = records[-1]
        evals = [r for r in records if "val_loss" in r]
        best_val = min(r["val_loss"] for r in evals) if evals else float("nan")
        final_val = evals[-1]["val_loss"] if evals else float("nan")
        # Skip first log interval (includes torch.compile warmup) when computing steady tok/s
        steady = [r["tok_per_sec"] for r in records[1:]] if len(records) > 1 else [last["tok_per_sec"]]
        avg_tps = sum(steady) / len(steady)
        gates = evals[-1].get("stream_gates_mean") if evals else None
        gates_str = "[" + ", ".join(f"{g:.2f}" for g in gates) + "]" if gates else "-"
        label = path.stem if path.stem != "metrics" else path.parent.name
        print(
            f"{label:22s} | {last['step']:6d} | {last['tokens_seen'] / 1e6:7.2f}M | "
            f"{last['wall_time_s']:6.1f}s | {avg_tps:9,.0f} | {best_val:8.4f} | {final_val:9.4f} | {gates_str}"
        )


if __name__ == "__main__":
    train_main()
