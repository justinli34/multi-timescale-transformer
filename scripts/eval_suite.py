"""Comprehensive evaluation suite for Multi-Stream Transformer checkpoints.

Evaluates one or more checkpoints on:
  - Full validation set cross-entropy & perplexity, plus the 819k training-eval slice
  - Heuristic domain breakdown (prose / code / math)
  - Per-sequence-position and per-document-position (distance since EOT) loss buckets
  - Paired sequence-level t-tests and win rates against the first checkpoint (baseline)
  - Optional zero-shot length extrapolation (e.g. 8192 and 16384 tokens on long validation docs)
  - Optional in-context repeat-copy (2 x seg_len) probe
  - StreamReadout weights, per-layer/per-stream gate spectrum (half-lives), and gate ablations
    (no EOT reset, static per-channel/per-stream mean gate, and g=1 bypass).

Example:
    uv run python scripts/eval_suite.py \
        --val-path data/mix-5b/val.bin \
        --checkpoints checkpoints/mhc_swa3to1_4k_2b/best.pt checkpoints/mst_v2_swa3to1_4k_2b/best.pt \
        --seq-len 4096 --extrap-lengths 8192 16384 --icl-copy --gate-ablations \
        --out eval_swa_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from multi_timescale_transformer import TokenDataset, get_tokenizer, load_checkpoint
from multi_timescale_transformer.kernels import mhc_mix_add_fused
from multi_timescale_transformer.transformer import MultiStreamLayer, MultiStreamTransformer, precompute_rope

DOC_BUCKET_EDGES: tuple[tuple[int, int], ...] = (
    (0, 32),
    (32, 128),
    (128, 512),
    (512, 1024),
    (1024, 2048),
    (2048, 3072),
    (3072, 4096),
)


def classify_seq(token_ids: np.ndarray, enc: Any) -> str:
    """Heuristic prose/code/math classifier matching the mix-5b validation mixture."""
    text = enc.decode(token_ids.tolist())
    code_hits = sum(
        text.count(k)
        for k in (
            "def ",
            "import ",
            "self.",
            "return ",
            "class ",
            "elif ",
            " == ",
            " = ",
            ":\n    ",
            "__init__",
            "    # ",
        )
    )
    math_hits = sum(
        text.count(k)
        for k in (
            "\\frac",
            "\\begin",
            "\\end",
            "\\sum",
            "\\int",
            "\\sqrt",
            "\\left",
            "\\right",
            "$$",
            "Theorem",
            "Proof",
            "Lemma",
            "equation",
        )
    )
    if code_hits >= 16:
        return "code"
    if math_hits >= 6:
        return "math"
    return "prose"


def forward_hidden(model: MultiStreamTransformer, inputs: torch.Tensor) -> torch.Tensor:
    """Run the transformer stack and return final_norm(readout(X)) of shape (B, T, D)."""
    seq_len = inputs.size(1)
    reset_mask = None
    if model.eot_token_id is not None and model.config["recurrent_layers"]:
        first = torch.ones((inputs.size(0), 1), dtype=torch.bool, device=inputs.device)
        reset_mask = torch.cat((first, inputs[:, :-1] == model.eot_token_id), dim=1) if seq_len > 1 else first
    swa_block_mask = model._get_swa_block_mask(seq_len, inputs.device)
    X = model.token_embeddings(inputs).unsqueeze(2).expand(-1, -1, model.n_streams, -1)
    cos = model.rope_cos[:, :, :seq_len, :].to(X.dtype)
    sin = model.rope_sin[:, :, :seq_len, :].to(X.dtype)
    for layer in model.layers:
        X, _ = layer(X, cos, sin, reset_mask=reset_mask, swa_block_mask=swa_block_mask)
    return model.final_norm(model.readout(X))


def eval_extrap(
    model: MultiStreamTransformer,
    val_ds: TokenDataset,
    docs: list[tuple[int, int]],
    ext_len: int,
    device: torch.device,
) -> np.ndarray:
    """Evaluate per-token cross-entropy on long single documents beyond training context length."""
    orig_max = model.max_seq_len
    orig_cos, orig_sin = model.rope_cos, model.rope_sin
    d_k = model.config["d_model"] // model.config["n_heads"]
    cos_e, sin_e = precompute_rope(ext_len, d_k, base=model.config["rope_base"])
    model.max_seq_len = ext_len
    model.rope_cos, model.rope_sin = cos_e.to(device), sin_e.to(device)
    per_doc = []
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for start, _ in docs:
            toks = torch.from_numpy(val_ds.tokens[start : start + ext_len + 1].astype(np.int64)).to(device)
            inp, tgt = toks[:-1].unsqueeze(0), toks[1:].unsqueeze(0)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                h = forward_hidden(model, inp)[0]
                weight = model.token_embeddings.weight if model.W_unembed is None else model.W_unembed.T
                losses = np.empty(ext_len, dtype=np.float64)
                for c0 in range(0, ext_len, 2048):
                    c1 = min(c0 + 2048, ext_len)
                    logits = F.linear(h[c0:c1], weight.to(h.dtype)).float()
                    losses[c0:c1] = F.cross_entropy(logits, tgt[0, c0:c1], reduction="none").cpu().numpy()
            per_doc.append(losses)
    model.max_seq_len = orig_max
    model.rope_cos, model.rope_sin = orig_cos, orig_sin
    return np.stack(per_doc)


def eval_icl_copy(
    model: MultiStreamTransformer,
    val_ds: TokenDataset,
    device: torch.device,
    seg_len: int = 1536,
    n_seqs: int = 60,
    stride: int = 4096,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate exact in-context repeat-copy loss on concatenated [A, A] token blocks."""
    icl1, icl2 = [], []
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for idx in range(n_seqs):
            off = idx * stride
            if off + seg_len > len(val_ds.tokens):
                break
            a_toks = val_ds.tokens[off : off + seg_len].astype(np.int64)
            rep = np.concatenate([a_toks, a_toks])
            inp = torch.from_numpy(rep[:-1]).unsqueeze(0).to(device)
            tgt = torch.from_numpy(rep[1:]).unsqueeze(0).to(device)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                h = forward_hidden(model, inp)[0]
                weight = model.token_embeddings.weight if model.W_unembed is None else model.W_unembed.T
                losses = F.cross_entropy(F.linear(h, weight.to(h.dtype)).float(), tgt[0], reduction="none").cpu().numpy()
            icl1.append(float(losses[: seg_len - 1].mean()))
            icl2.append(float(losses[seg_len:].mean()))
    arr2 = np.array(icl2, dtype=np.float64)
    stats = {
        "first_copy_loss": round(float(np.mean(icl1)), 5),
        "second_copy_loss": round(float(arr2.mean()), 5),
        "copy_gain": round(float(np.mean(icl1) - arr2.mean()), 5),
    }
    return stats, arr2


def measure_readout_weights(
    model: MultiStreamTransformer,
    val_ds: TokenDataset,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    max_batches: int = 10,
) -> list[float]:
    """Compute average per-stream readout weights over validation batches."""
    if model.n_streams == 1:
        return [1.0]
    rw_list = []
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for inputs, _ in val_ds.iter_batches(batch_size, seq_len, device, max_batches=max_batches):
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                swa_bm = model._get_swa_block_mask(seq_len, device)
                rm = (
                    torch.cat(
                        (
                            torch.ones((inputs.size(0), 1), dtype=torch.bool, device=device),
                            inputs[:, :-1] == model.eot_token_id,
                        ),
                        dim=1,
                    )
                    if (model.eot_token_id is not None and model.config["recurrent_layers"])
                    else None
                )
                X = model.token_embeddings(inputs).unsqueeze(2).expand(-1, -1, model.n_streams, -1)
                cos = model.rope_cos[:, :, :seq_len, :].to(X.dtype)
                sin = model.rope_sin[:, :, :seq_len, :].to(X.dtype)
                for layer in model.layers:
                    X, _ = layer(X, cos, sin, reset_mask=rm, swa_block_mask=swa_bm)
                b_sz, t_sz, n_st, d_mod = X.shape
                x_flat = F.rms_norm(X, (d_mod,)).reshape(b_sz, t_sz, n_st * d_mod)
                if model.readout.readout_mode == "linear":
                    rw = torch.sigmoid(model.readout.alpha_read * (x_flat @ model.readout.W_read) + model.readout.b_read)
                else:
                    rw = torch.softmax(x_flat @ model.readout.W_read + model.readout.b_read, dim=-1)
                rw_list.append(rw.float().mean(dim=(0, 1)).cpu().numpy())
    return np.mean(rw_list, axis=0).round(4).tolist()


def measure_gates_and_ablations(
    model: MultiStreamTransformer,
    val_ds: TokenDataset,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    run_ablations: bool = True,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Collect per-layer gate spectra (mean, token std, half-life counts) and optional 819k ablations."""
    rec_layers = model.config["recurrent_layers"]
    if not rec_layers:
        return {}, {}

    gate_mode = model.config.get("gate_mode", "scalar")
    gate_dim = model.config["d_model"] if gate_mode == "channel" else 1
    ch_sum = {li: torch.zeros(model.n_streams, gate_dim, device=device) for li in rec_layers}
    ch_sq = {li: torch.zeros(model.n_streams, gate_dim, device=device) for li in rec_layers}
    n_tok = 0
    use_amp = device.type == "cuda"

    with torch.inference_mode():
        swa_bm = model._get_swa_block_mask(seq_len, device)
        for inputs, _ in val_ds.iter_batches(batch_size, seq_len, device, max_batches=10):
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                rm = (
                    torch.cat(
                        (
                            torch.ones((inputs.size(0), 1), dtype=torch.bool, device=device),
                            inputs[:, :-1] == model.eot_token_id,
                        ),
                        dim=1,
                    )
                    if model.eot_token_id is not None
                    else None
                )
                X = model.token_embeddings(inputs).unsqueeze(2).expand(-1, -1, model.n_streams, -1)
                cos = model.rope_cos[:, :, :seq_len, :].to(X.dtype)
                sin = model.rope_sin[:, :, :seq_len, :].to(X.dtype)
                for li, raw_layer in enumerate(model.layers):
                    layer = cast(MultiStreamLayer, raw_layer)
                    if layer.temporal_gate is not None:
                        wr, bt, M = layer.attn_hc.route(X)
                        u = (X * wr.unsqueeze(-1)).sum(dim=-2)
                        y = layer.attention(layer.norm1(u), cos, sin, swa_block_mask=swa_bm)
                        X = mhc_mix_add_fused(X, M, bt, y)
                        wr, bt, M = layer.mlp_hc.route(X)
                        u = (X * wr.unsqueeze(-1)).sum(dim=-2)
                        y = layer.mlp(layer.norm2(u))
                        X = mhc_mix_add_fused(X, M, bt, y)
                        g_full = layer.temporal_gate._compute_gates(X).float()
                        ch_sum[li] += g_full[:, 1:].sum(dim=(0, 1))
                        ch_sq[li] += g_full[:, 1:].pow(2).sum(dim=(0, 1))
                        X, _ = layer.temporal_gate(X, reset_mask=rm)
                    else:
                        X, _ = layer(X, cos, sin, reset_mask=rm, swa_block_mask=swa_bm)
                n_tok += inputs.size(0) * (seq_len - 1)

    gate_info: dict[str, Any] = {}
    for li in rec_layers:
        cm = (ch_sum[li] / n_tok).cpu().numpy()
        cs = np.sqrt(np.maximum((ch_sq[li] / n_tok).cpu().numpy() - cm**2, 0.0))
        hl = -np.log(2.0) / np.log(np.maximum(1.0 - cm, 1e-6))
        gate_info[str(li)] = {
            "stream_mean": cm.mean(axis=1).round(4).tolist(),
            "stream_token_std": cs.mean(axis=1).round(4).tolist(),
            "ch_hl_gt10": (hl > 10.0).sum(axis=1).tolist(),
            "ch_hl_gt50": (hl > 50.0).sum(axis=1).tolist(),
            "ch_hl_gt100": (hl > 100.0).sum(axis=1).tolist(),
        }

    gate_ablations: dict[str, float] = {}
    if run_ablations:
        n_ablate_batches = max(1, (819_200 // (batch_size * seq_len)))

        def eval_slice() -> float:
            tot = 0.0
            count = 0
            for inputs, targets in val_ds.iter_batches(batch_size, seq_len, device, max_batches=n_ablate_batches):
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    tot += model(inputs, targets).item()
                count += 1
            return tot / max(count, 1)

        with torch.inference_mode():
            norm_l = eval_slice()
            orig_eot = model.eot_token_id
            model.eot_token_id = None
            no_eot_l = eval_slice()
            model.eot_token_id = orig_eot

            orig_cg: dict[int, Any] = {}
            for li in rec_layers:
                tg = cast(MultiStreamLayer, model.layers[li]).temporal_gate
                assert tg is not None
                orig_cg[li] = tg._compute_gates
                cm_t = (ch_sum[li] / n_tok).view(1, 1, model.n_streams, gate_dim)
                tg._compute_gates = cast(
                    Any, lambda X, cmt=cm_t: cmt.to(X.dtype).expand(X.size(0), X.size(1), -1, -1)
                )
            static_l = eval_slice()

            for li in rec_layers:
                tg = cast(MultiStreamLayer, model.layers[li]).temporal_gate
                assert tg is not None
                tg._compute_gates = cast(
                    Any,
                    lambda X, gd=gate_dim: torch.ones((X.size(0), X.size(1), X.size(2), gd), device=X.device, dtype=X.dtype),
                )
            bypass_l = eval_slice()

            for li, fn in orig_cg.items():
                tg = cast(MultiStreamLayer, model.layers[li]).temporal_gate
                assert tg is not None
                tg._compute_gates = fn

        gate_ablations = {
            "normal": round(norm_l, 6),
            "no_eot_reset": round(no_eot_l, 6),
            "delta_no_eot": round(no_eot_l - norm_l, 6),
            "static_ema": round(static_l, 6),
            "delta_static": round(static_l - norm_l, 6),
            "bypass_g1": round(bypass_l, 6),
            "delta_bypass": round(bypass_l - norm_l, 6),
        }

    return gate_info, gate_ablations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Multi-Stream Transformer checkpoints.")
    parser.add_argument("--val-path", type=Path, default=Path("data/mix-5b/val.bin"), help="Path to validation .bin.")
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="Checkpoint paths to evaluate (first checkpoint acts as paired-comparison baseline).",
    )
    parser.add_argument("--seq-len", type=int, default=4096, help="Evaluation sequence length.")
    parser.add_argument("--batch-size", type=int, default=4, help="Evaluation batch size.")
    parser.add_argument("--extrap-lengths", type=int, nargs="*", default=[], help="Zero-shot extrapolation lengths.")
    parser.add_argument("--extrap-docs", type=int, default=40, help="Max long docs per extrapolation length.")
    parser.add_argument("--icl-copy", action="store_true", help="Run 2x1536 in-context repeat-copy probe.")
    parser.add_argument("--gate-ablations", action="store_true", help="Run EOT/static/bypass gate ablations.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    enc = get_tokenizer("gpt2")
    eot = enc.eot_token

    val_ds = TokenDataset(args.val_path)
    seq_len: int = args.seq_len
    batch_size: int = args.batch_size
    total_seqs = (len(val_ds) - 1) // seq_len
    n_batches = total_seqs // batch_size
    used_seqs = n_batches * batch_size
    slice_seqs = min(used_seqs, max(1, 819_200 // seq_len))

    domains_list: list[str] = []
    doc_pos_all = np.zeros((used_seqs, seq_len), dtype=np.int32)
    for b in range(n_batches):
        offset = b * batch_size * seq_len
        chunk = val_ds.tokens[offset : offset + batch_size * seq_len].reshape(batch_size, seq_len)
        for i in range(batch_size):
            seq_idx = b * batch_size + i
            toks = chunk[i]
            domains_list.append(classify_seq(toks, enc))
            pos = 0
            for t in range(seq_len):
                doc_pos_all[seq_idx, t] = pos
                pos = 0 if toks[t] == eot else pos + 1
    domains = np.array(domains_list)

    eot_idx = np.where(val_ds.tokens == eot)[0]
    starts = np.concatenate(([0], eot_idx + 1))
    ends = np.concatenate((eot_idx + 1, [len(val_ds.tokens)]))
    doc_buckets = [(lo, hi) for lo, hi in DOC_BUCKET_EDGES if lo < seq_len]

    results: dict[str, Any] = {
        "seq_len": seq_len,
        "n_seqs": int(used_seqs),
        "n_tokens": int(used_seqs * seq_len),
        "domain_counts": {d: int((domains == d).sum()) for d in ("prose", "code", "math")},
        "models": {},
    }

    names: list[str] = []
    per_seq_losses: dict[str, np.ndarray] = {}
    per_pos_losses: dict[str, np.ndarray] = {}
    doc_bucket_losses: dict[str, dict[str, float]] = {}
    extrap_all: dict[int, dict[str, np.ndarray]] = {el: {} for el in args.extrap_lengths}
    icl2_all: dict[str, np.ndarray] = {}
    use_amp = device.type == "cuda"

    for ckpt_path in args.checkpoints:
        name = ckpt_path.parent.name if ckpt_path.name in ("best.pt", "latest.pt") else ckpt_path.stem
        names.append(name)
        t0 = time.perf_counter()
        model, ckpt = load_checkpoint(ckpt_path, device)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n=== {name} ({n_params / 1e6:.2f}M params, step={ckpt.get('step')}) ===", flush=True)

        seq_loss_arr = np.zeros(used_seqs, dtype=np.float64)
        pos_loss_sum = torch.zeros(seq_len, device=device, dtype=torch.float64)
        doc_b_sum = np.zeros(len(doc_buckets), dtype=np.float64)
        doc_b_cnt = np.zeros(len(doc_buckets), dtype=np.int64)

        with torch.inference_mode():
            for b, (inputs, targets) in enumerate(val_ds.iter_batches(batch_size, seq_len, device, max_batches=n_batches)):
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    hidden = forward_hidden(model, inputs)
                    weight = model.token_embeddings.weight if model.W_unembed is None else model.W_unembed.T
                    losses_bt = torch.empty((batch_size, seq_len), device=device, dtype=torch.float32)
                    for i in range(batch_size):
                        logits_i = F.linear(hidden[i], weight.to(hidden.dtype)).float()
                        losses_bt[i] = F.cross_entropy(logits_i, targets[i], reduction="none")

                losses_np = losses_bt.cpu().numpy()
                seq_loss_arr[b * batch_size : (b + 1) * batch_size] = losses_np.mean(axis=1)
                pos_loss_sum += losses_bt.sum(dim=0).double()
                dp_batch = doc_pos_all[b * batch_size : (b + 1) * batch_size]
                for bi, (lo, hi) in enumerate(doc_buckets):
                    mask = (dp_batch >= lo) & (dp_batch < hi)
                    doc_b_sum[bi] += losses_np[mask].sum()
                    doc_b_cnt[bi] += int(mask.sum())

        pos_loss = (pos_loss_sum / used_seqs).cpu().numpy()
        full_val = float(seq_loss_arr.mean())
        slice_819k = float(seq_loss_arr[:slice_seqs].mean())
        per_seq_losses[name] = seq_loss_arr
        per_pos_losses[name] = pos_loss
        doc_bucket_losses[name] = {
            f"{lo}-{hi}": float(doc_b_sum[bi] / max(doc_b_cnt[bi], 1)) for bi, (lo, hi) in enumerate(doc_buckets)
        }
        elapsed = time.perf_counter() - t0
        print(
            f"  Full val ({used_seqs * seq_len / 1e6:.2f}M tok): {full_val:.5f} (ppl {math.exp(full_val):.4f}) | "
            f"819k slice: {slice_819k:.5f} | {elapsed:.1f}s",
            flush=True,
        )

        dom_stats: dict[str, dict[str, float]] = {}
        for dom in ("prose", "code", "math"):
            dm = float(seq_loss_arr[domains == dom].mean())
            dom_stats[dom] = {"loss": dm, "ppl": math.exp(dm)}
            print(f"    {dom:6s}: {dm:.5f} (ppl {math.exp(dm):.4f})", flush=True)

        extrap_stats: dict[str, dict[str, float]] = {}
        for ext_len in args.extrap_lengths:
            long_docs = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= ext_len + 1]
            max_docs = min(args.extrap_docs, len(long_docs))
            if max_docs == 0:
                continue
            ext_arr = eval_extrap(model, val_ds, long_docs[:max_docs], ext_len, device)
            extrap_all[ext_len][name] = ext_arr
            q = ext_len // 4
            buckets = [(i * q, (i + 1) * q) for i in range(4)]
            extrap_stats[f"extrap_{ext_len // 1024}k"] = {
                f"{lo}-{hi}": round(float(ext_arr[:, lo:hi].mean()), 5) for lo, hi in buckets
            }
            print(f"  Zero-shot {ext_len} extrapolation ({max_docs} docs): {extrap_stats[f'extrap_{ext_len // 1024}k']}", flush=True)

        icl_stats: dict[str, float] = {}
        if args.icl_copy:
            icl_stats, arr2 = eval_icl_copy(model, val_ds, device)
            icl2_all[name] = arr2
            print(f"  ICL repeat-copy (2x1536): {icl_stats}", flush=True)

        readout_mean = measure_readout_weights(model, val_ds, batch_size, seq_len, device)
        print(f"  Readout weights: {readout_mean}", flush=True)

        gate_info, gate_ablations = measure_gates_and_ablations(
            model, val_ds, batch_size, seq_len, device, run_ablations=args.gate_ablations
        )
        if gate_info:
            print("  Gate spectrum:", flush=True)
            for li, gi in gate_info.items():
                print(f"    L{li}: mean={gi['stream_mean']}, hl>50={gi['ch_hl_gt50']}, hl>100={gi['ch_hl_gt100']}", flush=True)
        if gate_ablations:
            print(f"  Gate ablations (819k): {gate_ablations}", flush=True)

        results["models"][name] = {
            "step": ckpt.get("step"),
            "n_params": n_params,
            "full_val_loss": full_val,
            "full_val_ppl": math.exp(full_val),
            "slice_819k_val_loss": slice_819k,
            "domain_loss": dom_stats,
            "seq_bucket_loss": {f"{lo}-{hi}": float(pos_loss[lo:hi].mean()) for lo, hi in doc_buckets},
            "doc_bucket_loss": doc_bucket_losses[name],
            **extrap_stats,
            "icl_copy": icl_stats,
            "readout_weights": readout_mean,
            "gate_spectrum": gate_info,
            "gate_ablations_819k": gate_ablations,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Paired comparisons against the first checkpoint
    if len(names) >= 2:
        base = names[0]
        results["paired_comparisons"] = {}
        for other in names[1:]:
            diff = per_seq_losses[other] - per_seq_losses[base]
            se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
            key = f"{other}_vs_{base}"
            comp: dict[str, Any] = {
                "mean_diff": float(diff.mean()),
                "se": se,
                "t_stat": float(diff.mean() / se),
                "win_rate": float((diff < 0).mean()),
                "by_domain": {},
            }
            print(f"\n=== PAIRED COMPARISON ({other} - {base}) ===", flush=True)
            print(f"  Overall: {diff.mean():+.6f} +/- {se:.6f} (t={diff.mean() / se:+.2f}, win={100 * (diff < 0).mean():.1f}%)", flush=True)
            for dom in ("prose", "code", "math"):
                dm = diff[domains == dom]
                sd = float(dm.std(ddof=1) / math.sqrt(len(dm)))
                comp["by_domain"][dom] = {
                    "mean_diff": float(dm.mean()),
                    "se": sd,
                    "t_stat": float(dm.mean() / sd),
                    "win_rate": float((dm < 0).mean()),
                }
                print(f"    {dom:6s}: {dm.mean():+.6f} +/- {sd:.6f} (t={dm.mean() / sd:+.2f}, win={100 * (dm < 0).mean():.1f}%)", flush=True)

            print("  Per-sequence-position:", flush=True)
            for lo, hi in doc_buckets:
                pm, pv = float(per_pos_losses[base][lo:hi].mean()), float(per_pos_losses[other][lo:hi].mean())
                print(f"    seq {lo:4d}-{hi:<4d}: {base}={pm:.4f}, {other}={pv:.4f}, diff={pv - pm:+.4f}", flush=True)

            print("  Per-document-position:", flush=True)
            for lo, hi in doc_buckets:
                bk = f"{lo}-{hi}"
                pm, pv = doc_bucket_losses[base][bk], doc_bucket_losses[other][bk]
                print(f"    doc {lo:4d}-{hi:<4d}: {base}={pm:.4f}, {other}={pv:.4f}, diff={pv - pm:+.4f}", flush=True)

            results["paired_comparisons"][key] = comp

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved -> {args.out}", flush=True)
    val_ds.close()


if __name__ == "__main__":
    main()
