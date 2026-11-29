"""Summarize and compare metrics.jsonl training logs across runs.

Example:
    uv run python scripts/analyze_logs.py \
        checkpoints/mhc_full_4k_2b checkpoints/mst_v2_full_4k_2b \
        checkpoints/mhc_swa3to1_4k_2b checkpoints/mst_v2_swa3to1_4k_2b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_metrics(path: Path) -> list[dict]:
    metrics_file = path / "metrics.jsonl" if path.is_dir() else path
    return [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def count_spikes(records: list[dict], threshold: float = 0.3) -> int:
    spikes = 0
    for i in range(5, len(records)):
        prev_med = float(np.median([r["train_loss"] for r in records[i - 5 : i]]))
        if records[i]["train_loss"] - prev_med > threshold:
            spikes += 1
    return spikes


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare metrics.jsonl training logs across runs.")
    parser.add_argument("runs", type=Path, nargs="+", help="Checkpoint directories or metrics.jsonl paths.")
    parser.add_argument("--spike-threshold", type=float, default=0.3, help="Train-loss jump above rolling median.")
    args = parser.parse_args()

    runs: dict[str, list[dict]] = {}
    for p in args.runs:
        name = p.name if p.is_dir() else p.parent.name
        runs[name] = load_metrics(p)

    print("=== SUMMARY (819k Training Val Slice) ===")
    print(f"{'run':24s} | {'wall(m)':>7s} | {'med tok/s':>9s} | {'best val (@step)':>17s} | {'last val':>8s} | {'spikes':>6s}")
    print("-" * 86)
    for name, recs in runs.items():
        evals = [r for r in recs if "val_loss" in r]
        best = min(evals, key=lambda r: r["val_loss"])
        tps = sorted(r["tok_per_sec"] for r in recs[1:])
        med_tps = tps[len(tps) // 2] if tps else 0.0
        spikes = count_spikes(recs, threshold=args.spike_threshold)
        print(
            f"{name:24s} | {recs[-1]['wall_time_s'] / 60:7.1f} | {med_tps:9,.0f} | "
            f"{best['val_loss']:8.4f} ({best['step']:5d}) | {evals[-1]['val_loss']:8.4f} | {spikes:6d}"
        )

    by_step = {name: {r["step"]: r["val_loss"] for r in recs if "val_loss" in r} for name, recs in runs.items()}
    common_steps = sorted(set.intersection(*(set(m.keys()) for m in by_step.values())))
    if common_steps:
        names = list(runs.keys())
        print("\n=== STEP-BY-STEP VALIDATION LOSS ===")
        header = f"{'step':>6s} | " + " | ".join(f"{n[:14]:>14s}" for n in names)
        print(header)
        print("-" * len(header))
        for step in common_steps:
            vals = " | ".join(f"{by_step[n][step]:14.4f}" for n in names)
            print(f"{step:6d} | {vals}")


if __name__ == "__main__":
    main()
