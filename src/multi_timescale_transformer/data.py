import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import tiktoken
import torch


@dataclass(frozen=True)
class DataSource:
    name: str
    hf_path: str
    hf_config: str | None
    text_column: str
    weight: float


# Ungated, direct-text pretraining presets (all stream cleanly via Hugging Face datasets)
PRESETS: dict[str, tuple[DataSource, ...]] = {
    "mix": (
        DataSource("fineweb-edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 0.65),
        DataSource("codeparrot-python", "codeparrot/codeparrot-clean", None, "content", 0.25),
        DataSource("finemath", "HuggingFaceTB/finemath", "finemath-4plus", "text", 0.10),
    ),
    "fineweb": (DataSource("fineweb-edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 1.0),),
}


def get_tokenizer(name: str = "gpt2") -> tiktoken.Encoding:
    return tiktoken.get_encoding(name)


def pad_vocab_size(vocab_size: int, multiple: int = 64) -> int:
    """Round vocab_size up to a multiple of 64 for Tensor Core-aligned output GEMMs."""
    return ((vocab_size + multiple - 1) // multiple) * multiple


class TokenDataset:
    """Memory-mapped flat uint16 token shard for fast random and sequential batching."""

    def __init__(self, path: Path):
        self.path = path
        self.tokens: np.memmap = np.memmap(path, dtype=np.uint16, mode="r")

    def close(self) -> None:
        mmap = getattr(self.tokens, "_mmap", None)
        if mmap is not None:
            mmap.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.tokens)

    def get_batch(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample random (inputs, targets) of shape (batch_size, seq_len)."""
        max_start = len(self.tokens) - seq_len - 1
        assert max_start > 0, f"Dataset at {self.path} ({len(self.tokens)} tokens) too short for seq_len={seq_len}"
        starts = (
            rng.integers(0, max_start, size=batch_size)
            if rng is not None
            else np.random.randint(0, max_start, size=batch_size)
        )
        chunk = np.stack([self.tokens[s : s + seq_len + 1] for s in starts]).astype(np.int64)
        batch = torch.from_numpy(chunk)
        if device.type == "cuda":
            batch = batch.pin_memory().to(device, non_blocking=True)
        else:
            batch = batch.to(device)
        return batch[:, :-1], batch[:, 1:]

    def iter_batches(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        max_batches: int | None = None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield deterministic non-overlapping validation batches."""
        stride = batch_size * seq_len
        n_batches = (len(self.tokens) - 1) // stride
        if max_batches is not None:
            n_batches = min(n_batches, max_batches)
        assert n_batches > 0, f"Dataset at {self.path} ({len(self.tokens)} tokens) cannot form a single batch"

        for b in range(n_batches):
            offset = b * stride
            chunk = self.tokens[offset : offset + stride + 1].astype(np.int64)
            inputs = torch.from_numpy(chunk[:-1].reshape(batch_size, seq_len))
            targets = torch.from_numpy(chunk[1:].reshape(batch_size, seq_len))
            if device.type == "cuda":
                inputs = inputs.pin_memory().to(device, non_blocking=True)
                targets = targets.pin_memory().to(device, non_blocking=True)
            else:
                inputs = inputs.to(device)
                targets = targets.to(device)
            yield inputs, targets


class BatchPrefetcher:
    """Sequential, double-buffered pinned uint16 -> GPU async prefetcher.

    Walks contiguously through train.bin starting at `start_offset` (typically `tokens_seen`),
    guaranteeing zero duplicate tokens within an epoch, exact resumability, identical token
    order across models, and OS sequential page-cache read-ahead.
    """

    def __init__(
        self,
        dataset: TokenDataset,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        *,
        start_offset: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ):
        assert 0 <= rank < world_size, f"Invalid rank={rank} for world_size={world_size}"
        self.dataset = dataset
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.micro_tokens = batch_size * seq_len
        self.stride_tokens = self.micro_tokens * world_size
        self.needed = self.micro_tokens + 1
        self.n_tokens = len(dataset.tokens)
        assert self.n_tokens >= self.needed, (
            f"Dataset ({self.n_tokens} tokens) too short for batch_size={batch_size}, seq_len={seq_len}"
        )
        self.cursor = (start_offset + rank * self.micro_tokens) % self.n_tokens

        self.use_cuda = device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device=device) if self.use_cuda else None
        # Two reusable pinned uint16 buffers (avoids per-batch pin_memory allocations)
        self.host_bufs = [torch.empty((self.needed,), dtype=torch.uint16, pin_memory=self.use_cuda) for _ in range(2)]
        self.buf_events: list[torch.cuda.Event | None] = [None, None]
        self.buf_idx = 0
        self._next_batch: tuple[torch.Tensor, torch.Tensor] | None = None
        self._enqueue_next()

    def _enqueue_next(self) -> None:
        idx = self.buf_idx
        self.buf_idx ^= 1
        # Ensure previous H2D transfer from this pinned buffer finished before CPU overwrites it
        ev = self.buf_events[idx]
        if ev is not None:
            ev.synchronize()

        buf = self.host_bufs[idx]
        arr = buf.numpy()
        end = self.cursor + self.needed
        if end <= self.n_tokens:
            arr[:] = self.dataset.tokens[self.cursor : end]
        else:
            first = self.n_tokens - self.cursor
            arr[:first] = self.dataset.tokens[self.cursor :]
            arr[first:] = self.dataset.tokens[: self.needed - first]
        self.cursor = (self.cursor + self.stride_tokens) % self.n_tokens

        if self.copy_stream is not None:
            with torch.cuda.stream(self.copy_stream):
                # Transfer uint16 (2 bytes/tok) and cast to int64 on GPU
                gpu_batch = buf.to(self.device, non_blocking=True).to(torch.long)
                done = torch.cuda.Event()
                done.record(self.copy_stream)
                self.buf_events[idx] = done
                self._next_batch = (
                    gpu_batch[:-1].view(self.batch_size, self.seq_len),
                    gpu_batch[1:].view(self.batch_size, self.seq_len),
                )
        else:
            cpu_batch = buf.to(torch.long)
            self._next_batch = (
                cpu_batch[:-1].view(self.batch_size, self.seq_len),
                cpu_batch[1:].view(self.batch_size, self.seq_len),
            )

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._next_batch is not None
        if self.copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
        batch = self._next_batch
        if self.copy_stream is not None:
            # Guard the returned GPU tensors until compute stream finishes using them
            batch[0].record_stream(torch.cuda.current_stream(self.device))
            batch[1].record_stream(torch.cuda.current_stream(self.device))
        self._enqueue_next()
        return batch


def _iter_source_tokens(
    source: DataSource,
    enc: tiktoken.Encoding,
    *,
    max_doc_chars: int = 100_000,
    encode_batch_size: int = 256,
) -> Iterator[list[int]]:
    from datasets import load_dataset

    ds = load_dataset(source.hf_path, source.hf_config, split="train", streaming=True)
    eot = enc.eot_token
    num_threads = os.cpu_count() or 4
    batch: list[str] = []

    for row in ds:
        text = row.get(source.text_column)
        # Skip empty or huge autogenerated/vendored files that skew data mix and add noise
        if not text or len(text) > max_doc_chars:
            continue
        batch.append(text)
        if len(batch) >= encode_batch_size:
            for ids in enc.encode_ordinary_batch(batch, num_threads=num_threads):
                if ids:
                    ids.append(eot)
                    yield ids
            batch.clear()

    if batch:
        for ids in enc.encode_ordinary_batch(batch, num_threads=num_threads):
            if ids:
                ids.append(eot)
                yield ids


def prepare_data(
    out_dir: Path,
    *,
    preset: str = "mix",
    train_tokens: int = 3_000_000_000,
    val_tokens: int = 5_000_000,
    tokenizer_name: str = "gpt2",
    seed: int = 42,
    flush_size: int = 1_000_000,
) -> Path:
    """Stream, mix, and tokenize Hugging Face datasets into flat uint16 val.bin and train.bin shards."""
    assert preset in PRESETS, f"Unknown preset {preset!r}. Choose from {list(PRESETS)}"
    sources = PRESETS[preset]
    enc = get_tokenizer(tokenizer_name)
    assert enc.n_vocab <= np.iinfo(np.uint16).max, f"Tokenizer vocab {enc.n_vocab} exceeds uint16"

    out_dir.mkdir(parents=True, exist_ok=True)
    val_path = out_dir / "val.bin"
    train_path = out_dir / "train.bin"

    weights = np.array([s.weight for s in sources], dtype=np.float64)
    weights /= weights.sum()
    rng = np.random.default_rng(seed)

    iterators = [_iter_source_tokens(src, enc) for src in sources]
    source_counts = [0 for _ in sources]

    def write_split(path: Path, target_tokens: int, label: str) -> int:
        written = 0
        buf: list[int] = []
        t0 = time.perf_counter()
        last_log = t0

        with path.open("wb") as f:
            while written < target_tokens:
                # Pick next source proportionally by remaining deficit relative to target mix
                total_so_far = max(sum(source_counts), 1)
                current_frac = np.array(source_counts, dtype=np.float64) / total_so_far
                deficit = weights - current_frac
                idx = int(np.argmax(deficit)) if written > 0 else int(rng.choice(len(sources), p=weights))

                try:
                    doc_tokens = next(iterators[idx])
                except StopIteration:
                    iterators[idx] = _iter_source_tokens(sources[idx], enc)
                    doc_tokens = next(iterators[idx])

                remaining = target_tokens - written - len(buf)
                if len(doc_tokens) > remaining:
                    doc_tokens = doc_tokens[:remaining]
                buf.extend(doc_tokens)
                source_counts[idx] += len(doc_tokens)

                if len(buf) >= flush_size or written + len(buf) >= target_tokens:
                    arr = np.asarray(buf, dtype=np.uint16)
                    arr.tofile(f)
                    written += len(arr)
                    buf.clear()

                    now = time.perf_counter()
                    if now - last_log >= 10.0 or written >= target_tokens:
                        rate = written / max(now - t0, 1e-6)
                        pct = 100.0 * written / target_tokens
                        print(
                            f"[{label}] {written:,} / {target_tokens:,} tokens ({pct:.1f}%) | {rate:,.0f} tok/s",
                            flush=True,
                        )
                        last_log = now
        return written

    print(f"Preparing preset={preset!r} ({tokenizer_name}, vocab={enc.n_vocab}) -> {out_dir}", flush=True)
    actual_val = write_split(val_path, val_tokens, "val")
    actual_train = write_split(train_path, train_tokens, "train")

    total_written = max(sum(source_counts), 1)
    meta = {
        "preset": preset,
        "tokenizer": tokenizer_name,
        "vocab_size": enc.n_vocab,
        "dtype": "uint16",
        "val_tokens": actual_val,
        "train_tokens": actual_train,
        "sources": [
            {
                "name": s.name,
                "hf_path": s.hf_path,
                "hf_config": s.hf_config,
                "target_weight": float(w),
                "actual_tokens": count,
                "actual_weight": count / total_written,
            }
            for s, w, count in zip(sources, weights, source_counts, strict=True)
        ],
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"Wrote {val_path} ({actual_val:,} tokens), {train_path} ({actual_train:,} tokens), and {meta_path}", flush=True
    )
    return out_dir
