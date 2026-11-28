from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

_CREATED_REPOS: set[tuple[str, str]] = set()


def _ensure_repo(api: HfApi, repo_id: str, repo_type: str, *, private: bool = True) -> None:
    key = (repo_id, repo_type)
    if key not in _CREATED_REPOS:
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
        _CREATED_REPOS.add(key)


def push_data_dir(
    local_dir: Path,
    repo_id: str,
    *,
    subdir: str = "",
    private: bool = True,
) -> None:
    """Upload tokenized shard files (train.bin, val.bin, meta.json) to a Hugging Face dataset repo."""
    api = HfApi()
    _ensure_repo(api, repo_id, "dataset", private=private)
    prefix = f"{subdir.strip('/')}/" if subdir.strip("/") else ""

    ops: list[CommitOperationAdd] = []
    for name in ("meta.json", "val.bin", "train.bin"):
        p = local_dir / name
        if p.exists():
            ops.append(CommitOperationAdd(path_in_repo=f"{prefix}{name}", path_or_fileobj=str(p)))
    assert ops, f"No shard files found in {local_dir}"

    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=ops,
        commit_message=f"Upload tokenized data shard ({prefix or 'root'})",
    )
    print(f"pushed data shard -> hf://datasets/{repo_id}/{prefix}", flush=True)


def pull_data_dir(
    repo_id: str,
    local_dir: Path,
    *,
    subdir: str = "",
) -> Path:
    """Download tokenized shard files from a Hugging Face dataset repo into local_dir."""
    local_dir.mkdir(parents=True, exist_ok=True)
    clean_sub = subdir.strip("/")
    prefix = f"{clean_sub}/" if clean_sub else ""
    patterns = [f"{prefix}meta.json", f"{prefix}val.bin", f"{prefix}train.bin"]

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        allow_patterns=patterns,
    )
    shard_dir = local_dir / clean_sub if clean_sub else local_dir
    print(f"pulled data shard <- hf://datasets/{repo_id}/{prefix} -> {shard_dir}", flush=True)
    return shard_dir


def push_run_files(
    checkpoint_dir: Path,
    repo_id: str,
    run_name: str,
    filenames: list[str],
    *,
    step: int,
    private: bool = True,
) -> None:
    """Atomically upload checkpoint(s) and metrics.jsonl to <repo_id>/<run_name>/ in one HF commit."""
    api = HfApi()
    _ensure_repo(api, repo_id, "model", private=private)
    prefix = f"{run_name.strip('/')}/"

    ops = [
        CommitOperationAdd(path_in_repo=f"{prefix}{name}", path_or_fileobj=str(checkpoint_dir / name))
        for name in filenames
        if (checkpoint_dir / name).exists()
    ]
    if not ops:
        return

    api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=f"{run_name}: checkpoint at step {step}",
    )
    names = ", ".join(Path(op.path_in_repo).name for op in ops)
    print(f"pushed [{names}] -> hf://{repo_id}/{prefix}", flush=True)


def pull_run_checkpoint(
    repo_id: str,
    run_name: str,
    local_dir: Path,
    *,
    filename: str = "latest.pt",
    include_metrics: bool = True,
) -> Path | None:
    """Download a checkpoint (and optionally metrics.jsonl) from <repo_id>/<run_name>/."""
    local_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{run_name.strip('/')}/"
    try:
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="model",
                filename=f"{prefix}{filename}",
                local_dir=str(local_dir),
            )
        )
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None

    # Move/copy to flat local_dir/filename if hf_hub_download nested under run_name/
    target = local_dir / filename
    if downloaded.resolve() != target.resolve():
        target.write_bytes(downloaded.read_bytes())

    if include_metrics:
        try:
            m_dl = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="model",
                    filename=f"{prefix}metrics.jsonl",
                    local_dir=str(local_dir),
                )
            )
            m_target = local_dir / "metrics.jsonl"
            if m_dl.resolve() != m_target.resolve():
                m_target.write_bytes(m_dl.read_bytes())
        except (EntryNotFoundError, RepositoryNotFoundError):
            print(f"no prior metrics.jsonl found at hf://{repo_id}/{prefix}metrics.jsonl", flush=True)

    print(f"pulled {filename} <- hf://{repo_id}/{prefix}{filename}", flush=True)
    return target
