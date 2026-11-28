import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub.constants import HF_TOKEN_PATH

from multi_timescale_transformer.colab_runner import bundle_project

VALID_GPUS = (
    "T4",
    "L4",
    "A10",
    "A10G",
    "L40S",
    "A100",
    "A100-40GB",
    "A100-80GB",
    "H100",
    "H200",
    "B200",
    "none",
)
_GPU_CANONICAL = {g.lower(): g for g in VALID_GPUS}
DEFAULT_GPU = "H100:4"
DEFAULT_VOLUME_NAME = "mst-cache"
DEFAULT_MOUNT_PATH = "/vol"
DEFAULT_TIMEOUT_S = 86_400
DEFAULT_MAX_RETRIES = 5
MAX_MODAL_RETRIES = 10

_MODAL_APP_TEMPLATE = '''
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import modal

_CFG = json.loads(__MST_CONFIG_JSON__)

app = modal.App(_CFG["app_name"])

image = (
    modal.Image.debian_slim(python_version=_CFG["python_version"])
    .apt_install("build-essential")
    .uv_pip_install(
        "torch>=2.9.0",
        "datasets>=3.0.0",
        "huggingface-hub>=0.25.0",
        "numpy>=2.0.0",
        "tiktoken>=0.8.0",
        "uv_build",
        extra_index_url=f"https://download.pytorch.org/whl/{_CFG['cuda_tag']}",
        extra_options="--index-strategy unsafe-best-match",
    )
)
if modal.is_local():
    image = image.add_local_file(_CFG["pkg_zip"], remote_path="/root/mst_pkg.zip")

_volumes = {}
_vol = None
if _CFG["volume_name"]:
    _vol = modal.Volume.from_name(_CFG["volume_name"], create_if_missing=True)
    _volumes[_CFG["mount_path"]] = _vol

# Modal requires identical dependency graphs locally and in-container; use a placeholder value remotely.
_secrets = (
    [modal.Secret.from_dict({"HF_TOKEN": os.environ["MST_MODAL_HF_TOKEN"] if modal.is_local() else ""})]
    if _CFG.get("has_hf_token")
    else []
)

_retries = (
    modal.Retries(
        max_retries=_CFG["max_retries"],
        initial_delay=5.0,
        backoff_coefficient=1.0,
    )
    if _CFG["max_retries"] > 0
    else None
)

_fn_kwargs = {
    "image": image,
    "gpu": _CFG["gpu"],
    "timeout": _CFG["timeout"],
    "volumes": _volumes,
    "secrets": _secrets,
    "retries": _retries,
}
if _CFG["cpu"] is not None:
    _fn_kwargs["cpu"] = _CFG["cpu"]
if _CFG["memory"] is not None:
    _fn_kwargs["memory"] = _CFG["memory"]


def _commit_volume() -> None:
    if _vol is not None:
        try:
            _vol.commit()
        except Exception as exc:
            print(f"[modal-run] warning: volume.commit() failed: {exc}", flush=True)


@app.function(**_fn_kwargs)
def run_remote(remote_cmd: list[str]) -> int:
    if _vol is not None:
        _vol.reload()

    mst_dir = Path("/root/mst")
    if mst_dir.exists():
        shutil.rmtree(mst_dir)
    mst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/root/mst_pkg.zip") as z:
        z.extractall(mst_dir)

    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "-e", str(mst_dir)]
    )

    stop_sync = threading.Event()
    if _vol is not None:
        def _periodic_commit() -> None:
            while not stop_sync.wait(600.0):
                _commit_volume()

        threading.Thread(target=_periodic_commit, daemon=True).start()

    launch_cmd = list(remote_cmd)
    if launch_cmd and launch_cmd[0] == "train":
        import torch

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n_gpus > 1:
            launch_cmd = [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={n_gpus}",
                "-m",
                "multi_timescale_transformer.cli",
                *launch_cmd[1:],
            ]

    print("[modal-run] executing:", " ".join(launch_cmd), flush=True)
    try:
        proc = subprocess.Popen(launch_cmd)
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            print("[modal-run] preemption/interrupt received; forwarding SIGINT for checkpoint save...", flush=True)
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            _commit_volume()
            raise
    finally:
        stop_sync.set()
        _commit_volume()

    if rc != 0:
        raise RuntimeError(f"Remote command exited with code {rc}")
    return rc


@app.local_entrypoint()
def main() -> None:
    rc = run_remote.remote(_CFG["remote_cmd"])
    if rc != 0:
        sys.exit(rc)
'''.lstrip()


def render_modal_app(cfg: dict[str, Any]) -> str:
    """Render the self-contained Modal app script with non-secret config embedded."""
    return _MODAL_APP_TEMPLATE.replace("__MST_CONFIG_JSON__", repr(json.dumps(cfg)))


def parse_gpu_spec(spec: str) -> str | list[str] | None:
    """Parse a Modal GPU spec (e.g. 'H100', 'H100,A100-80GB', 'H100:2', or 'none')."""
    gpus: list[str] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue
        base, sep, count = item.partition(":")
        canonical_base = _GPU_CANONICAL.get(base.lower())
        if canonical_base is None:
            valid = ", ".join(VALID_GPUS)
            raise ValueError(f"Unknown Modal GPU {item!r}. Choose from: {valid} (optional ':N' count).")
        if canonical_base == "none":
            if sep:
                raise ValueError("Cannot specify a GPU count with 'none'.")
            gpus.append("none")
            continue
        if sep:
            if not count.isdigit() or int(count) < 1:
                raise ValueError(f"Invalid GPU count in {item!r}; expected positive integer after ':'.")
            entry = f"{canonical_base}:{int(count)}"
        else:
            entry = canonical_base
        if entry not in gpus:
            gpus.append(entry)

    if not gpus:
        valid = ", ".join(VALID_GPUS)
        raise ValueError(f"Empty --gpu value. Choose from: {valid}.")
    if "none" in gpus:
        if len(gpus) > 1:
            raise ValueError("Cannot combine 'none' with GPU types in --gpu.")
        return None
    return gpus[0] if len(gpus) == 1 else gpus


def _has_flag(cmd: list[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in cmd)


def prepare_remote_cmd(remote_cmd: list[str], *, auto_resume: bool) -> list[str]:
    """Optionally ensure --resume-hf is set for 'train --hf-repo' commands so retries resume cleanly."""
    cmd = list(remote_cmd)
    if (
        auto_resume
        and cmd
        and cmd[0] == "train"
        and _has_flag(cmd, "--hf-repo")
        and not _has_flag(cmd, "--resume-hf")
    ):
        cmd.append("--resume-hf")
    return cmd


def load_hf_token(*, no_hf_token: bool) -> str | None:
    """Read local HF token from HF_TOKEN env var or cached HF_TOKEN_PATH."""
    if no_hf_token:
        return None
    env_token = os.environ.get("HF_TOKEN", "").strip()
    if env_token:
        return env_token
    token_path = Path(HF_TOKEN_PATH)
    if token_path.exists():
        token = token_path.read_text(encoding="utf-8").strip()
        if token:
            return token
    print(
        f"[modal-run] warning: HF token not found at {token_path} or $HF_TOKEN (run `uv run hf auth login`)",
        flush=True,
    )
    return None


def build_modal_config(
    *,
    app_name: str,
    gpu: str | list[str] | None,
    volume_name: str | None,
    mount_path: str,
    timeout: int,
    max_retries: int,
    cpu: float | None,
    memory: int | None,
    python_version: str,
    cuda_tag: str,
    pkg_zip: Path,
    remote_cmd: list[str],
    has_hf_token: bool = False,
) -> dict[str, Any]:
    """Build the JSON-serializable config passed to the generated Modal app script."""
    return {
        "app_name": app_name,
        "gpu": gpu,
        "volume_name": volume_name,
        "mount_path": mount_path,
        "timeout": timeout,
        "max_retries": max_retries,
        "cpu": cpu,
        "memory": memory,
        "python_version": python_version,
        "cuda_tag": cuda_tag,
        "pkg_zip": str(pkg_zip),
        "remote_cmd": remote_cmd,
        "has_hf_token": has_hf_token,
    }


def _run_modal_cli(app_script: Path, *, detach: bool, env: dict[str, str]) -> int:
    cmd = ["modal", "run"]
    if detach:
        cmd.append("--detach")
    cmd.append(str(app_script))
    try:
        proc = subprocess.run(cmd, env=env, check=False)
    except FileNotFoundError:
        print(
            "[modal-run] error: 'modal' CLI not found on PATH. Install it once with:\n"
            "  uv tool install modal && modal setup",
            file=sys.stderr,
            flush=True,
        )
        return 127
    return proc.returncode


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run a project command (e.g. prepare-data / train / test) on a Modal GPU/CPU container with "
            "a persistent Volume, cached HF token secret, and automatic preemption retries."
        )
    )
    parser.add_argument("--app", "-a", default="mst-run", help="Modal app name (default: mst-run).")
    parser.add_argument(
        "--gpu",
        default=DEFAULT_GPU,
        help=(
            f"Modal GPU type, count ('H100:4'), or comma-separated fallback list ('H100:4,A100-80GB:4'). "
            f"Valid: {', '.join(VALID_GPUS)} (default: {DEFAULT_GPU})."
        ),
    )
    parser.add_argument(
        "--volume",
        default=DEFAULT_VOLUME_NAME,
        help=f"Persistent Modal Volume name mounted at --mount-path, or 'none' to disable (default: {DEFAULT_VOLUME_NAME}).",
    )
    parser.add_argument(
        "--mount-path",
        default=DEFAULT_MOUNT_PATH,
        help=f"Container mount path for --volume (default: {DEFAULT_MOUNT_PATH}).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_S,
        help=f"Container timeout in seconds, up to 86400 (default: {DEFAULT_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Max Modal preemption/infra retries, 0..{MAX_MODAL_RETRIES} (default: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--detach",
        "-d",
        action="store_true",
        help="Run with `modal run --detach` so training continues on Modal if your terminal disconnects.",
    )
    parser.add_argument("--cpu", type=float, default=None, help="Optional CPU core count (e.g. 8 for prepare-data).")
    parser.add_argument("--memory", type=int, default=None, help="Optional memory in MiB (e.g. 32768).")
    parser.add_argument(
        "--python-version", default="3.12", help="Python version inside the Modal container image (default: 3.12)."
    )
    parser.add_argument(
        "--cuda", default="cu128", help="PyTorch wheel CUDA index tag in the Modal image (default: cu128)."
    )
    parser.add_argument("--no-hf-token", action="store_true", help="Skip forwarding local HF token as a Modal secret.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Local project root containing pyproject.toml and src/ (default: cwd).",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Remote command after '--' (e.g. -- train --steps 1000).")
    args = parser.parse_args(argv)

    try:
        gpu = parse_gpu_spec(args.gpu)
    except ValueError as exc:
        parser.error(str(exc))

    if not 0 <= args.max_retries <= MAX_MODAL_RETRIES:
        parser.error(f"--max-retries must be between 0 and {MAX_MODAL_RETRIES}.")
    if args.timeout <= 0 or args.timeout > DEFAULT_TIMEOUT_S:
        parser.error(f"--timeout must be between 1 and {DEFAULT_TIMEOUT_S} seconds.")

    remote_cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not remote_cmd:
        parser.error("Provide a remote command after '--', e.g.: uv run modal-run -- train --steps 1000")

    volume_name = None if args.volume.strip().lower() == "none" else args.volume.strip()
    prepared_cmd = prepare_remote_cmd(remote_cmd, auto_resume=args.max_retries > 0)
    hf_token = load_hf_token(no_hf_token=args.no_hf_token)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pkg_zip = bundle_project(args.project_root, tmp_dir / "mst_pkg.zip")
            cfg = build_modal_config(
                app_name=args.app,
                gpu=gpu,
                volume_name=volume_name,
                mount_path=args.mount_path,
                timeout=args.timeout,
                max_retries=args.max_retries,
                cpu=args.cpu,
                memory=args.memory,
                python_version=args.python_version,
                cuda_tag=args.cuda,
                pkg_zip=pkg_zip,
                remote_cmd=prepared_cmd,
                has_hf_token=hf_token is not None,
            )
            app_script = tmp_dir / "modal_app.py"
            app_script.write_text(render_modal_app(cfg), encoding="utf-8")

            env = dict(os.environ)
            if hf_token is not None:
                env["MST_MODAL_HF_TOKEN"] = hf_token
            else:
                env.pop("MST_MODAL_HF_TOKEN", None)

            rc = _run_modal_cli(app_script, detach=args.detach, env=env)
            if rc != 0:
                sys.exit(rc)
    except KeyboardInterrupt:
        print("\n[modal-run] interrupted locally.", flush=True)
        sys.exit(130)
