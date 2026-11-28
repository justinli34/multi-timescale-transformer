import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

from huggingface_hub.constants import HF_TOKEN_PATH

VALID_GPUS = ("T4", "L4", "A100", "H100", "G4", "none")
_GPU_CANONICAL = {g.lower(): g for g in VALID_GPUS}
EXIT_SENTINEL = "__MST_EXIT_CODE__="

_REMOTE_BOOTSTRAP = f"""
import importlib.util, json, os, subprocess, sys, traceback, zipfile
from pathlib import Path

try:
    hf_tmp = Path("/content/.hf_token")
    if hf_tmp.exists():
        hf_dst = Path("/root/.cache/huggingface/token")
        hf_dst.parent.mkdir(parents=True, exist_ok=True)
        hf_dst.write_bytes(hf_tmp.read_bytes())
        hf_dst.chmod(0o600)
        hf_tmp.unlink()

    mst_dir = Path("/content/mst")
    mst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/mst_pkg.zip") as z:
        z.extractall(mst_dir)

    if importlib.util.find_spec("multi_timescale_transformer") is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tiktoken", "datasets", "huggingface-hub", "uv_build"])
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "-e", str(mst_dir)]
        )

    cmd = json.loads(os.environ["MST_REMOTE_CMD"])
    print("[colab-run] executing:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    print(f"\\n{EXIT_SENTINEL}{{rc}}", flush=True)
except Exception:
    traceback.print_exc()
    print("\\n{EXIT_SENTINEL}1", flush=True)
""".lstrip()


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def parse_gpu_list(spec: str) -> list[str]:
    """Parse a GPU name or comma-separated fallback list (e.g. 'A100,L4')."""
    gpus: list[str] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue
        canonical = _GPU_CANONICAL.get(item.lower())
        if canonical is None:
            valid = ", ".join(VALID_GPUS)
            raise ValueError(f"Unknown GPU {item!r}. Choose from: {valid}")
        if canonical not in gpus:
            gpus.append(canonical)
    if not gpus:
        valid = ", ".join(VALID_GPUS)
        raise ValueError(f"Empty --gpu value. Choose from: {valid}")
    return gpus


def _has_flag(cmd: list[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in cmd)


def prepare_attempt_cmd(remote_cmd: list[str], attempt: int) -> list[str]:
    """Build the remote command for a given attempt, auto-enabling --resume-hf on retries."""
    cmd = list(remote_cmd)
    if attempt > 1 and cmd and cmd[0] == "train" and _has_flag(cmd, "--hf-repo") and not _has_flag(cmd, "--resume-hf"):
        cmd.append("--resume-hf")
    return cmd


def bundle_project(project_root: Path, dst_zip: Path) -> Path:
    """Zip source files, tests, pyproject.toml, and README.md for fast Colab upload."""
    with zipfile.ZipFile(dst_zip, "w", zipfile.ZIP_DEFLATED) as z:
        candidates = (
            list(project_root.glob("src/**/*.py"))
            + list(project_root.glob("tests/**/*.py"))
            + [project_root / "pyproject.toml", project_root / "README.md"]
        )
        for path in candidates:
            if path.exists() and "__pycache__" not in path.parts:
                z.write(path, path.relative_to(project_root))
    return dst_zip


def _run_colab(args: list[str], *, check: bool = True, env: dict[str, str] | None = None) -> None:
    subprocess.run(["colab", *args], check=check, env=env)


def _provision_session(
    session: str,
    gpus: list[str],
    *,
    high_mem: bool,
    wait: bool,
    retry_interval: float,
) -> str:
    """Provision a Colab VM, trying fallback GPUs and optionally polling until capacity opens."""
    fast_probe = wait or len(gpus) > 1
    env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"} if fast_probe else None
    round_num = 0

    while True:
        round_num += 1
        last_exc: subprocess.CalledProcessError | None = None
        for gpu in gpus:
            new_args = ["new", "-s", session]
            if gpu != "none":
                new_args += ["--gpu", gpu]
            if high_mem:
                new_args.append("--high-mem")
            try:
                _run_colab(new_args, env=env)
                if len(gpus) > 1 or round_num > 1:
                    print(f"[colab-run] [{_ts()}] provisioned session {session!r} (gpu={gpu})", flush=True)
                return gpu
            except subprocess.CalledProcessError as exc:
                last_exc = exc
                if len(gpus) > 1:
                    print(f"[colab-run] [{_ts()}] gpu={gpu} unavailable; trying next option...", flush=True)

        if not wait:
            assert last_exc is not None
            raise last_exc

        gpu_desc = ", ".join(gpus)
        print(
            f"[colab-run] [{_ts()}] no capacity for [{gpu_desc}] (round {round_num}); "
            f"retrying in {retry_interval:g}s...",
            flush=True,
        )
        time.sleep(retry_interval)


def _exec_remote(session: str, runner_py: Path, remote_cmd: list[str], *, timeout: float) -> int | None:
    """Stream `colab exec` output live and return remote exit code, or None on disconnect."""
    cmd = [
        "colab",
        "exec",
        "-s",
        session,
        "--timeout",
        str(timeout),
        "--env",
        f"MST_REMOTE_CMD={json.dumps(remote_cmd)}",
        "-f",
        str(runner_py),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    remote_rc: int | None = None
    try:
        for line in proc.stdout:
            stripped = line.strip()
            if stripped.startswith(EXIT_SENTINEL):
                try:
                    remote_rc = int(stripped.removeprefix(EXIT_SENTINEL))
                except ValueError:
                    remote_rc = 1
                continue
            print(line, end="", flush=True)
    finally:
        proc.wait()
    return remote_rc


def _run_single_attempt(
    *,
    session: str,
    gpus: list[str],
    high_mem: bool,
    reuse: bool,
    keep: bool,
    no_hf_token: bool,
    timeout: float,
    project_root: Path,
    remote_cmd: list[str],
    wait: bool,
    retry_interval: float,
    force_stop_on_disconnect: bool,
) -> int | None:
    """Provision (or reuse) a Colab VM, run remote_cmd once, and clean up.

    Returns:
        int: Remote command's exit code (0 = success, non-zero = deterministic app error).
        None: Infrastructure disconnect / preemption / upload failure before completion.
    """
    created_session = False
    completed = False
    if not reuse:
        _provision_session(session, gpus, high_mem=high_mem, wait=wait, retry_interval=retry_interval)
        created_session = True

    try:
        if not no_hf_token:
            token_path = Path(HF_TOKEN_PATH)
            if token_path.exists():
                _run_colab(["upload", "-s", session, str(token_path), "/content/.hf_token"])
            else:
                print(
                    f"[colab-run] warning: HF token not found at {token_path} (run `uv run hf auth login`)",
                    flush=True,
                )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pkg_zip = bundle_project(project_root, tmp_dir / "mst_pkg.zip")
            runner_py = tmp_dir / "remote_runner.py"
            runner_py.write_text(_REMOTE_BOOTSTRAP, encoding="utf-8")

            _run_colab(["upload", "-s", session, str(pkg_zip), "/content/mst_pkg.zip"])
            remote_rc = _exec_remote(session, runner_py, remote_cmd, timeout=timeout)
            completed = remote_rc is not None
            return remote_rc
    except subprocess.CalledProcessError:
        return None
    finally:
        should_stop = (not keep and (created_session or not reuse)) or (force_stop_on_disconnect and not completed)
        if should_stop:
            print(f"[colab-run] stopping session {session!r}...", flush=True)
            _run_colab(["stop", "-s", session], check=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Provision a Colab GPU VM, upload cached HF token + repo, stream a remote command "
            "(e.g. prepare-data / train / test), and automatically stop the VM on exit."
        )
    )
    parser.add_argument("--session", "-s", default="mst-run", help="Colab session name.")
    parser.add_argument(
        "--gpu",
        default="A100",
        help=f"GPU type or comma-separated fallback priority list (e.g. 'A100,L4'). Valid: {', '.join(VALID_GPUS)}.",
    )
    parser.add_argument("--high-mem", action="store_true", help="Request high-RAM machine shape.")
    parser.add_argument(
        "--reuse", action="store_true", help="Reuse an already-running session instead of creating one."
    )
    parser.add_argument("--keep", action="store_true", help="Keep the VM running after completion (default: stop VM).")
    parser.add_argument("--no-hf-token", action="store_true", help="Skip uploading ~/.cache/huggingface/token.")
    parser.add_argument(
        "--timeout", type=float, default=0.0, help="colab exec silence timeout in seconds (0 = no limit)."
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Keep polling until a GPU in --gpu is available instead of failing on 503 capacity errors.",
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help=(
            "Automatically recover from mid-run Colab disconnects/preemptions by waiting for a fresh VM and "
            "re-running (implies --wait; automatically adds --resume-hf on retries for 'train --hf-repo')."
        ),
    )
    parser.add_argument(
        "--retry-interval",
        type=float,
        default=120.0,
        help="Seconds to sleep between capacity polls or mid-run reconnect attempts (default: 120).",
    )
    parser.add_argument(
        "--max-restarts",
        type=int,
        default=0,
        help="Max mid-run restarts under --auto-resume (0 = unlimited).",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Local project root containing pyproject.toml and src/ (default: cwd).",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Remote command after '--' (e.g. -- train --steps 1000).")
    args = parser.parse_args(argv)

    try:
        gpus = parse_gpu_list(args.gpu)
    except ValueError as exc:
        parser.error(str(exc))

    remote_cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not remote_cmd:
        parser.error("Provide a remote command after '--', e.g.: uv run colab-run -- train --steps 1000")

    wait = args.wait or args.auto_resume
    if args.auto_resume and remote_cmd[0] == "train" and not _has_flag(remote_cmd, "--hf-repo"):
        print(
            "[colab-run] warning: --auto-resume with 'train' has no --hf-repo; "
            "restarts on a fresh VM will start from step 0.",
            flush=True,
        )

    attempt = 0
    restarts = 0
    try:
        while True:
            attempt += 1
            attempt_cmd = prepare_attempt_cmd(remote_cmd, attempt)
            remote_rc = _run_single_attempt(
                session=args.session,
                gpus=gpus,
                high_mem=args.high_mem,
                reuse=args.reuse and attempt == 1,
                keep=args.keep,
                no_hf_token=args.no_hf_token,
                timeout=args.timeout,
                project_root=args.project_root,
                remote_cmd=attempt_cmd,
                wait=wait,
                retry_interval=args.retry_interval,
                force_stop_on_disconnect=args.auto_resume,
            )
            if remote_rc == 0:
                return
            if remote_rc is not None:
                print(
                    f"[colab-run] remote command failed with exit code {remote_rc}; not retrying.",
                    flush=True,
                )
                sys.exit(remote_rc)

            if not args.auto_resume:
                print("[colab-run] session disconnected before remote command completed.", flush=True)
                sys.exit(1)

            restarts += 1
            if args.max_restarts > 0 and restarts > args.max_restarts:
                print(
                    f"[colab-run] exceeded --max-restarts ({args.max_restarts}); aborting.",
                    flush=True,
                )
                sys.exit(1)

            limit_str = f"{restarts}/{args.max_restarts}" if args.max_restarts > 0 else f"#{restarts}"
            print(
                f"[colab-run] [{_ts()}] session disconnected mid-run; restarting ({limit_str}) "
                f"in {args.retry_interval:g}s...",
                flush=True,
            )
            time.sleep(args.retry_interval)
    except KeyboardInterrupt:
        print("\n[colab-run] interrupted by user.", flush=True)
        sys.exit(130)
