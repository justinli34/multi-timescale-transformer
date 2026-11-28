import argparse
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

from huggingface_hub.constants import HF_TOKEN_PATH

_REMOTE_BOOTSTRAP = """
import importlib.util, json, os, subprocess, sys, zipfile
from pathlib import Path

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
if rc != 0:
    sys.exit(rc)
""".lstrip()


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


def _run_colab(args: list[str], *, check: bool = True) -> None:
    subprocess.run(["colab", *args], check=check)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Provision a Colab GPU VM, upload cached HF token + repo, stream a remote command "
            "(e.g. prepare-data / train / test), and automatically stop the VM on exit."
        )
    )
    parser.add_argument("--session", "-s", default="mst-run", help="Colab session name.")
    parser.add_argument("--gpu", default="A100", choices=("T4", "L4", "A100", "H100", "G4", "none"))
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
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Local project root containing pyproject.toml and src/ (default: cwd).",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Remote command after '--' (e.g. -- train --steps 1000).")
    args = parser.parse_args(argv)

    remote_cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not remote_cmd:
        parser.error("Provide a remote command after '--', e.g.: uv run colab-run -- train --steps 1000")

    created_session = False
    try:
        if not args.reuse:
            new_args = ["new", "-s", args.session]
            if args.gpu != "none":
                new_args += ["--gpu", args.gpu]
            if args.high_mem:
                new_args.append("--high-mem")
            _run_colab(new_args)
            created_session = True

        # Option 1: upload cached HF token file to /content/.hf_token (bootstrap moves it to ~/.cache/huggingface/token)
        if not args.no_hf_token:
            token_path = Path(HF_TOKEN_PATH)
            if token_path.exists():
                _run_colab(["upload", "-s", args.session, str(token_path), "/content/.hf_token"])
            else:
                print(
                    f"[colab-run] warning: HF token not found at {token_path} (run `uv run hf auth login`)", flush=True
                )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pkg_zip = bundle_project(args.project_root, tmp_dir / "mst_pkg.zip")
            runner_py = tmp_dir / "remote_runner.py"
            runner_py.write_text(_REMOTE_BOOTSTRAP, encoding="utf-8")

            _run_colab(["upload", "-s", args.session, str(pkg_zip), "/content/mst_pkg.zip"])
            _run_colab(
                [
                    "exec",
                    "-s",
                    args.session,
                    "--timeout",
                    str(args.timeout),
                    "--env",
                    f"MST_REMOTE_CMD={json.dumps(remote_cmd)}",
                    "-f",
                    str(runner_py),
                ]
            )
    finally:
        if not args.keep and (created_session or not args.reuse):
            print(f"[colab-run] stopping session {args.session!r}...", flush=True)
            _run_colab(["stop", "-s", args.session], check=False)
