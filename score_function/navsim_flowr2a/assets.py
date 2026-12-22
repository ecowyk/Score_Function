"""Obtain only the official source and Stage 2 checkpoint. Uses the standard library."""

import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

FLOWR2A_COMMIT = "f4231a2ca12db9127e6b3712e33a60ee3ff2ebd9"
CHECKPOINT_SHA256 = "85ac10144768581b83ae4ac5bcba3e8d51e31bd921005ec590bfb35bdcc8eb90"
REPO = "https://github.com/hku-sail/FlowR2A.git"
MODEL = "lixirui142/FlowR2A/resolve/main/flowr2a_s2.ckpt"


def check_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            digest.update(data)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(
            f"Wrong SHA256 for {path}: {digest.hexdigest()}. "
            f"Obtain the official file at https://huggingface.co/{MODEL}"
        )


def prepare(devkit, checkpoint, offline=False):
    """Use existing assets read-only. Only publish complete downloads."""
    if not devkit.exists() and not offline:
        devkit.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=devkit.parent) as folder:
            dest = Path(folder) / "source"
            subprocess.run(["git", "clone", "--no-checkout", REPO, str(dest)], check=True)
            subprocess.run(["git", "-C", str(dest), "checkout", "--detach", FLOWR2A_COMMIT], check=True)
            dest.rename(devkit)
    if not (devkit / "navsim/agents/flowr2a/flowr2a_backbone.py").is_file():
        raise FileNotFoundError(f"Expected {REPO} at {devkit}, revision {FLOWR2A_COMMIT}")
    if not checkpoint.exists() and not offline:
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=checkpoint.parent) as folder:
            dest = Path(folder) / checkpoint.name
            subprocess.run(
                [
                    "curl",
                    "-fL",
                    "--retry",
                    "4",
                    "--connect-timeout",
                    "30",
                    "--silent",
                    "--show-error",
                    "-o",
                    str(dest),
                    f"{endpoint}/{MODEL}",
                ],
                check=True,
            )
            check_file(dest)
            dest.rename(checkpoint)
    else:
        check_file(checkpoint)
    print(f"FlowR2A source {devkit} | verified Stage 2 {checkpoint}", flush=True)
