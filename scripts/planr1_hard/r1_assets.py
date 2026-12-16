"""Find or fetch the official pre-training-only Plan-R1 weights. Standard library only."""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
SERVER_ROOT = Path("/home/data/wyk")
FILENAME = "pre-training.ckpt"
DRIVE_ID = "10ceLBFefi5C-2h11Fh0_imZ4Yw6zzpyR"
URL = f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t"
VIEW_URL = f"https://drive.google.com/file/d/{DRIVE_ID}/view"
# Size and digest from Google Drive metadata for the authors' pre-training.ckpt.
SIZE = 81_310_520
SHA256 = "f946db64de9bd1a71d5b0f5d304b5d5bf5f9551aab8f0b35d9eae7d8d651dd1e"
BLOCK = 1024 * 1024


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(path: Path) -> Path:
    """Validate without unpickling any checkpoint data."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    size = path.stat().st_size
    if size != SIZE:
        raise ValueError(f"{path}: expected {SIZE} bytes for {FILENAME}, found {size}")
    digest = sha(path)
    if digest != SHA256:
        raise ValueError(f"{path}: expected SHA256 {SHA256}, found {digest}")
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if not any(n.endswith("/data.pkl") for n in names) or not any("/data/" in n for n in names):
                raise ValueError(f"{path}: missing PyTorch ZIP records")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{path}: invalid PyTorch ZIP") from exc
    return path.resolve(strict=True)


def _download(target: Path) -> Path:
    print(f"Fetching official Plan-R1 {FILENAME} ({SIZE:,} bytes)", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".planr1-") as tmp:
        part = Path(tmp) / FILENAME
        with urllib.request.urlopen(URL, timeout=60) as response, part.open("xb") as out:
            for block in iter(lambda: response.read(BLOCK), b""):
                if out.tell() + len(block) > SIZE:
                    raise ValueError("Google Drive returned more bytes than expected")
                out.write(block)
        _verify(part)
        try:
            os.link(part, target)  # Atomic publication, even if a second launcher races us.
        except FileExistsError:
            pass
    return _verify(target)


def find_checkpoint(root: Path, supplied: Optional[Path] = None) -> Path:
    """An explicit path is authoritative. Never overwrite or silently replace local files."""
    target = REPO / "checkpoints" / FILENAME
    if supplied is not None:
        return _verify(Path(supplied).expanduser())
    paths = [target]
    for base in (REPO.parent, Path(root).expanduser(), SERVER_ROOT):
        paths.extend((base / FILENAME, base / "Plan-R1" / "ckpts" / FILENAME))
    for path in dict.fromkeys(paths):
        if path.exists() or path.is_symlink():
            return _verify(path)

    help_text = (f"Offline setup: download {VIEW_URL} on a connected machine and copy it to "
                 f"{target}, or pass --checkpoint /path/to/{FILENAME}.")
    if os.getenv("PLANR1_OFFLINE") == "1":
        raise FileNotFoundError(f"PLANR1_OFFLINE=1 and {FILENAME} is missing. {help_text}")
    try:
        return _download(target)
    except (OSError, ValueError, HTTPException) as exc:
        raise RuntimeError(f"Plan-R1 checkpoint download failed: {exc}\n{help_text}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SERVER_ROOT, help="Additional server data root")
    parser.add_argument("--checkpoint", type=Path, help="Verify only this local file")
    parser.add_argument("--offline", action="store_true", help="Do not attempt a network request")
    args = parser.parse_args()
    if args.offline:
        os.environ["PLANR1_OFFLINE"] = "1"
    try:
        path = find_checkpoint(args.root, args.checkpoint)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"VERIFIED {path}\nSHA256 {SHA256}")


if __name__ == "__main__":
    main()
