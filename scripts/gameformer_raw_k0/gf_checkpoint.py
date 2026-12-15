"""Download the pinned E20 state dict once, with an offline file option."""
import hashlib
import os
from http.client import HTTPException
from pathlib import Path
import tempfile
import urllib.request

FILENAME = "model_epoch_20_valADE_1.4867.pth"
SIZE = 40059728
BLOB = "244ee76065745fc475317f0e56dc20e562da7b4e"
REPO = "ztony0712/GameFormer-Planner-Reproduction"
REVISION = "459ceb3f95df945da496be4618982486cd3a42b0"
REMOTE = f"{REVISION}/training_log/model/{FILENAME}"
URL = f"https://raw.githubusercontent.com/{REPO}/{REMOTE}"


def verified_bytes(path):
    """Verify the actual bytes passed to PyTorch, including inside Ray workers."""
    path = Path(path)
    if path.stat().st_size != SIZE:
        raise ValueError(f"{path}: expected {SIZE} bytes for the E20 checkpoint")
    data = path.read_bytes()
    digest = hashlib.sha1(f"blob {len(data)}\0".encode("ascii"))
    digest.update(data)
    if digest.hexdigest() != BLOB:
        raise ValueError(f"{path}: unexpected Git blob {digest.hexdigest()}, expected {BLOB}")
    return data


def ensure_checkpoint(path, download=True):
    """Never replace an existing checkpoint, even after a failed check."""
    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing --checkpoint file: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        errors = []
        for url in (URL, f"https://github.com/{REPO}/raw/{REMOTE}"):
            try:
                print(f"Fetching {url}", flush=True)
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    part = Path(tmp) / FILENAME
                    with urllib.request.urlopen(url, timeout=90) as response, part.open("wb") as out:
                        while True:
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            out.write(block)
                            if out.tell() > SIZE:
                                raise ValueError("Oversized checkpoint response")
                    verified_bytes(part)
                    # A concurrent launcher might have published the same file.
                    try:
                        os.link(part, path)
                    except FileExistsError:
                        pass
                break
            except (OSError, ValueError, HTTPException) as exc:
                errors.append(f"{url}: {exc}")
        else:
            raise RuntimeError("\n".join(errors) +
                               f"\nDownload {URL} separately and pass --checkpoint /path/to/{FILENAME}.")
    return hashlib.sha256(verified_bytes(path)).hexdigest()
