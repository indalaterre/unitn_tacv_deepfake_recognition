"""Checkpoint persistence and SHA-256 verification metadata."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def save_checkpoint(checkpoint, path):
    """Save a checkpoint and a sha256sum-compatible sidecar, returning the digest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            torch.save(checkpoint, temporary)
        digest = hashlib.sha256()
        with temporary_path.open("rb") as saved:
            for chunk in iter(lambda: saved.read(1024 * 1024), b""):
                digest.update(chunk)
        checksum = digest.hexdigest()
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    checksum_path = path.with_name(path.name + ".sha256")
    checksum_path.write_text(f"{checksum}  {path.name}\n", encoding="utf-8")
    return checksum
