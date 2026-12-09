"""Zero-dependency atomic file I/O, advisory locking, hashing, and PNG validation.

Leaf utility module shared across project ledger, memory compilers, safety guards,
MCP server, and CAD/mesh exporters without introducing circular imports or heavy
native dependencies.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def flock_directory(directory: Path) -> Iterator[None]:
    """Acquire an exclusive advisory ``fcntl.flock`` lock on a directory fd."""
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write raw bytes via sibling temporary file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def append_jsonl_flocked(path: Path, json_line: str) -> None:
    """Append one JSON line serialized with exclusive ``fcntl.flock`` + fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            fh.write(json_line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def sha256_bytes(data: bytes) -> str:
    """Return lowercase 64-char SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return lowercase 64-char SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def validate_png_bytes(data: bytes) -> tuple[int, int]:
    """Verify ``data`` is a genuinely decodable, non-empty PNG via Pillow.

    Imports Pillow lazily so callers of ``io_atomic`` do not pay native imaging
    startup overhead unless PNG verification is invoked. Returns ``(width, height)``
    or raises ``ValueError`` on invalid/corrupt payloads.
    """
    if not data:
        raise ValueError("Empty PNG payload")
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format != "PNG":
                raise ValueError(f"Expected PNG image, got {img.format!r}")
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("PNG image has non-positive dimensions")
            img.verify()
        # Re-open and decode pixel data to catch truncated IDAT streams
        with Image.open(io.BytesIO(data)) as img_load:
            img_load.load()
        return int(width), int(height)
    except (
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        ValueError,
        SyntaxError,
    ) as exc:
        raise ValueError(f"Corrupt or non-PNG payload: {exc}") from None


__all__ = [
    "append_jsonl_flocked",
    "atomic_write_bytes",
    "atomic_write_text",
    "flock_directory",
    "sha256_bytes",
    "sha256_file",
    "validate_png_bytes",
]
