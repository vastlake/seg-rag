"""Image preprocessing utilities: hash, EXIF orientation fix, thumbnail.

These are pure functions; they touch only the filesystem and PIL/numpy.
The high-level ``process_image`` orchestrator lives in ``pipeline.py``.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from segrag.core.exceptions import IngestionError

THUMBNAIL_MAX_SIDE = 512
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def file_hash(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """SHA-256 hex digest of file contents (used for dedup)."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def detect_extension(path: str | Path) -> str:
    """Return a normalized lowercase extension (without leading dot).

    Falls back to ``jpg`` if the file's extension is missing or unsupported.
    """
    suffix = Path(path).suffix.lower()
    if suffix in SUPPORTED_EXTENSIONS:
        return suffix.lstrip(".")
    return "jpg"


def open_image_oriented(path: str | Path) -> Image.Image:
    """Open an image and apply EXIF orientation so downstream sizes are correct."""
    try:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)
        return img
    except Exception as e:
        raise IngestionError(f"failed to open image {path}: {e}") from e


def save_original(src: str | Path, dst: str | Path) -> Path:
    """Copy the original file (without re-encoding) to ``dst``.

    Re-encoding would change hashes and lose EXIF data; copy preserves both.
    """
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_p, dst_p)
    return dst_p


def make_thumbnail(
    image: Image.Image,
    dst: str | Path,
    *,
    max_side: int = THUMBNAIL_MAX_SIDE,
) -> Path:
    """Save a JPEG thumbnail at ``dst`` keeping aspect ratio."""
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    thumb = image.copy()
    thumb.thumbnail((max_side, max_side))
    if thumb.mode != "RGB":
        thumb = thumb.convert("RGB")
    thumb.save(dst_p, "JPEG", quality=85, optimize=True)
    return dst_p
