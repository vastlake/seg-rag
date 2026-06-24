"""Mask and crop post-processing: filter, NMS, crop extraction, mask save."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from segrag.segmentation.base import SegmentResult


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def postprocess_regions(
    regions: list[SegmentResult],
    *,
    min_area_ratio: float = 0.002,
    max_area_ratio: float = 0.75,
    iou_threshold: float = 0.8,
    max_regions: int = 30,
) -> list[SegmentResult]:
    """Filter and deduplicate regions."""
    # Area filter
    filtered = [
        r for r in regions
        if min_area_ratio <= r.area_ratio <= max_area_ratio
    ]
    # Sort by confidence desc (None → 0)
    filtered.sort(key=lambda r: r.confidence if r.confidence is not None else 0.0, reverse=True)
    # NMS
    kept = _nms(filtered, iou_threshold=iou_threshold)
    return kept[:max_regions]


def _nms(regions: list[SegmentResult], *, iou_threshold: float) -> list[SegmentResult]:
    kept: list[SegmentResult] = []
    for candidate in regions:
        suppressed = False
        for existing in kept:
            if _bbox_iou(candidate.bbox, existing.bbox) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    return kept


def _bbox_iou(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(ax, bx)
    iy = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    inter = max(0, ix2 - ix) * max(0, iy2 - iy)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Crop saving
# ---------------------------------------------------------------------------
def save_crop(
    pil: Image.Image,
    bbox: tuple[int, int, int, int],
    dst: Path,
    *,
    padding_ratio: float = 0.08,
) -> Path:
    """Crop a region from pil (with padding) and save as JPEG."""
    W, H = pil.size
    x, y, w, h = bbox
    pad_x = int(w * padding_ratio)
    pad_y = int(h * padding_ratio)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(W, x + w + pad_x)
    y1 = min(H, y + h + pad_y)
    crop = pil.crop((x0, y0, x1, y1))
    if crop.mode != "RGB":
        crop = crop.convert("RGB")
    dst.parent.mkdir(parents=True, exist_ok=True)
    crop.save(str(dst), "JPEG", quality=90)
    return dst


# ---------------------------------------------------------------------------
# Mask saving
# ---------------------------------------------------------------------------
def save_mask(
    mask: np.ndarray,
    image_size: tuple[int, int],
    bbox: tuple[int, int, int, int],
    dst: Path,
) -> Path:
    """Save a full-image mask as a grayscale PNG."""
    W, H = image_size
    if mask.shape == (H, W):
        full = mask
    else:
        # Resize mask to full image size if needed
        from PIL import Image as PILImage
        m = PILImage.fromarray(mask).resize((W, H), PILImage.NEAREST)
        full = np.array(m)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(full).save(str(dst))
    return dst
