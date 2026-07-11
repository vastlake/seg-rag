"""Mask and crop post-processing: filter, NMS, containment dedup, cluster ranking."""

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
    containment_threshold: float = 0.0,
    cluster_iou_threshold: float = 0.0,
    max_regions_per_cluster: int = 0,
) -> list[SegmentResult]:
    """Filter, deduplicate, and rank regions.

    Pipeline: area-filter → NMS → containment-dedup → cluster-rank.
    ``containment_threshold``, ``cluster_iou_threshold``, and
    ``max_regions_per_cluster`` default to 0 (disabled) for backward
    compatibility.
    """
    # 1. Area filter
    filtered = [
        r for r in regions
        if min_area_ratio <= r.area_ratio <= max_area_ratio
    ]
    if not filtered:
        return []

    # 2. Sort by confidence desc (None → 0)
    filtered.sort(key=lambda r: r.confidence if r.confidence is not None else 0.0, reverse=True)

    # 3. NMS
    kept = _nms(filtered, iou_threshold=iou_threshold)
    if not kept:
        return []

    # 4. Containment dedup (disabled when threshold <= 0)
    if containment_threshold > 0:
        kept = _containment_dedup(kept, containment_threshold)

    # 5. Cluster-aware ranking (disabled when cluster_iou_threshold <= 0 or max_per_cluster <= 0)
    if cluster_iou_threshold > 0 and max_regions_per_cluster > 0:
        kept = _cluster_rank(kept, cluster_iou_threshold, max_regions_per_cluster, max_regions)
    else:
        kept = kept[:max_regions]

    return kept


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


def _bbox_intersection(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> int:
    """Intersection area of two bounding boxes (px²)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(ax, bx)
    iy = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    if ix2 <= ix or iy2 <= iy:
        return 0
    return (ix2 - ix) * (iy2 - iy)


def _containment_dedup(
    regions: list[SegmentResult],
    threshold: float,
) -> list[SegmentResult]:
    """Remove regions that are mostly contained in a larger kept region.

    Regions are processed largest-first. A candidate is dropped when more
    than ``threshold`` of its bbox area overlaps with any already-kept region.
    """
    # Sort by bbox area descending so larger regions are kept first.
    sorted_regions = sorted(regions, key=lambda r: r.bbox[2] * r.bbox[3], reverse=True)
    kept: list[SegmentResult] = []
    for candidate in sorted_regions:
        c_area = candidate.bbox[2] * candidate.bbox[3]
        if c_area <= 0:
            kept.append(candidate)
            continue
        suppressed = False
        for existing in kept:
            inter = _bbox_intersection(candidate.bbox, existing.bbox)
            if inter / c_area > threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    # Restore original confidence-based ordering.
    kept.sort(key=lambda r: r.confidence if r.confidence is not None else 0.0, reverse=True)
    return kept


def _cluster_rank(
    regions: list[SegmentResult],
    cluster_iou_threshold: float,
    max_per_cluster: int,
    max_total: int,
) -> list[SegmentResult]:
    """Cluster regions by IoU overlap, then rank within each cluster.

    1. Group regions into semantic clusters (IoU > cluster_iou_threshold).
    2. Within each cluster, rank by ``confidence × area_ratio`` and keep
       at most ``max_per_cluster``.
    3. Combine results and keep the top ``max_total`` overall.

    This prevents a single large object from consuming all region slots.
    """
    n = len(regions)
    if n <= 1:
        return regions[:max_total]

    # --- Union-find clustering ---
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if _bbox_iou(regions[i].bbox, regions[j].bbox) > cluster_iou_threshold:
                _union(i, j)

    # Collect cluster membership.
    cluster_map: dict[int, list[int]] = {}
    for i in range(n):
        root = _find(i)
        cluster_map.setdefault(root, []).append(i)

    # --- Per-cluster ranking ---
    def _score(region: SegmentResult) -> float:
        conf = region.confidence if region.confidence is not None else 0.0
        return conf * max(0.0, region.area_ratio)

    selected: list[SegmentResult] = []
    for indices in cluster_map.values():
        members = [regions[i] for i in indices]
        members.sort(key=_score, reverse=True)
        selected.extend(members[:max_per_cluster])

    # --- Final global ranking ---
    selected.sort(key=_score, reverse=True)
    return selected[:max_total]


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
