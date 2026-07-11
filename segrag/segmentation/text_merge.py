"""Merge fragmented text-character regions into word-level regions.

SAM2 automatic mask generation treats each letter as a separate visual
blob.  This module groups adjacent text-character regions (identified by
their Qwen tags) into coherent words / text blocks, then re-crops and
re-describes the merged regions.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from segrag.core.ids import new_id
from segrag.core.logging import get_logger
from segrag.segmentation.postprocess import save_crop

if TYPE_CHECKING:
    from segrag.db import RegionCreate

_log = get_logger("segrag.segmentation.text_merge")

# Tags that Qwen produces for text-like regions — checked case-insensitively.
# Only unambiguous keywords are included.  "character" / "characters" are
# deliberately excluded because Qwen uses them for cartoon/animation figures.
_TEXT_TAG_KEYWORDS = frozenset({
    "text", "letter", "letters", "word",
    "alphabet", "typography", "font", "typeface", "typographic",
})

# A single uppercase letter ("A"–"Z") or digit ("0"–"9") is also treated
# as a text-region indicator when it appears in tags or object_name.


def merge_text_regions(
    region_payloads: list,
    *,
    image_path: Path,
    captioner,
    paths,
    img_w: int,
    img_h: int,
    global_caption: str = "",
) -> list:
    """Identify, group, merge, and re-describe text-character regions.

    Returns a new list of ``RegionCreate`` where individual character
    regions have been replaced by word-level merged regions.  Non-text
    regions pass through unchanged.
    """
    if captioner is None or not region_payloads:
        return region_payloads

    # ── 1. Split into text and non-text ──────────────────────────────
    text_payloads: list = []
    non_text: list = []
    for rp in region_payloads:
        if _is_text_region(rp):
            text_payloads.append(rp)
        else:
            non_text.append(rp)

    if len(text_payloads) < 2:
        return region_payloads  # nothing to merge

    _log.info(
        "text_merge.detected",
        total=len(region_payloads),
        text_regions=len(text_payloads),
    )

    # ── 2. Group into lines by vertical proximity ────────────────────
    lines = _group_into_lines(text_payloads)

    # ── 3. Within each line, group into words by horizontal gap ──────
    merged_payloads: list = []
    for line_members in lines:
        word_groups = _group_into_words(line_members)
        for group in word_groups:
            if len(group) == 1:
                merged_payloads.append(group[0])
            else:
                merged = _build_merged_region(
                    group,
                    image_path=image_path,
                    captioner=captioner,
                    paths=paths,
                    img_w=img_w,
                    img_h=img_h,
                    global_caption=global_caption,
                )
                if merged is not None:
                    merged_payloads.append(merged)
                else:
                    # Fallback: keep originals if merge fails
                    merged_payloads.extend(group)

    _log.info(
        "text_merge.result",
        before=len(region_payloads),
        after=len(non_text) + len(merged_payloads),
        text_before=len(text_payloads),
        text_after=len(merged_payloads),
    )
    return non_text + merged_payloads


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def _is_text_region(rp) -> bool:
    """Return True when the region's Qwen tags or object name indicate text.

    Detection strategy (any one suffices):
    1. Tag is an exact match for an unambiguous text keyword.
    2. Tag is a single letter or digit ("T", "m", "3", etc.).
    3. ``object_name`` from Qwen structured output contains "letter" or "text".

    Substring matching is deliberately avoided to prevent false positives
    like "character" matching "character" (cartoon character) or "caption"
    matching in non-text contexts.
    """
    tags_lower = {t.strip().lower() for t in (rp.tags or []) if t and t.strip()}

    # 1. Exact keyword match
    if tags_lower & _TEXT_TAG_KEYWORDS:
        return True

    # 2. Single-character tag — strong signal for a letter/digit region
    for tag in tags_lower:
        if len(tag) == 1 and tag.isalnum():
            return True

    # 3. object_name explicitly mentions "letter" or "text"
    attrs = getattr(rp, "visual_attributes", None) or {}
    if isinstance(attrs, dict):
        obj_name = str(attrs.get("object_name", "")).strip().lower()
        if obj_name and ("letter" in obj_name.split() or "text" in obj_name.split()):
            return True

    # 4. Caption starts with "letter" or "text" (avoid "a character in a scene")
    caption = (rp.caption or "").strip().lower()
    first_word = caption.split()[0] if caption else ""
    if first_word in ("letter", "text", "a", "the"):
        words = caption.split()
        if "letter" in words[:3] or "text" in words[:3]:
            return True

    return False


# ---------------------------------------------------------------------------
# Spatial grouping
# ---------------------------------------------------------------------------

def _region_center_y(rp) -> float:
    bbox = rp.bbox
    return bbox[1] + bbox[3] / 2.0


def _region_center_x(rp) -> float:
    bbox = rp.bbox
    return bbox[0] + bbox[2] / 2.0


def _group_into_lines(regions: list) -> list[list]:
    """Group text regions into lines by vertical alignment.

    Uses centre-to-centre y-distance.  A gap larger than 1.2× the larger
    of the two region heights indicates a line break.
    """
    if len(regions) <= 1:
        return [regions] if regions else []

    sorted_regions = sorted(regions, key=_region_center_y)
    lines: list[list] = []
    current_line = [sorted_regions[0]]
    current_heights = [sorted_regions[0].bbox[3]]

    for region in sorted_regions[1:]:
        gap = abs(_region_center_y(region) - _region_center_y(current_line[-1]))
        avg_h = sum(current_heights) / len(current_heights) if current_heights else region.bbox[3]

        # Same line when vertical gap ≤ 1.2× average char height
        if gap <= avg_h * 1.2:
            current_line.append(region)
            current_heights.append(region.bbox[3])
        else:
            lines.append(current_line)
            current_line = [region]
            current_heights = [region.bbox[3]]

    if current_line:
        lines.append(current_line)

    return lines


def _group_into_words(line_regions: list) -> list[list]:
    """Within a single line, group regions into words by horizontal proximity.

    Uses centre-to-centre distance rather than edge-to-edge gap so that
    overlapping bounding boxes (common with tightly-kerned text in SAM2)
    do not cause false word breaks.

    A centre gap larger than 2.5× the average character width indicates a
    word boundary.
    """
    if len(line_regions) <= 1:
        return [line_regions] if line_regions else []

    sorted_regions = sorted(line_regions, key=_region_center_x)
    width_values = [r.bbox[2] for r in sorted_regions]
    global_avg_w = sum(width_values) / len(width_values) if width_values else 1.0

    words: list[list] = []
    current_word = [sorted_regions[0]]
    current_widths = [sorted_regions[0].bbox[2]]

    for region in sorted_regions[1:]:
        prev_cx = _region_center_x(current_word[-1])
        curr_cx = _region_center_x(region)
        centre_gap = curr_cx - prev_cx
        avg_w = sum(current_widths) / len(current_widths) if current_widths else global_avg_w

        # Word boundary: centre gap > 2.5× average char width of current word,
        # and also > 2× the global average (safety floor for very narrow words).
        threshold = max(avg_w * 2.5, global_avg_w * 2.0)
        if centre_gap <= threshold:
            current_word.append(region)
            current_widths.append(region.bbox[2])
        else:
            words.append(current_word)
            current_word = [region]
            current_widths = [region.bbox[2]]

    if current_word:
        words.append(current_word)

    return words


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def _build_merged_region(
    group: list,
    *,
    image_path: Path,
    captioner,
    paths,
    img_w: int,
    img_h: int,
    global_caption: str = "",
):
    """Crop, caption, and create a single RegionCreate from a group of text regions."""
    from PIL import Image as PILImage
    from segrag.db import RegionCreate

    # Merge bounding boxes: union of all member bboxes
    x0 = min(r.bbox[0] for r in group)
    y0 = min(r.bbox[1] for r in group)
    x1 = max(r.bbox[0] + r.bbox[2] for r in group)
    y1 = max(r.bbox[1] + r.bbox[3] for r in group)
    merged_bbox = (x0, y0, x1 - x0, y1 - y0)

    # Create new region
    region_id = new_id("region")
    crop_path = paths.crop_path(region_id)

    try:
        with PILImage.open(image_path) as pil:
            pil = pil.convert("RGB")
            save_crop(pil, merged_bbox, crop_path, padding_ratio=0.04)
    except Exception as exc:
        _log.warning("text_merge.crop_failed", error=str(exc))
        return None

    # Caption the merged region
    caption = None
    tags: list[str] = []
    category = None
    attributes: dict = {}
    model_version = None
    area_ratio = (merged_bbox[2] * merged_bbox[3]) / (img_w * img_h)

    try:
        result = captioner.caption_region(
            str(image_path),
            str(crop_path),
            list(merged_bbox),
            position=_bbox_position_impl(merged_bbox, img_w, img_h),
            global_caption=global_caption,
        )
        caption = result.caption
        tags = list(result.tags or [])
        category = result.category
        attributes = dict(result.attributes or {})
        model_version = result.model_version
    except Exception as exc:
        _log.warning("text_merge.recaption_failed", region_id=region_id, error=str(exc))
        # Fallback caption: join original captions
        parts = [r.caption for r in group if r.caption]
        caption = " / ".join(parts) if parts else None
        tags = list({t for r in group for t in (r.tags or [])})
        # Ensure "text" tag is present
        if "text" not in {t.lower() for t in tags}:
            tags.append("text")

    return RegionCreate(
        region_id=region_id,
        image_id=group[0].image_id,
        mask_path=None,
        crop_path=str(crop_path),
        bbox=list(merged_bbox),
        area_ratio=float(area_ratio),
        confidence=None,
        category=category or "text",
        caption=caption or "text region",
        tags=tags,
        visual_attributes=attributes,
        position=_bbox_position_impl(merged_bbox, img_w, img_h),
        model_version=model_version,
    )


def _bbox_position_impl(bbox, img_w: int, img_h: int) -> str:
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    horiz = "left" if cx < img_w / 3 else "right" if cx > img_w * 2 / 3 else "center"
    vert = "top" if cy < img_h / 3 else "bottom" if cy > img_h * 2 / 3 else "middle"
    if horiz == "center" and vert == "middle":
        return "center"
    return f"{vert}-{horiz}" if horiz != "center" else vert
