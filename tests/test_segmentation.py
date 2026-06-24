"""Tests for segmentation postprocess, mock segmenter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from segrag.segmentation.base import SegmentResult
from segrag.segmentation.mock_segmenter import MockSegmenter
from segrag.segmentation.postprocess import (
    _bbox_iou,
    postprocess_regions,
    save_crop,
    save_mask,
)


def _make_seg(bbox, area_ratio=0.1, confidence=0.9, mask=None):
    return SegmentResult(bbox=bbox, area_ratio=area_ratio, confidence=confidence, mask=mask)


def _synthetic_image(w=400, h=300) -> Image.Image:
    return Image.new("RGB", (w, h), color=(100, 150, 200))


def _synthetic_image_path(tmp_path: Path, w=400, h=300) -> Path:
    p = tmp_path / "test.jpg"
    _synthetic_image(w, h).save(str(p))
    return p


# ----- bbox IOU -----
def test_bbox_iou_identical():
    assert _bbox_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)


def test_bbox_iou_no_overlap():
    assert _bbox_iou((0, 0, 50, 50), (100, 100, 50, 50)) == pytest.approx(0.0)


def test_bbox_iou_partial():
    iou = _bbox_iou((0, 0, 100, 100), (50, 0, 100, 100))
    assert 0.0 < iou < 1.0


# ----- postprocess -----
def test_area_filter():
    regs = [
        _make_seg((0, 0, 10, 10), area_ratio=0.0001),  # too small
        _make_seg((0, 0, 100, 100), area_ratio=0.5),   # ok
        _make_seg((0, 0, 400, 300), area_ratio=0.99),  # too large
    ]
    kept = postprocess_regions(regs, min_area_ratio=0.002, max_area_ratio=0.75)
    assert len(kept) == 1
    assert kept[0].area_ratio == 0.5


def test_nms_removes_duplicates():
    regs = [
        _make_seg((0, 0, 100, 100), confidence=0.9),
        _make_seg((5, 5, 95, 95), confidence=0.8),   # heavily overlapping
    ]
    kept = postprocess_regions(regs, iou_threshold=0.5)
    assert len(kept) == 1


def test_max_regions_cap():
    regs = [_make_seg((i * 200, 0, 50, 50), area_ratio=0.05) for i in range(20)]
    kept = postprocess_regions(regs, max_regions=5)
    assert len(kept) == 5


# ----- mock segmenter -----
def test_mock_segmenter_output(tmp_path):
    img_path = _synthetic_image_path(tmp_path)
    seg = MockSegmenter(grid_rows=2, grid_cols=2)
    results = seg.segment(str(img_path))
    assert len(results) >= 3
    for r in results:
        assert len(r.bbox) == 4
        assert 0.0 < r.area_ratio <= 1.0


# ----- crop save (no OOB) -----
def test_save_crop_no_out_of_bounds(tmp_path):
    img = _synthetic_image(200, 150)
    dst = tmp_path / "crop.jpg"
    # bbox that extends close to edge
    save_crop(img, (180, 130, 30, 30), dst, padding_ratio=0.1)
    loaded = Image.open(dst)
    assert loaded.size[0] > 0 and loaded.size[1] > 0


def test_save_mask(tmp_path):
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[50:200, 100:300] = 255
    dst = tmp_path / "mask.png"
    save_mask(mask, (400, 300), (100, 50, 200, 150), dst)
    loaded = np.array(Image.open(dst))
    assert loaded.max() == 255
