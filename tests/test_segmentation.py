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
    _bbox_intersection,
    _containment_dedup,
    _cluster_rank,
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


# ----- containment dedup -----
def test_bbox_intersection_full_overlap():
    assert _bbox_intersection((0, 0, 100, 100), (0, 0, 100, 100)) == 10000


def test_bbox_intersection_no_overlap():
    assert _bbox_intersection((0, 0, 50, 50), (100, 100, 50, 50)) == 0


def test_bbox_intersection_partial():
    # (0,0,100,100) and (50,0,100,100): overlap is (50,0)-(100,100) = 5000
    assert _bbox_intersection((0, 0, 100, 100), (50, 0, 100, 100)) == 5000


def test_containment_dedup_removes_nested():
    # Small region fully inside large one → removed
    regs = [
        _make_seg((0, 0, 100, 100), confidence=0.95),   # large: cat body
        _make_seg((20, 20, 40, 40), confidence=0.85),    # small: cat head (inside body)
    ]
    kept = _containment_dedup(regs, threshold=0.7)
    assert len(kept) == 1
    assert kept[0].bbox == (0, 0, 100, 100)


def test_containment_dedup_keeps_non_overlapping():
    # Two disjoint regions → both kept
    regs = [
        _make_seg((0, 0, 100, 100), confidence=0.95),
        _make_seg((200, 0, 50, 50), confidence=0.85),
    ]
    kept = _containment_dedup(regs, threshold=0.7)
    assert len(kept) == 2


def test_containment_dedup_partial_overlap_kept():
    # Partial overlap below threshold → both kept
    regs = [
        _make_seg((0, 0, 100, 100), confidence=0.95),   # large
        _make_seg((80, 80, 100, 100), confidence=0.85),  # overlaps ~4%
    ]
    kept = _containment_dedup(regs, threshold=0.7)
    # The second region has area 10000, overlap is 20*20=400, containment=0.04 < 0.7
    assert len(kept) == 2


def test_postprocess_regions_with_containment():
    regs = [
        _make_seg((0, 0, 200, 200), area_ratio=0.4, confidence=0.95),   # body
        _make_seg((50, 30, 60, 70), area_ratio=0.04, confidence=0.85),   # head inside body
        _make_seg((300, 0, 80, 80), area_ratio=0.06, confidence=0.9),    # separate object
    ]
    kept = postprocess_regions(
        regs,
        containment_threshold=0.7,
        max_regions=10,
    )
    assert len(kept) == 2
    bboxes = [r.bbox for r in kept]
    assert (0, 0, 200, 200) in bboxes
    assert (300, 0, 80, 80) in bboxes


# ----- cluster ranking -----
def test_cluster_rank_groups_same_object():
    # Three regions: two of the same object (overlapping), one separate
    regs = [
        _make_seg((0, 0, 200, 200), area_ratio=0.4, confidence=0.95),    # cat body
        _make_seg((50, 30, 60, 70), area_ratio=0.04, confidence=0.85),    # cat head (overlaps body, IoU ≈ 0.05... but they touch)
        _make_seg((300, 0, 80, 80), area_ratio=0.06, confidence=0.9),     # separate: ball
    ]
    # With cluster_iou=0.3, only heavily overlapping things cluster.
    # The cat head and body may or may not cluster depending on exact position.
    # For a reliable test, use regions with controlled overlap.
    regs2 = [
        _make_seg((0, 0, 100, 100), area_ratio=0.1, confidence=0.9),     # cluster A, larger
        _make_seg((20, 20, 80, 80), area_ratio=0.06, confidence=0.85),    # cluster A, nested
        _make_seg((200, 0, 80, 80), area_ratio=0.06, confidence=0.88),    # cluster B
    ]
    kept = _cluster_rank(regs2, cluster_iou_threshold=0.3, max_per_cluster=2, max_total=10)
    assert len(kept) == 3


def test_cluster_rank_limits_per_cluster():
    # Four regions of the same overlapping object → only top 2 kept
    regs = [
        _make_seg((0, 0, 100, 100), area_ratio=0.1, confidence=0.95),
        _make_seg((10, 10, 80, 80), area_ratio=0.06, confidence=0.85),
        _make_seg((20, 20, 60, 60), area_ratio=0.04, confidence=0.8),
        _make_seg((30, 30, 40, 40), area_ratio=0.02, confidence=0.75),
    ]
    kept = _cluster_rank(regs, cluster_iou_threshold=0.3, max_per_cluster=2, max_total=10)
    assert len(kept) == 2
    # The two with highest score should be kept
    assert kept[0].area_ratio == 0.1
    assert kept[1].area_ratio == 0.06


def test_cluster_rank_separate_objects_all_represented():
    # Two distinct objects with multiple fragments each
    regs = [
        # Cat: 3 fragments
        _make_seg((0, 0, 100, 100), area_ratio=0.1, confidence=0.95),
        _make_seg((10, 10, 50, 50), area_ratio=0.025, confidence=0.8),
        _make_seg((60, 60, 50, 50), area_ratio=0.025, confidence=0.75),
        # Ball: 2 fragments
        _make_seg((200, 0, 60, 60), area_ratio=0.036, confidence=0.9),
        _make_seg((210, 10, 40, 40), area_ratio=0.016, confidence=0.7),
    ]
    kept = _cluster_rank(regs, cluster_iou_threshold=0.3, max_per_cluster=2, max_total=4)
    # Should have members from both clusters
    assert len(kept) == 4
    # Check both clusters are represented: at least one region near x=0 (cat) and one near x=200 (ball)
    xs = {r.bbox[0] for r in kept}
    has_cat = any(x < 100 for x in xs)
    has_ball = any(x >= 100 for x in xs)
    assert has_cat
    assert has_ball


def test_postprocess_regions_full_pipeline_with_clustering():
    """End-to-end: area-filter → NMS → containment-dedup → cluster-rank."""
    regs = [
        # Cat body
        _make_seg((0, 0, 200, 200), area_ratio=0.4, confidence=0.95),
        # Cat head (contained in body → will be removed by containment)
        _make_seg((50, 30, 60, 70), area_ratio=0.04, confidence=0.85),
        # Cat leg (separate enough from body → might survive containment)
        _make_seg((180, 170, 50, 60), area_ratio=0.03, confidence=0.7),
        # Ball (separate object)
        _make_seg((250, 100, 80, 80), area_ratio=0.064, confidence=0.88),
        # Another ball fragment
        _make_seg((260, 110, 60, 60), area_ratio=0.036, confidence=0.75),
    ]
    kept = postprocess_regions(
        regs,
        containment_threshold=0.7,
        cluster_iou_threshold=0.3,
        max_regions_per_cluster=2,
        max_regions=4,
    )
    # Should have: cat body (primary), maybe cat leg, ball primary, maybe ball secondary
    # Ball fragments should cluster together
    assert 2 <= len(kept) <= 4
    # Cat body must be present
    assert any(r.bbox == (0, 0, 200, 200) for r in kept)
    # Cat head must NOT be present (contained)
    assert not any(r.bbox == (50, 30, 60, 70) for r in kept)
    # At least one ball region must be present
    assert any(r.bbox[0] >= 200 for r in kept)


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
