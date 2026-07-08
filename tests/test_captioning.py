"""Tests for MockCaptioner: output format, determinism, edge cases."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from segrag.captioning.mock_captioner import MockCaptioner


def _make_image(path: Path, w=200, h=150, color=(100, 150, 200)) -> Path:
    img = Image.new("RGB", (w, h), color=color)
    img.save(str(path), "JPEG")
    return path


# ----- caption_image -----
def test_caption_image_returns_valid_result(tmp_path: Path):
    img = _make_image(tmp_path / "test.jpg")
    cap = MockCaptioner()
    result = cap.caption_image(str(img))
    assert result.caption
    assert len(result.tags) >= 2
    assert result.model_version == "mock-captioner-v1"


def test_caption_image_deterministic(tmp_path: Path):
    """Same image path must produce identical captions every time."""
    img = _make_image(tmp_path / "same.jpg")
    cap = MockCaptioner()
    r1 = cap.caption_image(str(img))
    r2 = cap.caption_image(str(img))
    assert r1.caption == r2.caption
    assert r1.tags == r2.tags


def test_caption_image_bad_path_does_not_raise():
    cap = MockCaptioner()
    result = cap.caption_image("/nonexistent/path.jpg")
    assert isinstance(result.caption, str)
    assert "unknown" in result.tags


# ----- caption_region -----
def test_caption_region_returns_valid_result(tmp_path: Path):
    full_img = _make_image(tmp_path / "full.jpg", w=300, h=200)
    crop_img = _make_image(tmp_path / "crop.jpg", w=60, h=40)
    cap = MockCaptioner()
    result = cap.caption_region(str(full_img), str(crop_img), [10, 20, 60, 40])
    assert result.caption
    assert len(result.tags) >= 2
    assert result.category is not None
    assert result.model_version == "mock-captioner-v1"


def test_caption_region_position_reflected(tmp_path: Path):
    """Caption should vary with bbox position — same crop, same full image, different bbox."""
    full_img = _make_image(tmp_path / "full.jpg", w=300, h=200)
    crop_img = _make_image(tmp_path / "crop.jpg", w=60, h=40)
    cap = MockCaptioner()
    # Top-left bbox
    r1 = cap.caption_region(str(full_img), str(crop_img), [10, 10, 60, 40])
    # Bottom-right bbox — same image_path and crop_path, only bbox differs
    r2 = cap.caption_region(str(full_img), str(crop_img), [230, 150, 60, 40])
    assert r1.caption != r2.caption
    # Both should contain position labels from _position_label()
    assert "top-left" in r1.caption
    assert "bottom-right" in r2.caption


def test_caption_region_deterministic(tmp_path: Path):
    """Same paths + bbox → identical result."""
    full_img = _make_image(tmp_path / "full.jpg", w=300, h=200)
    crop_img = _make_image(tmp_path / "crop.jpg", w=60, h=40)
    cap = MockCaptioner()
    r1 = cap.caption_region(str(full_img), str(crop_img), [10, 20, 60, 40])
    r2 = cap.caption_region(str(full_img), str(crop_img), [10, 20, 60, 40])
    assert r1.caption == r2.caption
    assert r1.tags == r2.tags
    assert r1.category == r2.category
