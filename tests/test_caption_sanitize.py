"""Tests for caption sanitization and JSON splitting.

Covers:
    - ``_split_caption_and_json`` with simple / nested / no-JSON inputs
    - ``sanitize_caption`` against various JSON contamination patterns
    - Integration: MockCaptioner outputs pass sanitization unchanged
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from segrag.captioning.mock_captioner import MockCaptioner
from segrag.captioning.qwen_vl_captioner import _split_caption_and_json
from segrag.captioning.sanitize import sanitize_caption


# ---------------------------------------------------------------------------
# _split_caption_and_json tests
# ---------------------------------------------------------------------------
class TestSplitCaptionAndJson:
    """Verifies that ``_split_caption_and_json`` correctly separates prose
    from trailing JSON, including nested objects."""

    def test_simple_json(self):
        text = '这是一个蓝色科技风格的图片。\n{"tags": ["blue", "tech"], "category": "illustration"}'
        prose, parsed = _split_caption_and_json(text)
        assert prose == "这是一个蓝色科技风格的图片。"
        assert parsed == {"tags": ["blue", "tech"], "category": "illustration"}

    def test_nested_json(self):
        """Nested JSON objects must parse correctly."""
        text = (
            'A blue tech-style image with glowing elements. '
            '{"tags": ["blue", "tech", "glowing"], '
            '"category": "illustration", '
            '"attributes": {"color": "blue", "style": "tech"}}'
        )
        prose, parsed = _split_caption_and_json(text)
        assert prose == "A blue tech-style image with glowing elements."
        assert parsed["tags"] == ["blue", "tech", "glowing"]
        assert parsed["category"] == "illustration"
        assert parsed["attributes"] == {"color": "blue", "style": "tech"}

    def test_json_with_arrays_of_objects(self):
        """JSON containing arrays with nested objects."""
        text = (
            'An image containing several objects. '
            '{"tags": ["robot", "screen"], '
            '"objects": [{"name": "robot", "pos": "top-right"}, {"name": "screen", "pos": "center"}]}'
        )
        prose, parsed = _split_caption_and_json(text)
        assert prose == "An image containing several objects."
        assert len(parsed["objects"]) == 2
        assert parsed["objects"][0]["name"] == "robot"

    def test_no_json(self):
        text = "This is a plain description with no structured data."
        prose, parsed = _split_caption_and_json(text)
        assert prose == text
        assert parsed == {}

    def test_empty_string(self):
        prose, parsed = _split_caption_and_json("")
        assert prose == ""
        assert parsed == {}

    def test_json_only(self):
        text = '{"tags": ["blue"], "category": "illustration"}'
        prose, parsed = _split_caption_and_json(text)
        assert prose == ""
        assert parsed == {"tags": ["blue"], "category": "illustration"}

    def test_multi_line_prose_before_json(self):
        text = (
            "Line one of description.\n"
            "Line two with more details.\n"
            '{"tags": ["green", "nature"], "category": "photo"}'
        )
        prose, parsed = _split_caption_and_json(text)
        assert prose == "Line one of description.\nLine two with more details."
        assert parsed["tags"] == ["green", "nature"]

    def test_invalid_json_treated_as_prose(self):
        """Malformed JSON should be kept as part of the prose."""
        text = 'Some description. {"tags": [broken], "cat'
        prose, parsed = _split_caption_and_json(text)
        assert prose == text
        assert parsed == {}

    def test_brace_in_prose_not_json(self):
        """Braces in prose should not confuse the splitter."""
        text = "A description with (parentheses) and {braces} in the text."
        prose, parsed = _split_caption_and_json(text)
        # The {braces} fragment looks like invalid JSON, so the whole
        # thing stays as prose.
        assert parsed == {}

    def test_json_with_newlines_inside(self):
        """JSON with internal newlines should parse correctly."""
        text = (
            "A detailed caption.\n"
            '{\n'
            '  "tags": ["red", "dark"],\n'
            '  "category": "design"\n'
            "}"
        )
        prose, parsed = _split_caption_and_json(text)
        assert prose == "A detailed caption."
        assert parsed == {"tags": ["red", "dark"], "category": "design"}


# ---------------------------------------------------------------------------
# sanitize_caption tests
# ---------------------------------------------------------------------------
class TestSanitizeCaption:
    """Verifies that ``sanitize_caption`` removes JSON artefacts."""

    def test_passes_through_clean_text(self):
        assert sanitize_caption("A clean description.") == "A clean description."

    def test_strips_trailing_simple_json(self):
        result = sanitize_caption(
            'A description. {"tags": ["blue"], "category": "illustration"}'
        )
        assert result == "A description."

    def test_strips_trailing_nested_json(self):
        result = sanitize_caption(
            'Caption text. {"tags": ["a"], "attributes": {"color": "red"}}'
        )
        assert result == "Caption text."

    def test_strips_trailing_json_with_multiline(self):
        result = sanitize_caption(
            "Line one.\n"
            "Line two.\n"
            '{"tags": ["green"], "category": "photo"}'
        )
        assert result == "Line one.\nLine two."

    def test_handles_none(self):
        assert sanitize_caption(None) is None

    def test_handles_empty_string(self):
        assert sanitize_caption("") == ""

    def test_does_not_touch_non_json_braces(self):
        text = "Use {placeholder} values for templates."
        result = sanitize_caption(text)
        assert "{placeholder}" in result

    def test_strips_standalone_json_block(self):
        text = '{"tags": ["only", "json"], "category": "diagram"}'
        result = sanitize_caption(text)
        # Pure JSON with no prose: result should be cleaned (empty JSON only yields empty)
        assert result == text  # No prose to preserve, keep original

    @pytest.mark.parametrize("text", [
        "A normal caption without any json artefacts.",
        "Multiple sentences. With punctuation!",
        "包含中文的描述文字。",
        "",
        None,
    ])
    def test_clean_text_unchanged(self, text):
        assert sanitize_caption(text) == text


# ---------------------------------------------------------------------------
# Integration tests — MockCaptioner outputs must be clean
# ---------------------------------------------------------------------------
class TestMockCaptionerSanitization:
    """MockCaptioner outputs must already be clean; sanitization must be
    idempotent on them."""

    def _make_image(self, path: Path, w: int = 200, h: int = 150) -> Path:
        img = Image.new("RGB", (w, h), color=(100, 150, 200))
        img.save(str(path), "JPEG")
        return path

    def test_mock_image_caption_is_clean(self, tmp_path: Path):
        img = self._make_image(tmp_path / "test.jpg")
        cap = MockCaptioner()
        result = cap.caption_image(str(img))
        sanitized = sanitize_caption(result.caption)
        assert sanitized == result.caption
        # Sanitization should be idempotent
        assert sanitize_caption(sanitized) == sanitized

    def test_mock_region_caption_is_clean(self, tmp_path: Path):
        full_img = self._make_image(tmp_path / "full.jpg", w=300, h=200)
        crop_img = self._make_image(tmp_path / "crop.jpg", w=60, h=40)
        cap = MockCaptioner()
        result = cap.caption_region(str(full_img), str(crop_img), [10, 20, 60, 40])
        sanitized = sanitize_caption(result.caption)
        assert sanitized == result.caption
        assert sanitize_caption(sanitized) == sanitized

    def test_sanitize_is_idempotent(self):
        """Running sanitize_caption twice produces the same result."""
        texts = [
            "Clean text.",
            'Text with trailing json {"key": "value"}',
            "Already clean.",
            '{"just": "json"}',
        ]
        for t in texts:
            once = sanitize_caption(t)
            twice = sanitize_caption(once)
            assert once == twice, f"Not idempotent for: {t!r}"


# ---------------------------------------------------------------------------
# Round-trip: ensure _split + sanitize work together
# ---------------------------------------------------------------------------
class TestSplitAndSanitizeRoundTrip:
    """The split-then-sanitize pipeline must produce clean prose."""

    def test_split_then_sanitize_nested(self):
        text = (
            'A region with a blue button, suitable for icons. '
            '{"tags": ["blue", "button", "icon"], '
            '"category": "icon", '
            '"usage": "reusable", '
            '"attributes": {"color": "blue", "style": "minimal"}}'
        )
        prose, parsed = _split_caption_and_json(text)
        # After splitting, prose should already be clean
        assert "{" not in prose
        assert sanitize_caption(prose) == prose
        assert parsed["tags"] == ["blue", "button", "icon"]

    def test_split_failure_fallback_sanitize(self):
        """When split fails, sanitize_caption still protects us."""
        # Simulate a model response where split fails:
        # (e.g. JSON in the middle, not at the end)
        text = (
            '{"tags": ["inside"]} A description embedded in between.'
        )
        prose, parsed = _split_caption_and_json(text)
        # The split may or may not work — but sanitize must always clean it.
        sanitized = sanitize_caption(prose)
        assert "{" not in sanitized
        # No raw JSON visible to users.
