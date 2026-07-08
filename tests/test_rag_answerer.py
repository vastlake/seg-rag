"""Tests for MockAnswerer: answer format, citations, edge cases."""

from __future__ import annotations

from segrag.rag.base import AnswerResult, Citation, EvidenceItem
from segrag.rag.mock_answerer import MockAnswerer


def _make_evidence(
    image_id: str = "img_001",
    region_id: str = "reg_001",
    caption: str = "a blue icon region",
    tags: list[str] | None = None,
    bbox: list[int] | None = None,
    score: float = 0.85,
) -> EvidenceItem:
    return EvidenceItem(
        image_id=image_id,
        region_id=region_id,
        caption=caption,
        tags=tags or ["blue", "icon"],
        bbox=bbox or [10, 20, 60, 40],
        score=score,
        source="test",
    )


# ----- Basic answer -----
def test_answer_with_evidence():
    answerer = MockAnswerer()
    evidence = [_make_evidence("img_1", "reg_1", "a red button")]
    result = answerer.answer("what is this?", evidence)
    assert isinstance(result, AnswerResult)
    assert len(result.answer) > 0
    assert result.model_version == "mock-answerer-v1"


def test_answer_empty_evidence():
    """No evidence → must clearly state insufficient evidence."""
    answerer = MockAnswerer()
    result = answerer.answer("any question?", [])
    assert "证据不足" in result.answer or "Insufficient" in result.answer
    assert result.citations == []


# ----- Citations -----
def test_answer_includes_citations():
    answerer = MockAnswerer()
    evidence = [
        _make_evidence("img_1", "reg_1", "caption A"),
        _make_evidence("img_2", "reg_2", "caption B"),
    ]
    result = answerer.answer("test?", evidence)
    assert len(result.citations) == 2


def test_citation_fields_complete():
    answerer = MockAnswerer()
    evidence = [_make_evidence("img_x", "reg_x", "test caption", ["tag1"], [5, 10, 50, 30])]
    result = answerer.answer("q?", evidence)
    c = result.citations[0]
    assert c.image_id == "img_x"
    assert c.region_id == "reg_x"
    assert c.bbox == [5, 10, 50, 30]
    assert c.caption == "test caption"
    assert len(c.reason) > 0
    assert c.crop_url is not None
    assert c.image_url is not None


def test_citation_no_region_id():
    """Image-level evidence (no region_id) should still produce valid citation."""
    answerer = MockAnswerer()
    evidence = [_make_evidence("img_1", region_id=None, bbox=None)]
    result = answerer.answer("q?", evidence)
    assert result.citations[0].region_id is None
    assert result.citations[0].crop_url is None


# ----- Truncation -----
def test_answer_truncates_to_five_citations():
    answerer = MockAnswerer()
    evidence = [_make_evidence(image_id=f"img_{i}", region_id=f"reg_{i}") for i in range(10)]
    result = answerer.answer("q?", evidence)
    assert len(result.citations) == 5


# ----- Answer contains question -----
def test_answer_references_question():
    answerer = MockAnswerer()
    evidence = [_make_evidence()]
    result = answerer.answer("what is the blue region?", evidence)
    assert "blue" in result.answer.lower()
