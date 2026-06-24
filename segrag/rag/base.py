"""Answerer interface and evidence dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class EvidenceItem:
    image_id: str
    region_id: str | None
    caption: str
    tags: list[str]
    bbox: list[int] | None
    score: float
    source: str | None = None
    crop_path: str | None = None
    mask_path: str | None = None


@dataclass
class Citation:
    image_id: str
    region_id: str | None
    bbox: list[int] | None
    caption: str
    reason: str
    crop_url: str | None = None
    image_url: str | None = None


@dataclass
class AnswerResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    model_version: str = "unknown"


class Answerer(Protocol):
    def answer(self, question: str, evidence: list[EvidenceItem]) -> AnswerResult:  # pragma: no cover
        ...
