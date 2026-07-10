"""Captioner interface and shared result dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class CaptionResult:
    caption: str
    tags: list[str] = field(default_factory=list)
    category: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    model_version: str = "unknown"


class Captioner(Protocol):
    model_version: str

    def caption_image(self, image_path: str) -> CaptionResult:  # pragma: no cover
        ...

    def caption_region(
        self,
        image_path: str,
        crop_path: str,
        bbox: list[int],
        position: str = "",
        global_caption: str = "",
    ) -> CaptionResult:  # pragma: no cover
        ...
