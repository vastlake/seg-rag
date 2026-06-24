"""Segmenter interface and shared dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class SegmentResult:
    """One candidate region from a segmenter.

    Attributes
    ----------
    bbox: ``(x, y, w, h)`` in original image pixels.
    mask: optional ``H×W`` uint8 array (255 = inside) at original image resolution.
        ``None`` is allowed for fast/mock segmenters that only emit bounding boxes.
    confidence: optional stability or score in ``[0, 1]``.
    area_ratio: ``mask area / image area`` in ``[0, 1]``. If mask is None, the
        bbox area is used.
    """

    bbox: tuple[int, int, int, int]
    mask: np.ndarray | None
    confidence: float | None
    area_ratio: float


class Segmenter(Protocol):
    """All segmenters expose ``segment(image_path) -> list[SegmentResult]``."""

    def segment(self, image_path: str) -> list[SegmentResult]:  # pragma: no cover - protocol
        ...
