"""Mock segmenter: deterministic grid + center regions for pipeline smoke testing.

Produces 5-8 regions without any GPU or model dependency.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from segrag.segmentation.base import SegmentResult


class MockSegmenter:
    """Splits the image into a 3×2 grid plus a central region."""

    def __init__(self, grid_rows: int = 3, grid_cols: int = 2):
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols

    def segment(self, image_path: str) -> list[SegmentResult]:
        with Image.open(image_path) as img:
            W, H = img.size

        results: list[SegmentResult] = []

        # Grid regions
        cw = W // self.grid_cols
        rh = H // self.grid_rows
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                x, y = col * cw, row * rh
                w = cw if col < self.grid_cols - 1 else W - x
                h = rh if row < self.grid_rows - 1 else H - y
                area_ratio = (w * h) / (W * H)
                mask = _make_rect_mask(H, W, y, x, h, w)
                results.append(
                    SegmentResult(
                        bbox=(x, y, w, h),
                        mask=mask,
                        confidence=0.80,
                        area_ratio=float(area_ratio),
                    )
                )

        # Central region (simulates a salient object)
        cx, cy = W // 4, H // 4
        cw2, ch2 = W // 2, H // 2
        center_mask = _make_rect_mask(H, W, cy, cx, ch2, cw2)
        results.append(
            SegmentResult(
                bbox=(cx, cy, cw2, ch2),
                mask=center_mask,
                confidence=0.95,
                area_ratio=float((cw2 * ch2) / (W * H)),
            )
        )

        return results


def _make_rect_mask(H: int, W: int, y: int, x: int, h: int, w: int) -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[y : y + h, x : x + w] = 255
    return mask
