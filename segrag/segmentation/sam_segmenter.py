"""SAM2 segmenter (Segment Anything 2 Automatic Mask Generator).

Real-model adapter targeted at cloud GPU. Falls back gracefully if the
``sam2`` library or weights are missing — see ``factories.build_segmenter``.

Required at runtime:
    pip install git+https://github.com/facebookresearch/segment-anything-2.git
    download facebook/sam2-hiera-large weights

Used via ``configs/gpu.yaml`` -> ``models.segmenter: sam2``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from segrag.core.exceptions import SegmentationError
from segrag.core.logging import get_logger
from segrag.segmentation.base import SegmentResult

_log = get_logger("segrag.segmentation.sam")


class SAMSegmenter:
    """Wraps SAM2 ``SAM2AutomaticMaskGenerator`` so it returns ``SegmentResult``."""

    def __init__(
        self,
        checkpoint: str,
        model_cfg: str,
        device: str = "cuda",
        points_per_side: int = 32,
        pred_iou_thresh: float = 0.85,
        stability_score_thresh: float = 0.92,
        min_mask_region_area: int = 200,
        **_ignored,
    ):
        # Import inside __init__ so the module remains importable on CPU-only boxes.
        try:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            from sam2.build_sam import build_sam2
        except ImportError as e:
            raise SegmentationError(
                "sam2 not installed. Install with: "
                "pip install git+https://github.com/facebookresearch/segment-anything-2.git"
            ) from e

        ckpt = Path(checkpoint)
        if not ckpt.exists():
            raise SegmentationError(
                f"SAM2 checkpoint not found: {checkpoint}. "
                f"Run scripts/download_models.py first."
            )

        _log.info("sam.load.start", checkpoint=str(ckpt), device=device)
        model = build_sam2(model_cfg, str(ckpt), device=device)
        self._generator = SAM2AutomaticMaskGenerator(
            model,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            min_mask_region_area=min_mask_region_area,
        )
        self._device = device
        _log.info("sam.load.done")

    def segment(self, image_path: str) -> list[SegmentResult]:
        # cv2 import is lazy too — avoid a hard dep on machines without it.
        try:
            import cv2
        except ImportError as e:
            raise SegmentationError("opencv-python required for SAM segmenter") from e

        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise SegmentationError(f"failed to read image: {image_path}")
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        total = float(h * w) if h * w else 1.0

        masks = self._generator.generate(image)
        results: list[SegmentResult] = []
        for m in masks:
            x, y, mw, mh = m["bbox"]
            seg = m["segmentation"]
            mask_u8 = (seg.astype(np.uint8) * 255) if seg.dtype != np.uint8 else seg
            results.append(
                SegmentResult(
                    bbox=(int(x), int(y), int(mw), int(mh)),
                    mask=mask_u8,
                    confidence=float(m.get("predicted_iou", m.get("stability_score", 0.0))),
                    area_ratio=float(m["area"]) / total,
                )
            )
        return results
