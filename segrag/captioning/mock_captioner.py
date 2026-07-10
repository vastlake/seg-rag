"""Mock captioner: generates plausible captions from image color stats + region position.

No model dependency. Used for local development without GPU.
"""

from __future__ import annotations

import random

import numpy as np
from PIL import Image

from segrag.captioning.base import CaptionResult

_STYLES = ["scientific", "abstract", "geometric", "natural", "tech", "minimal"]
_COLORS = {
    "red": ([150, 50, 50], [255, 200, 200]),
    "blue": ([50, 50, 150], [200, 200, 255]),
    "green": ([50, 130, 50], [200, 255, 200]),
    "yellow": ([180, 180, 50], [255, 255, 200]),
    "orange": ([200, 100, 30], [255, 200, 150]),
    "purple": ([100, 50, 150], [200, 150, 255]),
    "dark": ([0, 0, 0], [80, 80, 80]),
    "light": ([180, 180, 180], [255, 255, 255]),
}

_OBJECT_TAGS = [
    "background", "icon", "text", "chart", "diagram",
    "person", "robot", "screen", "button", "shape",
    "logo", "nature", "sky", "floor", "wall",
]

_USAGE_TAGS = [
    "reusable", "icon-candidate", "background-candidate",
    "illustration", "decoration", "data-viz",
]


def _dominant_color(img: Image.Image) -> str:
    """Return a rough dominant color label."""
    arr = np.array(img.convert("RGB").resize((32, 32), Image.LANCZOS))
    mean = arr.mean(axis=(0, 1))
    r, g, b = mean
    if r > 160 and g < 100 and b < 100:
        return "red"
    if b > 130 and r < 100:
        return "blue"
    if g > 130 and r < 130 and b < 130:
        return "green"
    if r > 160 and g > 140 and b < 80:
        return "yellow"
    if r > 160 and g > 80 and b < 80:
        return "orange"
    if r > 100 and b > 100 and g < 80:
        return "purple"
    if max(r, g, b) < 80:
        return "dark"
    if min(r, g, b) > 170:
        return "light"
    return "neutral"


def _position_label(bbox: list[int], img_w: int, img_h: int) -> str:
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    horiz = "left" if cx < img_w / 3 else "right" if cx > img_w * 2 / 3 else "center"
    vert = "top" if cy < img_h / 3 else "bottom" if cy > img_h * 2 / 3 else "middle"
    if horiz == "center" and vert == "middle":
        return "central"
    return f"{vert}-{horiz}"


class MockCaptioner:
    model_version = "mock-captioner-v1"

    def caption_image(self, image_path: str) -> CaptionResult:
        try:
            img = Image.open(image_path).convert("RGB")
            color = _dominant_color(img)
            style = _STYLES[hash(image_path) % len(_STYLES)]
            w, h = img.size
            n_objects = (hash(image_path) % 3) + 2
            objects = random.Random(hash(image_path)).sample(_OBJECT_TAGS, min(n_objects, len(_OBJECT_TAGS)))
            caption = (
                f"A {color} {style} image ({w}×{h}) containing "
                f"{', '.join(objects[:-1])} and {objects[-1]}."
            )
            tags = [color, style, *objects]
            return CaptionResult(
                caption=caption,
                tags=tags,
                category="image",
                model_version=self.model_version,
            )
        except Exception:
            return CaptionResult(
                caption=f"Image at {image_path}",
                tags=["unknown"],
                model_version=self.model_version,
            )

    def caption_region(
        self,
        image_path: str,
        crop_path: str,
        bbox: list[int],
        position: str = "",
        global_caption: str = "",
    ) -> CaptionResult:
        try:
            crop_img = Image.open(crop_path).convert("RGB")
            orig_img = Image.open(image_path)
            img_w, img_h = orig_img.size
            orig_img.close()
            color = _dominant_color(crop_img)
            pos = position or _position_label(bbox, img_w, img_h)
            obj = _OBJECT_TAGS[hash(crop_path) % len(_OBJECT_TAGS)]
            usage = _USAGE_TAGS[hash(crop_path + "usage") % len(_USAGE_TAGS)]
            ctx = f" (ctx: {global_caption[:40]})" if global_caption else ""
            caption = f"A {color} {obj} region in the {pos} area, suitable for {usage}.{ctx}"
            tags = [color, obj, pos.replace("-", "_"), usage.replace("-", "_")]
            return CaptionResult(
                caption=caption,
                tags=tags,
                category=obj,
                model_version=self.model_version,
            )
        except Exception:
            return CaptionResult(
                caption=f"Region at bbox={bbox}",
                tags=["unknown"],
                model_version=self.model_version,
            )
