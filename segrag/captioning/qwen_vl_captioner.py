"""Qwen2.5-VL-7B-Instruct captioner (real-model adapter).

Loads the model once via a class-level cache so the matching ``QwenAnswerer``
can reuse the same weights without doubling the GPU footprint.

Used via ``configs/gpu.yaml`` -> ``models.captioner: qwen_vl``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import ClassVar

from segrag.captioning.base import CaptionResult
from segrag.core.exceptions import CaptionError
from segrag.core.logging import get_logger

_log = get_logger("segrag.captioning.qwen")


_GLOBAL_PROMPT = (
    "请用一段中文描述这张图的主题、风格、主要对象和颜色。"
    "然后单独一行输出 JSON: {\"tags\": [...], \"category\": \"...\"}，"
    "标签 4-8 个，category 选自: photo, illustration, diagram, chart, screenshot, design, other。"
)

_REGION_PROMPT = (
    "你正在为一个素材库标注图像区域。请用中文一句话描述这个区域包含的对象、"
    "颜色、风格，并说明它适合什么用途。然后单独一行输出 JSON: "
    "{\"tags\": [...], \"category\": \"...\", \"usage\": \"...\"}，"
    "标签 3-6 个。"
)


class QwenVLCaptioner:
    # Class-level cache so QwenAnswerer can reuse the same model handle.
    _model: ClassVar = None
    _processor: ClassVar = None
    _model_path: ClassVar[str | None] = None

    model_version = "qwen2.5-vl-7b-4bit"

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        quantization: str = "nf4",
        max_new_tokens: int = 200,
        **_ignored,
    ):
        if not Path(model_path).exists():
            raise CaptionError(
                f"Qwen2.5-VL model path not found: {model_path}. "
                f"Run scripts/download_models.py first."
            )
        self._device = device
        self._max_new_tokens = max_new_tokens

        if QwenVLCaptioner._model is None or QwenVLCaptioner._model_path != model_path:
            self._load(model_path, device, quantization)

    def _load(self, model_path: str, device: str, quantization: str) -> None:
        try:
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig
        except ImportError as e:
            raise CaptionError(
                "transformers/bitsandbytes/torch not installed (see requirements-gpu.txt)"
            ) from e

        # Pick the right model class for the checkpoint. Qwen2.5-VL uses a
        # different vision tower than Qwen2-VL, and bitsandbytes 0.49+ trips
        # on Qwen2-VL's quantized vision MLPs at inference time. Detect the
        # 2.5 family from the local config so we don't have to thread it
        # through configs/gpu.yaml.
        is_qwen25 = "Qwen2.5-VL" in model_path or "qwen2.5-vl" in model_path.lower()
        if is_qwen25:
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as _ModelCls  # type: ignore
            except ImportError:
                from transformers import (
                    Qwen2VLForConditionalGeneration as _ModelCls,
                )
        else:
            from transformers import Qwen2VLForConditionalGeneration as _ModelCls

        _log.info(
            "qwen.load.start",
            path=model_path, device=device, quant=quantization,
            model_cls=_ModelCls.__name__,
        )

        kwargs: dict = {"device_map": device}
        if quantization == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                # Skip the vision tower — bnb 0.49 chokes on Qwen2.5-VL's
                # vision MLP shapes when 4-bit quantized.
                llm_int8_skip_modules=["visual"],
            )
        elif quantization == "fp16":
            kwargs["torch_dtype"] = torch.float16
        elif quantization == "bf16":
            kwargs["torch_dtype"] = torch.bfloat16
        # else: full precision (only for eval on big GPUs)

        QwenVLCaptioner._model = _ModelCls.from_pretrained(model_path, **kwargs)
        QwenVLCaptioner._processor = AutoProcessor.from_pretrained(model_path)
        QwenVLCaptioner._model_path = model_path
        _log.info("qwen.load.done")

    # ------------------------------------------------------------------
    @property
    def model(self):
        return QwenVLCaptioner._model

    @property
    def processor(self):
        return QwenVLCaptioner._processor

    # ------------------------------------------------------------------
    def caption_image(self, image_path: str) -> CaptionResult:
        text = self._generate(image_path, _GLOBAL_PROMPT)
        caption, parsed = _split_caption_and_json(text)
        tags = parsed.get("tags") or _fallback_tags(caption)
        return CaptionResult(
            caption=caption,
            tags=tags,
            category=parsed.get("category"),
            attributes=parsed,
            model_version=self.model_version,
        )

    def caption_region(
        self, image_path: str, crop_path: str, bbox: list[int]
    ) -> CaptionResult:
        del image_path, bbox  # not needed — crop already isolates the region
        text = self._generate(crop_path, _REGION_PROMPT)
        caption, parsed = _split_caption_and_json(text)
        tags = parsed.get("tags") or _fallback_tags(caption)
        return CaptionResult(
            caption=caption,
            tags=tags,
            category=parsed.get("category"),
            attributes=parsed,
            model_version=self.model_version,
        )

    # ------------------------------------------------------------------
    def _generate(self, image_path: str, prompt: str) -> str:
        try:
            import torch
            from PIL import Image
        except ImportError as e:
            raise CaptionError("torch / PIL required") from e

        image = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self.processor(
            text=[text], images=[image], return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
            )
        prompt_len = inputs.input_ids.shape[1]
        decoded = self.processor.batch_decode(
            out[:, prompt_len:], skip_special_tokens=True
        )[0]
        return decoded.strip()


# ---------------------------------------------------------------------------
def _split_caption_and_json(text: str) -> tuple[str, dict]:
    """Split a model response into prose and the trailing JSON block (if any).

    Uses brace-counting to handle nested JSON objects correctly (e.g.
    ``{"tags": [...], "attributes": {"color": "blue"}}``). The function
    scans from the end of the string to find a well-formed JSON object.
    """
    text = text.strip()
    if not text:
        return text, {}

    # Find the last closing brace.
    last_brace = text.rfind("}")
    if last_brace == -1:
        return text, {}

    # Walk backward from the last brace to find its matching opening brace.
    depth = 0
    start_brace = -1
    for i in range(last_brace, -1, -1):
        ch = text[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            depth -= 1
            if depth == 0:
                start_brace = i
                break

    if start_brace == -1:
        return text, {}

    json_str = text[start_brace : last_brace + 1]
    try:
        parsed = json.loads(json_str)
        if isinstance(parsed, dict):
            prose = text[:start_brace].strip()
            return prose, parsed
    except json.JSONDecodeError:
        pass

    return text, {}


def _fallback_tags(caption: str) -> list[str]:
    # Cheap word-based fallback when the model didn't emit JSON.
    words = re.findall(r"[一-龥A-Za-z]+", caption)
    seen: set[str] = set()
    tags: list[str] = []
    for w in words:
        wl = w.lower()
        if 2 <= len(w) <= 12 and wl not in seen:
            seen.add(wl)
            tags.append(w)
        if len(tags) >= 5:
            break
    return tags or ["unknown"]
