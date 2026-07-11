"""Qwen2.5-VL captioner with validated structured semantic output."""

from __future__ import annotations

import re
from pathlib import Path
from typing import ClassVar

from segrag.captioning.base import CaptionResult
from segrag.captioning.semantic_harness import fallback_semantics, parse_semantic_response, semantic_tags
from segrag.core.exceptions import CaptionError
from segrag.core.logging import get_logger

_log = get_logger("segrag.captioning.qwen")

_GLOBAL_PROMPT = """You are annotating an image for a searchable asset library. Output exactly one valid JSON object, with no Markdown or explanation.
schema: {"scene_summary":"complete summary","main_objects":["object"],"tags":["keyword"]}
scene_summary and main_objects are required. Include real objects such as people, animals, logos, buttons, charts, or title text when present.
Do not use task-description phrases like "searchable asset library" as tag values."""

_REGION_PROMPT = """The first image is the full scene. The second image is a cropped region from it.
Describe ONLY what is visibly present in the cropped second image.

The first image is provided ONLY for spatial position context (e.g. "top-left of the scene").
Never use the full image to guess or complete the crop's content — crops often show
only a small fragment of a larger object.

Rules:
1. Fragment, not whole: If the crop shows only a stem on top of a vegetable,
   the object_name is "stem" or "calyx", NOT the vegetable name.
   Describe the visible fragment, not what it belongs to.
2. Living beings first: When a crop contains BOTH a living being (person, animal,
   cartoon character) AND an inanimate object (hat, bag, net, tool), the
   object_name must be the living being, never the object it carries or wears.
   Mention the object in the caption, but name the being as the primary object.

Output exactly one valid JSON object, with no Markdown or explanation.
schema: {"caption":"complete summary of visible content","object_name":"primary object","tags":["keyword"]}
caption and object_name are required.
Do not use task-description phrases like "searchable asset library" as tag values."""

_RETRY_SUFFIX = "\nThe prior response did not satisfy the JSON schema. Output only one valid JSON object with double-quoted keys and values; the required summary must be non-empty."


class QwenVLCaptioner:
    _model: ClassVar = None
    _processor: ClassVar = None
    _model_path: ClassVar[str | None] = None
    model_version = "qwen2.5-vl-7b-4bit-semantic-v1"

    def __init__(self, model_path: str, device: str = "cuda", quantization: str = "nf4", max_new_tokens: int = 320, **_ignored):
        if not Path(model_path).exists():
            raise CaptionError(f"Qwen2.5-VL model path not found: {model_path}. Run scripts/download_models.py first.")
        self._device = device
        self._max_new_tokens = max_new_tokens
        if QwenVLCaptioner._model is None or QwenVLCaptioner._model_path != model_path:
            self._load(model_path, device, quantization)

    def _load(self, model_path: str, device: str, quantization: str) -> None:
        try:
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig
        except ImportError as exc:
            raise CaptionError("transformers/bitsandbytes/torch not installed (see requirements-gpu.txt)") from exc
        is_qwen25 = "qwen2.5-vl" in model_path.lower()
        if is_qwen25:
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as model_cls  # type: ignore
            except ImportError:
                from transformers import Qwen2VLForConditionalGeneration as model_cls
        else:
            from transformers import Qwen2VLForConditionalGeneration as model_cls
        _log.info("qwen.load.start", path=model_path, device=device, quant=quantization, model_cls=model_cls.__name__)
        kwargs: dict = {"device_map": device}
        if quantization == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4", llm_int8_skip_modules=["visual"])
        elif quantization == "fp16":
            kwargs["torch_dtype"] = torch.float16
        elif quantization == "bf16":
            kwargs["torch_dtype"] = torch.bfloat16
        QwenVLCaptioner._model = model_cls.from_pretrained(model_path, **kwargs)
        QwenVLCaptioner._processor = AutoProcessor.from_pretrained(model_path)
        QwenVLCaptioner._model_path = model_path
        _log.info("qwen.load.done")

    @property
    def model(self):
        return QwenVLCaptioner._model

    @property
    def processor(self):
        return QwenVLCaptioner._processor

    def caption_image(self, image_path: str) -> CaptionResult:
        return self._caption_with_harness(image_path, _GLOBAL_PROMPT, "image")

    def caption_region(
        self,
        image_path: str,
        crop_path: str,
        bbox: list[int],
        position: str = "",
        global_caption: str = "",
    ) -> CaptionResult:
        del bbox
        prompt = _REGION_PROMPT
        if global_caption:
            prompt += "\nWhole-image context (use only to judge the region role): " + global_caption[:600]
        return self._caption_with_harness(crop_path, prompt, "region", second_image_path=image_path)

    def _caption_with_harness(self, image_path: str, prompt: str, kind: str, second_image_path: str | None = None) -> CaptionResult:
        raw = self._generate(image_path, prompt, second_image_path=second_image_path)
        parsed = parse_semantic_response(raw, kind)
        status = "valid"
        if not parsed.valid:
            raw = self._generate(image_path, prompt + _RETRY_SUFFIX, second_image_path=second_image_path)
            parsed = parse_semantic_response(raw, kind)
            status = "retry_valid" if parsed.valid else "fallback"
        if parsed.valid:
            data = dict(parsed.data)
            caption = data["scene_summary"] if kind == "image" else data["caption"]
            tags = semantic_tags(data) or _fallback_tags(caption)
            category = data.get("category")
        else:
            caption = parsed.prose or _fallback_caption(raw)
            tags = _fallback_tags(caption)
            data = fallback_semantics(caption, tags, kind)
            category = data.get("category")
            _log.warning("qwen.semantic_fallback", kind=kind, error=parsed.error)
        data["semantic_parse_status"] = status
        data["semantic_raw_response"] = raw[:4000]
        return CaptionResult(caption=caption, tags=tags, category=category, attributes=data, model_version=self.model_version)

    def _generate(self, image_path: str, prompt: str, second_image_path: str | None = None) -> str:
        try:
            import torch
            from PIL import Image
        except ImportError as exc:
            raise CaptionError("torch / PIL required") from exc
        images = []
        if second_image_path:
            with Image.open(second_image_path) as opened:
                images.append(opened.convert("RGB"))
        with Image.open(image_path) as opened:
            images.append(opened.convert("RGB"))
        content = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=self._max_new_tokens, do_sample=False)
        prompt_len = inputs.input_ids.shape[1]
        return self.processor.batch_decode(output[:, prompt_len:], skip_special_tokens=True)[0].strip()


def _split_caption_and_json(text: str) -> tuple[str, dict]:
    """Compatibility helper retained for callers from earlier revisions."""
    parsed = parse_semantic_response(text, "image")
    return parsed.prose, parsed.data if parsed.valid else {}


def _fallback_caption(raw: str) -> str:
    return re.sub(r"\s+", " ", raw).strip()[:600] or "unlabeled image"


def _fallback_tags(caption: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9_]+", caption)
    tags: list[str] = []
    seen: set[str] = set()
    for word in words:
        key = word.casefold()
        if 2 <= len(word) <= 24 and key not in seen:
            seen.add(key)
            tags.append(word)
        if len(tags) >= 8:
            break
    return tags or ["unknown"]
