"""Qwen2.5-VL Answerer (real-model adapter).

Reuses the same model instance loaded by ``QwenVLCaptioner`` so RAG and
captioning share GPU footprint (no extra ~10GB for a second model).

Used via ``configs/gpu.yaml`` -> ``models.answerer: qwen_vl``.
"""

from __future__ import annotations

from pathlib import Path

from segrag.core.exceptions import AnswerError
from segrag.core.logging import get_logger
from segrag.rag.base import AnswerResult, Citation, EvidenceItem

_log = get_logger("segrag.rag.qwen")

_SYSTEM = (
    "你是素材库问答助手。严格基于下方证据回答用户问题，不得编造或推测。"
    "如果证据不足，必须明确说明「素材库中未找到充分证据」。"
    "回答应在 1-3 句中文之内，并在每个具体陈述后用 [编号] 标注引用了哪个证据。"
)


class QwenAnswerer:
    model_version = "qwen2.5-vl-7b-rag"

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        max_new_tokens: int = 400,
        share_with_captioner: bool = True,
        **_ignored,
    ):
        # Reuse the captioner's loaded model when possible.
        from segrag.captioning.qwen_vl_captioner import QwenVLCaptioner

        self._max_new_tokens = max_new_tokens

        if share_with_captioner and QwenVLCaptioner._model is not None:
            _log.info("qwen.answerer.reuse_captioner")
            self._model = QwenVLCaptioner._model
            self._processor = QwenVLCaptioner._processor
            return

        if not model_path:
            raise AnswerError(
                "Qwen answerer needs model_path or a pre-loaded captioner instance"
            )
        if not Path(model_path).exists():
            raise AnswerError(
                f"Qwen model path not found: {model_path}. "
                "Run scripts/download_models.py first."
            )
        # Load by reusing captioner's loader logic.
        cap = QwenVLCaptioner(model_path=model_path, device=device)
        self._model = cap.model
        self._processor = cap.processor

    # ------------------------------------------------------------------
    def answer(self, question: str, evidence: list[EvidenceItem]) -> AnswerResult:
        if not evidence:
            return AnswerResult(
                answer="素材库中未找到充分证据来回答此问题。",
                citations=[],
                model_version=self.model_version,
            )

        context = _format_evidence(evidence)
        user_text = f"证据:\n{context}\n\n问题: {question}\n\n请回答:"

        try:
            text = self._generate(user_text)
        except Exception as e:
            _log.warning("qwen.answer.failed", error=str(e))
            return AnswerResult(
                answer=f"生成回答失败: {e}",
                citations=[_evidence_to_citation(e_, "fallback") for e_ in evidence[:3]],
                model_version=self.model_version,
            )

        citations = [
            _evidence_to_citation(e, _short_reason(e))
            for e in evidence[:5]
        ]
        return AnswerResult(
            answer=text.strip(),
            citations=citations,
            model_version=self.model_version,
        )

    # ------------------------------------------------------------------
    def _generate(self, user_text: str) -> str:
        import torch

        messages = [
            {"role": "system", "content": [{"type": "text", "text": _SYSTEM}]},
            {"role": "user", "content": [{"type": "text", "text": user_text}]},
        ]
        prompt = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self._processor(text=[prompt], return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
            )
        prompt_len = inputs.input_ids.shape[1]
        return self._processor.batch_decode(
            out[:, prompt_len:], skip_special_tokens=True
        )[0]


# ---------------------------------------------------------------------------
def _format_evidence(evidence: list[EvidenceItem]) -> str:
    lines = []
    for i, e in enumerate(evidence, start=1):
        loc = (
            f"region={e.region_id} bbox={e.bbox}"
            if e.region_id
            else f"image={e.image_id}"
        )
        tags = ", ".join(e.tags[:5]) if e.tags else "-"
        lines.append(
            f"[{i}] {loc} caption={e.caption!r} tags=[{tags}] score={e.score:.3f}"
        )
    return "\n".join(lines)


def _short_reason(e: EvidenceItem) -> str:
    parts = []
    if e.tags:
        parts.append(f"tags: {', '.join(e.tags[:3])}")
    if e.caption:
        parts.append(e.caption[:60])
    return "; ".join(parts) or "semantic match"


def _evidence_to_citation(e: EvidenceItem, reason: str) -> Citation:
    return Citation(
        image_id=e.image_id,
        region_id=e.region_id,
        bbox=e.bbox,
        caption=e.caption,
        reason=reason,
        crop_url=f"/assets/crops/{e.region_id}.jpg" if e.region_id else None,
        image_url=f"/assets/images/{e.image_id}.jpg",
    )
