"""Mock answerer: template-based answer from evidence captions.

No LLM dependency. Sufficient for MVP demo and evaluation pipeline.
"""

from __future__ import annotations

from segrag.rag.base import AnswerResult, Citation, EvidenceItem

_INSUFFICIENT = (
    "根据当前素材库中检索到的证据，无法找到充分相关的内容来回答此问题。"
    " (Insufficient evidence in the asset library to answer this question.)"
)


class MockAnswerer:
    model_version = "mock-answerer-v1"

    def answer(self, question: str, evidence: list[EvidenceItem]) -> AnswerResult:
        if not evidence:
            return AnswerResult(
                answer=_INSUFFICIENT,
                citations=[],
                model_version=self.model_version,
            )

        # Build answer from top evidence captions
        top = evidence[:5]
        parts: list[str] = [f"根据素材库检索结果，针对问题「{question}」："]
        for i, e in enumerate(top, start=1):
            loc = f"区域 {e.region_id}" if e.region_id else f"图片 {e.image_id}"
            parts.append(f"{i}. {loc}：{e.caption or '（无描述）'}")
            if e.tags:
                parts.append(f"   标签：{', '.join(e.tags[:6])}")

        answer_text = "\n".join(parts)

        citations = [
            Citation(
                image_id=e.image_id,
                region_id=e.region_id,
                bbox=e.bbox,
                caption=e.caption or "",
                reason=_reason(e),
                crop_url=(
                    f"/assets/crops/{e.region_id}.jpg" if e.region_id else None
                ),
                image_url=f"/assets/images/{e.image_id}.jpg",
            )
            for e in top
        ]

        return AnswerResult(
            answer=answer_text,
            citations=citations,
            model_version=self.model_version,
        )


def _reason(e: EvidenceItem) -> str:
    parts = []
    if e.tags:
        parts.append(f"tags: {', '.join(e.tags[:4])}")
    if e.caption:
        parts.append(e.caption[:80])
    return "; ".join(parts) if parts else "semantic similarity"
