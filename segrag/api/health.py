"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from segrag import __version__
from segrag.core.config import get_settings

router = APIRouter()


@router.get("/health", tags=["meta"])
def health() -> dict[str, object]:
    """Liveness probe; also reports loaded config path for debugging."""
    settings = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "config_path": settings.config_path,
        "models": {
            "segmenter": settings.models.segmenter,
            "captioner": settings.models.captioner,
            "text_embedder": settings.models.text_embedder,
            "image_embedder": settings.models.image_embedder,
            "answerer": settings.models.answerer,
        },
    }
