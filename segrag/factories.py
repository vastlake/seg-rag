"""Adapter factories.

Centralizes instantiation of all model adapters (segmenter, captioner,
embedders, vector store, answerer). Pipelines and API handlers call these
instead of importing concrete classes directly, so swapping mock <-> real
implementations is a single line in ``configs/*.yaml``.

Two modes:
  - default: missing real adapters silently fall back to mock (good for dev)
  - strict (env ``SEGRAG_STRICT_MODELS=1``): missing real adapters raise.
    Use strict mode in production / cloud GPU to make sure you really got
    the real model and not a silent mock.

All factories cache by ``(name, frozen_config_signature)`` so the same
adapter instance is reused across requests — critical for 7B models that
take ~30s to load.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from segrag.core.config import Settings
from segrag.core.exceptions import ConfigError
from segrag.core.logging import get_logger

_log = get_logger("segrag.factories")


# ---------------------------------------------------------------------------
# Strict mode + caching
# ---------------------------------------------------------------------------
def _is_strict() -> bool:
    return os.getenv("SEGRAG_STRICT_MODELS", "").lower() in {"1", "true", "yes"}


def _hashable_config(cfg: dict[str, Any] | None) -> tuple:
    cfg = cfg or {}
    return tuple(sorted((k, _make_hashable(v)) for k, v in cfg.items()))


def _make_hashable(v):
    if isinstance(v, dict):
        return tuple(sorted((k, _make_hashable(val)) for k, val in v.items()))
    if isinstance(v, list):
        return tuple(_make_hashable(x) for x in v)
    return v


_cache: dict[tuple, Any] = {}


def _cached(key: tuple, builder: Callable[[], Any]):
    if key not in _cache:
        _cache[key] = builder()
    return _cache[key]


def reset_factory_cache() -> None:
    """Drop all cached adapter instances (used by tests)."""
    _cache.clear()


def _strict_or_warn(reason: str, exc: Exception | None = None) -> None:
    if _is_strict():
        raise ConfigError(f"strict mode: {reason}") from exc
    _log.warning("factories.fallback", reason=reason, error=str(exc) if exc else None)


# ---------------------------------------------------------------------------
# Segmenter
# ---------------------------------------------------------------------------
def build_segmenter(settings: Settings):
    name = settings.models.segmenter
    cfg = settings.models.segmenter_config or {}
    key = ("segmenter", name, _hashable_config(cfg))

    def build():
        if name == "mock":
            from segrag.segmentation.mock_segmenter import MockSegmenter

            return MockSegmenter(**cfg)
        if name == "sam2":
            try:
                from segrag.segmentation.sam_segmenter import SAMSegmenter

                return SAMSegmenter(**cfg)
            except Exception as e:
                _strict_or_warn(f"SAM2 unavailable: {e}", e)
                from segrag.segmentation.mock_segmenter import MockSegmenter

                return MockSegmenter()
        _strict_or_warn(f"unknown segmenter: {name}")
        from segrag.segmentation.mock_segmenter import MockSegmenter

        return MockSegmenter()

    return _cached(key, build)


# ---------------------------------------------------------------------------
# Captioner
# ---------------------------------------------------------------------------
def build_captioner(settings: Settings):
    name = settings.models.captioner
    cfg = settings.models.captioner_config or {}
    key = ("captioner", name, _hashable_config(cfg))

    def build():
        if name == "mock":
            from segrag.captioning.mock_captioner import MockCaptioner

            return MockCaptioner(**cfg)
        if name in {"qwen", "qwen2_5_vl", "qwen_vl"}:
            try:
                from segrag.captioning.qwen_vl_captioner import QwenVLCaptioner

                return QwenVLCaptioner(**cfg)
            except Exception as e:
                _strict_or_warn(f"Qwen captioner unavailable: {e}", e)
                from segrag.captioning.mock_captioner import MockCaptioner

                return MockCaptioner()
        _strict_or_warn(f"unknown captioner: {name}")
        from segrag.captioning.mock_captioner import MockCaptioner

        return MockCaptioner()

    return _cached(key, build)


# ---------------------------------------------------------------------------
# Text embedder
# ---------------------------------------------------------------------------
def build_text_embedder(settings: Settings):
    name = settings.models.text_embedder
    cfg = settings.models.text_embedder_config or {}
    key = ("text_embedder", name, _hashable_config(cfg))

    def build():
        if name == "mock":
            from segrag.embedding.mock_embedder import MockTextEmbedder

            return MockTextEmbedder(**cfg)
        if name in {"sentence_transformers", "st", "minilm"}:
            try:
                from segrag.embedding.text_embedder import (
                    SentenceTransformerEmbedder,
                )

                return SentenceTransformerEmbedder(**cfg)
            except Exception as e:
                _strict_or_warn(f"sentence-transformers unavailable: {e}", e)
                from segrag.embedding.mock_embedder import MockTextEmbedder

                return MockTextEmbedder()
        if name in {"bge_m3", "bge", "flag"}:
            try:
                from segrag.embedding.text_embedder import BGEM3Embedder

                return BGEM3Embedder(**cfg)
            except Exception as e:
                _strict_or_warn(f"BGE-M3 unavailable: {e}", e)
                from segrag.embedding.mock_embedder import MockTextEmbedder

                return MockTextEmbedder()
        _strict_or_warn(f"unknown text_embedder: {name}")
        from segrag.embedding.mock_embedder import MockTextEmbedder

        return MockTextEmbedder()

    return _cached(key, build)


# ---------------------------------------------------------------------------
# Image embedder
# ---------------------------------------------------------------------------
def build_image_embedder(settings: Settings):
    name = settings.models.image_embedder
    cfg = settings.models.image_embedder_config or {}
    key = ("image_embedder", name, _hashable_config(cfg))

    def build():
        if name == "mock":
            from segrag.embedding.mock_embedder import MockImageEmbedder

            return MockImageEmbedder(**cfg)
        if name in {"siglip", "clip", "open_clip"}:
            try:
                from segrag.embedding.image_embedder import SiglipImageEmbedder

                return SiglipImageEmbedder(**cfg)
            except Exception as e:
                _strict_or_warn(f"SigLIP unavailable: {e}", e)
                from segrag.embedding.mock_embedder import MockImageEmbedder

                return MockImageEmbedder()
        _strict_or_warn(f"unknown image_embedder: {name}")
        from segrag.embedding.mock_embedder import MockImageEmbedder

        return MockImageEmbedder()

    return _cached(key, build)


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------
def build_vector_store(settings: Settings):
    persist_dir = str(settings.paths.chroma_dir)
    key = ("vector_store", "chroma", persist_dir)

    def build():
        from segrag.indexing.chroma_store import ChromaVectorStore

        return ChromaVectorStore(persist_directory=persist_dir)

    return _cached(key, build)


def build_lexical_store(settings: Settings):
    """Build the sidecar FTS5 index used for exact semantic recall."""
    path = str(settings.paths.fts_path)
    key = ("lexical_store", "fts5", path)

    def build():
        from segrag.indexing.fts_store import SQLiteFTSStore

        return SQLiteFTSStore(path)

    return _cached(key, build)


# ---------------------------------------------------------------------------
# Answerer
# ---------------------------------------------------------------------------
def build_answerer(settings: Settings):
    name = settings.models.answerer
    cfg = settings.models.answerer_config or {}
    key = ("answerer", name, _hashable_config(cfg))

    def build():
        if name == "mock":
            from segrag.rag.mock_answerer import MockAnswerer

            return MockAnswerer(**cfg)
        if name in {"qwen", "qwen2_5_vl", "qwen_vl"}:
            try:
                from segrag.rag.qwen_answerer import QwenAnswerer

                # If captioner is also Qwen, share the loaded weights.
                if (
                    cfg.get("share_with_captioner", True)
                    and settings.models.captioner in {"qwen", "qwen2_5_vl", "qwen_vl"}
                ):
                    # Trigger captioner load first so the shared instance exists.
                    build_captioner(settings)

                # Default model_path from captioner_config when not given here.
                effective_cfg = cfg
                if "model_path" not in effective_cfg:
                    cap_cfg = settings.models.captioner_config or {}
                    if cap_cfg.get("model_path"):
                        effective_cfg = {**effective_cfg, "model_path": cap_cfg["model_path"]}

                return QwenAnswerer(**effective_cfg)
            except Exception as e:
                _strict_or_warn(f"Qwen answerer unavailable: {e}", e)
                from segrag.rag.mock_answerer import MockAnswerer

                return MockAnswerer()
        _strict_or_warn(f"unknown answerer: {name}")
        from segrag.rag.mock_answerer import MockAnswerer

        return MockAnswerer()

    return _cached(key, build)
