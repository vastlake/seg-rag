"""Tests for factory strict mode and adapter caching."""

from __future__ import annotations

import os

import pytest

from segrag.core.config import load_settings
from segrag.core.exceptions import ConfigError
from segrag.factories import (
    _is_strict,
    build_image_embedder,
    build_text_embedder,
    build_vector_store,
    reset_factory_cache,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    reset_factory_cache()
    yield
    reset_factory_cache()


def test_strict_mode_env_var_detected(monkeypatch):
    monkeypatch.setenv("SEGRAG_STRICT_MODELS", "1")
    assert _is_strict() is True
    monkeypatch.setenv("SEGRAG_STRICT_MODELS", "true")
    assert _is_strict() is True
    monkeypatch.setenv("SEGRAG_STRICT_MODELS", "0")
    assert _is_strict() is False
    monkeypatch.delenv("SEGRAG_STRICT_MODELS", raising=False)
    assert _is_strict() is False


def test_factory_caches_instances():
    """Same settings -> same instance (critical for 7B models)."""
    settings = load_settings("configs/default.yaml")
    a = build_text_embedder(settings)
    b = build_text_embedder(settings)
    assert a is b

    a2 = build_image_embedder(settings)
    b2 = build_image_embedder(settings)
    assert a2 is b2


def test_vector_store_cached():
    settings = load_settings("configs/default.yaml")
    a = build_vector_store(settings)
    b = build_vector_store(settings)
    assert a is b


def test_strict_mode_raises_on_unknown_model(monkeypatch):
    """Strict mode must raise ConfigError, not silently fall back."""
    monkeypatch.setenv("SEGRAG_STRICT_MODELS", "1")
    settings = load_settings("configs/default.yaml")
    settings.models.text_embedder = "totally-bogus-model"

    with pytest.raises(ConfigError, match="strict mode"):
        build_text_embedder(settings)


def test_non_strict_mode_falls_back():
    """Default mode should NOT raise — fallback is the dev-friendly default."""
    os.environ.pop("SEGRAG_STRICT_MODELS", None)
    settings = load_settings("configs/default.yaml")
    settings.models.text_embedder = "totally-bogus-model"
    # Should not raise
    embedder = build_text_embedder(settings)
    # Falls back to mock
    from segrag.embedding.mock_embedder import MockTextEmbedder

    assert isinstance(embedder, MockTextEmbedder)
