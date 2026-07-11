"""Application configuration: YAML file + environment variable overrides.

Usage
-----
>>> from segrag.core.config import get_settings
>>> settings = get_settings()
>>> settings.models.segmenter
'mock'

The config file path comes from the ``SEGRAG_CONFIG`` env var
(default: ``configs/default.yaml``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from segrag.core.exceptions import ConfigError
from segrag.core.paths import PathManager


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------
class StorageSettings(BaseModel):
    data_dir: str = "data"


class DatabaseSettings(BaseModel):
    # Optional override; if omitted, derived from PathManager.
    url: str | None = None


class ModelSettings(BaseModel):
    segmenter: str = "mock"
    captioner: str = "mock"
    text_embedder: str = "sentence_transformers"
    image_embedder: str = "mock"
    answerer: str = "mock"

    # Adapter-specific configuration (free-form per adapter).
    segmenter_config: dict[str, Any] = Field(default_factory=dict)
    captioner_config: dict[str, Any] = Field(default_factory=dict)
    text_embedder_config: dict[str, Any] = Field(default_factory=dict)
    image_embedder_config: dict[str, Any] = Field(default_factory=dict)
    answerer_config: dict[str, Any] = Field(default_factory=dict)


class RetrievalWeights(BaseModel):
    image_text: float = 0.35
    image_lexical: float = 0.30
    image_visual: float = 0.0
    region_text: float = 0.55
    region_lexical: float = 0.45
    region_visual: float = 0.0
    metadata: float = 0.10


class RetrievalSettings(BaseModel):
    default_strategy: str = "hybrid_region"
    top_k_image: int = 20
    top_k_region: int = 50
    final_top_k: int = 10
    weights: RetrievalWeights = Field(default_factory=RetrievalWeights)
    enable_lexical: bool = True
    enable_visual_text_query: bool = False
    rrf_k: int = 60
    max_results_per_image: int = 2


class SegmentationSettings(BaseModel):
    min_area_ratio: float = 0.002
    max_area_ratio: float = 0.75
    nms_iou_threshold: float = 0.8
    max_regions_per_image: int = 30
    crop_padding_ratio: float = 0.08
    containment_threshold: float = 0.0
    cluster_iou_threshold: float = 0.0
    max_regions_per_cluster: int = 0


class ServerSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


# ---------------------------------------------------------------------------
# Top-level settings
# ---------------------------------------------------------------------------
class Settings(BaseModel):
    storage: StorageSettings = Field(default_factory=StorageSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    segmentation: SegmentationSettings = Field(default_factory=SegmentationSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)

    # Resolved at runtime
    config_path: str | None = None

    @property
    def paths(self) -> PathManager:
        return PathManager(self.storage.data_dir)

    @property
    def database_url(self) -> str:
        if self.database.url:
            return self.database.url
        return self.paths.sqlite_url


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping, got {type(data).__name__}")
    return data


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load settings from a YAML file. Path resolution order:

    1. ``config_path`` argument
    2. ``SEGRAG_CONFIG`` env var
    3. ``configs/default.yaml`` (relative to cwd)
    """
    resolved = (
        Path(config_path)
        if config_path
        else Path(os.getenv("SEGRAG_CONFIG", "configs/default.yaml"))
    )
    raw = _load_yaml(resolved)
    settings = Settings(**raw)
    settings.config_path = str(resolved)
    # Allow test isolation via env var override.
    env_data_dir = os.getenv("SEGRAG_DATA_DIR")
    if env_data_dir:
        settings.storage.data_dir = env_data_dir
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor used by FastAPI dependencies and Gradio app."""
    return load_settings()


def reset_settings_cache() -> None:
    """Clear cached settings (used by tests)."""
    get_settings.cache_clear()
