"""Embedder interfaces."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class TextEmbedder(Protocol):
    def embed_texts(self, texts: list[str]) -> np.ndarray:  # pragma: no cover
        ...


class ImageEmbedder(Protocol):
    def embed_images(self, image_paths: list[str]) -> np.ndarray:  # pragma: no cover
        ...
