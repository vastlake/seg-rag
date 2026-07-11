"""Mock embedders: deterministic hash-based vectors, no model dependency."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MOCK_DIM = 384  # matches all-MiniLM-L6-v2 dimension


def _hash_vector(s: str, dim: int = MOCK_DIM) -> np.ndarray:
    """Deterministic unit vector derived from SHA-256 of the input string."""
    seed = int(hashlib.sha256(s.encode()).hexdigest(), 16) % (2**32)
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class MockTextEmbedder:
    dim: int = MOCK_DIM

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([_hash_vector(t) for t in texts])


class MockImageEmbedder:
    dim: int = MOCK_DIM

    def embed_images(self, image_paths: list[str]) -> np.ndarray:
        if not image_paths:
            return np.zeros((0, self.dim), dtype=np.float32)
        # Content-based identity makes copied/uploaded reference files retrieve
        # the same asset in tests while still accepting synthetic paths.
        identities: list[str] = []
        for raw_path in image_paths:
            path = Path(raw_path)
            try:
                identities.append(hashlib.sha256(path.read_bytes()).hexdigest())
            except OSError:
                identities.append(str(raw_path))
        return np.stack([_hash_vector(identity) for identity in identities])
