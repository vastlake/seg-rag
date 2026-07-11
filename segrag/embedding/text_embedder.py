"""Text embedders.

Two implementations:
  - ``SentenceTransformerEmbedder``: CPU-friendly default (all-MiniLM-L6-v2)
  - ``BGEM3Embedder``: high-quality multilingual embedder for cloud GPU
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np

from segrag.core.exceptions import EmbeddingError
from segrag.core.logging import get_logger

_log = get_logger("segrag.embedding.text")


def _l2_normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Return float32 vectors with unit L2 norm, leaving zero rows unchanged."""
    if vectors.size == 0:
        return vectors.astype(np.float32)
    vectors = vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float32).eps)


# ---------------------------------------------------------------------------
class SentenceTransformerEmbedder:
    """Default text embedder. Works on CPU; default model dim is 384."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 64,
        **_ignored,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise EmbeddingError("sentence-transformers not installed") from e
        self._model = SentenceTransformer(model_name, device=device)
        self._batch_size = batch_size
        self.model_name = model_name

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(
                (0, self._model.get_sentence_embedding_dimension()), dtype=np.float32
            )
        vecs = self._model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vecs.astype(np.float32)


# ---------------------------------------------------------------------------
class BGEM3Embedder:
    """BGE-M3 multilingual text embedder.

    Real-model adapter for cloud GPU. Activated via
    ``configs/gpu.yaml`` -> ``models.text_embedder: bge_m3``.
    """

    _model: ClassVar = None
    _model_path: ClassVar[str | None] = None
    DIM = 1024

    def __init__(
        self,
        model_path: str = "models/BAAI__bge-m3",
        device: str = "cuda",
        use_fp16: bool = True,
        batch_size: int = 32,
        **_ignored,
    ):
        if not Path(model_path).exists():
            raise EmbeddingError(
                f"BGE-M3 model path not found: {model_path}. "
                f"Run scripts/download_models.py first."
            )
        self._batch_size = batch_size
        if BGEM3Embedder._model is None or BGEM3Embedder._model_path != model_path:
            self._load(model_path, device, use_fp16)

    def _load(self, model_path: str, device: str, use_fp16: bool) -> None:
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as e:
            raise EmbeddingError(
                "FlagEmbedding not installed (see requirements-gpu.txt)"
            ) from e
        _log.info("bge.load.start", path=model_path, device=device)
        BGEM3Embedder._model = BGEM3FlagModel(
            model_path, use_fp16=use_fp16, device=device
        )
        BGEM3Embedder._model_path = model_path
        _log.info("bge.load.done")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.DIM), dtype=np.float32)
        out = BGEM3Embedder._model.encode(
            texts,
            batch_size=self._batch_size,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        # Chroma's L2 distance is converted to cosine similarity downstream;
        # make the unit-vector invariant explicit instead of relying on an
        # encoder default that may change with the underlying library.
        return _l2_normalize_rows(out["dense_vecs"])
