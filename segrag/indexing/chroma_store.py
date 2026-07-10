"""Chroma-backed VectorStore.

All 4 collections (image_text, image_visual, region_text, region_visual) live
in a single persistent Chroma instance under ``data/indexes/chroma``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from segrag.core.logging import get_logger
from segrag.indexing.base import VectorHit

COLLECTIONS = ("image_text", "image_visual", "region_text", "region_visual")
_log = get_logger("segrag.indexing.chroma")


class ChromaVectorStore:
    def __init__(self, persist_directory: str | Path):
        import chromadb

        self._dir = Path(persist_directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self._dir))
        # Eagerly create collections so they're always present.
        for name in COLLECTIONS:
            self._client.get_or_create_collection(name)

    def _col(self, name: str):
        return self._client.get_or_create_collection(name)

    # ------------------------------------------------------------------
    def upsert(
        self,
        collection: str,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: list[dict],
        documents: list[str],
    ) -> None:
        if not ids:
            return
        # Chroma wants plain Python lists; metadata values must be str/int/float/bool.
        vecs_list = vectors.tolist() if hasattr(vectors, "tolist") else list(vectors)
        clean_metas = [_sanitize_meta(m) for m in metadatas]
        self._col(collection).upsert(
            ids=ids,
            embeddings=vecs_list,
            metadatas=clean_metas,
            documents=documents,
        )

    def query(
        self,
        collection: str,
        vector: np.ndarray,
        top_k: int,
        filters: dict | None = None,
    ) -> list[VectorHit]:
        if top_k <= 0:
            return []
        available = self.count(collection)
        if available <= 0:
            return []
        vec_list = vector.tolist() if hasattr(vector, "tolist") else list(vector)
        kwargs: dict[str, Any] = {
            "query_embeddings": [vec_list],
            "n_results": min(top_k, available),
            "include": ["metadatas", "documents", "distances"],
        }
        if filters:
            kwargs["where"] = filters
        try:
            res = self._col(collection).query(**kwargs)
        except Exception as exc:
            _log.warning("chroma.query_failed", collection=collection, error=str(exc))
            return []

        hits: list[VectorHit] = []
        ids_list = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        docs = res.get("documents", [[]])[0]
        for i, vid in enumerate(ids_list):
            dist = dists[i] if i < len(dists) else 1.0
            # Chroma uses L2 distance; convert to cosine-like score.
            score = max(0.0, 1.0 - dist / 2.0)
            hits.append(
                VectorHit(
                    id=vid,
                    score=float(score),
                    metadata=dict(metas[i]) if i < len(metas) else {},
                    document=docs[i] if i < len(docs) else "",
                )
            )
        return hits

    def delete(self, collection: str, ids: list[str]) -> None:
        if not ids:
            return
        try:
            self._col(collection).delete(ids=ids)
        except Exception:
            pass  # If IDs not present, that's fine.

    def count(self, collection: str) -> int:
        try:
            return self._col(collection).count()
        except Exception:
            return 0


def _sanitize_meta(meta: dict) -> dict:
    """Ensure all metadata values are Chroma-compatible (str/int/float/bool)."""
    out: dict = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
        elif v is None:
            out[k] = ""
        else:
            out[k] = str(v)
    return out
