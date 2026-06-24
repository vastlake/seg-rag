"""VectorStore interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass
class VectorHit:
    id: str
    score: float
    metadata: dict[str, Any]
    document: str


class VectorStore(Protocol):
    def upsert(
        self,
        collection: str,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: list[dict],
        documents: list[str],
    ) -> None:  # pragma: no cover
        ...

    def query(
        self,
        collection: str,
        vector: np.ndarray,
        top_k: int,
        filters: dict | None = None,
    ) -> list[VectorHit]:  # pragma: no cover
        ...

    def delete(self, collection: str, ids: list[str]) -> None:  # pragma: no cover
        ...
