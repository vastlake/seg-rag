"""SQLite FTS5 lexical index for semantic asset documents.

Chroma provides dense semantic recall. This small sidecar index provides
deterministic exact-term recall for tags, OCR text, source and metadata.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LexicalHit:
    id: str
    score: float
    metadata: dict[str, Any]
    document: str


class SQLiteFTSStore:
    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS semantic_documents USING fts5("
            "id UNINDEXED, collection UNINDEXED, image_id UNINDEXED, region_id UNINDEXED, "
            "category UNINDEXED, position UNINDEXED, source UNINDEXED, tags, document)"
        )
        self._conn.commit()

    def upsert(
        self,
        collection: str,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        if not (len(ids) == len(documents) == len(metadatas)):
            raise ValueError("ids, documents and metadatas must have the same length")
        with self._conn:
            for item_id, document, metadata in zip(ids, documents, metadatas):
                self._conn.execute(
                    "DELETE FROM semantic_documents WHERE id = ? AND collection = ?",
                    (item_id, collection),
                )
                self._conn.execute(
                    "INSERT INTO semantic_documents "
                    "(id, collection, image_id, region_id, category, position, source, tags, document) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        item_id,
                        collection,
                        str(metadata.get("image_id", "")),
                        str(metadata.get("region_id", "")),
                        str(metadata.get("category", "")),
                        str(metadata.get("position", "")),
                        str(metadata.get("source", "")),
                        str(metadata.get("tags", "")),
                        document,
                    ),
                )

    def search(
        self,
        collection: str,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[LexicalHit]:
        expression = _fts_expression(query)
        if not expression or top_k <= 0:
            return []
        rows = self._conn.execute(
            "SELECT id, image_id, region_id, category, position, source, tags, document, "
            "bm25(semantic_documents) AS rank "
            "FROM semantic_documents WHERE semantic_documents MATCH ? AND collection = ? "
            "ORDER BY rank LIMIT ?",
            (expression, collection, max(top_k * 4, top_k)),
        ).fetchall()
        hits: list[LexicalHit] = []
        for row in rows:
            metadata = {
                "image_id": row["image_id"],
                "region_id": row["region_id"],
                "category": row["category"],
                "position": row["position"],
                "source": row["source"],
                "tags": row["tags"],
            }
            if filters and any(str(metadata.get(key, "")) != str(value) for key, value in filters.items()):
                continue
            hits.append(LexicalHit(
                id=row["id"],
                score=1.0 / (len(hits) + 1),
                metadata=metadata,
                document=row["document"],
            ))
            if len(hits) >= top_k:
                break
        return hits

    def delete(self, collection: str, ids: list[str]) -> None:
        if not ids:
            return
        with self._conn:
            self._conn.executemany(
                "DELETE FROM semantic_documents WHERE id = ? AND collection = ?",
                [(item_id, collection) for item_id in ids],
            )

    def count(self, collection: str | None = None) -> int:
        if collection is None:
            row = self._conn.execute("SELECT count(*) FROM semantic_documents").fetchone()
        else:
            row = self._conn.execute(
                "SELECT count(*) FROM semantic_documents WHERE collection = ?", (collection,)
            ).fetchone()
        return int(row[0])

    def close(self) -> None:
        self._conn.close()


def _fts_expression(query: str) -> str:
    cleaned = " ".join((query or "").split())
    if not cleaned:
        return ""
    pieces = [cleaned]
    pieces.extend(re.findall(r"[A-Za-z0-9_]{2,}", cleaned))
    # Add canonical terms already recognized by the lightweight query parser.
    try:
        from segrag.retrieval.query_parser import parse_query
        parsed = parse_query(cleaned)
        pieces.extend(parsed.colors + parsed.positions + parsed.usages)
    except Exception:
        pass
    unique: list[str] = []
    seen: set[str] = set()
    for piece in pieces:
        value = piece.replace('"', ' ').strip()
        if value and value.casefold() not in seen:
            seen.add(value.casefold())
            unique.append(f'"{value}"')
    return " OR ".join(unique)
