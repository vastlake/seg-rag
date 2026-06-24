"""Evaluation dataset: load queries.jsonl."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalQuery:
    query: str
    query_type: str = "general"
    relevant_image_ids: list[str] = field(default_factory=list)
    relevant_region_ids: list[str] = field(default_factory=list)


def load_queries(path: str | Path) -> list[EvalQuery]:
    p = Path(path)
    if not p.exists():
        return []
    queries: list[EvalQuery] = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            queries.append(
                EvalQuery(
                    query=obj.get("query", ""),
                    query_type=obj.get("query_type", "general"),
                    relevant_image_ids=obj.get("relevant_image_ids", []),
                    relevant_region_ids=obj.get("relevant_region_ids", []),
                )
            )
    return queries
