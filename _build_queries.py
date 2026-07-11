"""Build queries.jsonl for the synthetic eval set.

After ingestion (POST /api/images), images get image_ids. We pull them via
GET /api/images, then write queries.jsonl with the (query, relevant_image_ids)
pairs needed by run_eval.py.
"""
import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

API = "http://127.0.0.1:8000"
QUERIES_OUT = Path("/root/autodl-tmp/seg-rag/data/eval/queries.jsonl")

# (query string, expected file_name substring matched against ingested image)
PAIRS = [
    ("a red circle",          "red_circle"),
    ("yellow rectangle",      "yellow_rectangle"),
    ("green triangle",        "green_triangle"),
    ("purple star",           "purple_star"),
    ("orange diamond",        "orange_diamond"),
    ("cyan grid",             "cyan_grid"),
    ("a circular shape",      "red_circle"),       # synonym
    ("rectangular yellow region", "yellow_rectangle"),
]


def fetch_json(path):
    req = Request(API + path, headers={"Accept": "application/json"})
    with urlopen(req, timeout=15) as r:
        return json.load(r)


def main():
    images = fetch_json("/api/images")["items"]
    print(f"got {len(images)} images")
    by_name = {im["file_name"]: im["image_id"] for im in images}
    for k, v in by_name.items():
        print(f"  {k} -> {v}")

    QUERIES_OUT.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with QUERIES_OUT.open("w", encoding="utf-8") as f:
        for query, hint in PAIRS:
            matches = [iid for fn, iid in by_name.items() if hint in fn]
            if not matches:
                print(f"  ! no image matched hint={hint!r} for query={query!r}")
                continue
            row = {
                "query": query,
                "query_type": "general",
                "relevant_image_ids": matches,
                "relevant_region_ids": [],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    print(f"wrote {written} queries to {QUERIES_OUT}")


if __name__ == "__main__":
    main()
