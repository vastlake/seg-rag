"""HTTP client used by the Gradio frontend to call the FastAPI backend.

Centralized in one module so the API base URL, default timeouts, and error
formatting live in one place.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx


def api_base() -> str:
    return os.getenv("SEGRAG_API_BASE", "http://localhost:8000").rstrip("/")


def _client() -> httpx.Client:
    return httpx.Client(base_url=api_base(), timeout=120.0)


def assets_url(path: str | None) -> str | None:
    """Resolve a relative asset URL (``/assets/...``) into an absolute URL."""
    if not path:
        return None
    if path.startswith("http://") or path.startswith("https://"):
        return path
    return f"{api_base()}{path}"


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def upload_files(
    file_paths: list[str],
    *,
    source: str | None = None,
    user_tags: str | None = None,
) -> dict:
    """Upload one or more local files via ``POST /api/images``."""
    if not file_paths:
        return {"image_ids": [], "duplicates": [], "failures": [], "status": "noop"}
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    for fp in file_paths:
        p = Path(fp)
        if not p.exists():
            continue
        files.append(
            (
                "files",
                (p.name, p.read_bytes(), _guess_mime(p.suffix)),
            )
        )
    data: dict[str, str] = {}
    if source:
        data["source"] = source
    if user_tags:
        data["user_tags"] = user_tags
    with _client() as c:
        r = c.post("/api/images", files=files, data=data)
        r.raise_for_status()
        return r.json()


def list_images(limit: int = 100, offset: int = 0) -> dict:
    with _client() as c:
        r = c.get("/api/images", params={"limit": limit, "offset": offset})
        r.raise_for_status()
        return r.json()


def get_image(image_id: str) -> dict:
    with _client() as c:
        r = c.get(f"/api/images/{image_id}")
        r.raise_for_status()
        return r.json()


def delete_image(image_id: str) -> dict:
    with _client() as c:
        r = c.delete(f"/api/images/{image_id}")
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# Search (used in Phase 5)
# ---------------------------------------------------------------------------
def search(
    query: str,
    *,
    top_k: int = 10,
    strategy: str = "hybrid_region",
    filters: dict | None = None,
) -> dict:
    payload = {
        "query": query,
        "top_k": top_k,
        "strategy": strategy,
        "filters": filters or {},
    }
    with _client() as c:
        r = c.post("/api/search", json=payload)
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# Visual image search
# ---------------------------------------------------------------------------
def search_by_image(
    file_path: str,
    *,
    top_k: int = 10,
    mode: str = "hybrid",
    roi: str | None = None,
    filters: str | None = None,
) -> dict:
    """Upload a temporary reference image for visual image/region retrieval."""
    path = Path(file_path)
    data = {"mode": mode, "top_k": str(top_k)}
    if roi:
        data["roi"] = roi
    if filters:
        data["filters"] = filters
    with _client() as c, path.open("rb") as handle:
        response = c.post(
            "/api/search/by-image",
            files={"file": (path.name, handle, _guess_mime(path.suffix))},
            data=data,
        )
        response.raise_for_status()
        return response.json()


def search_by_image_id(
    image_id: str, *, top_k: int = 10, mode: str = "hybrid", exclude_self: bool = True
) -> dict:
    with _client() as c:
        response = c.post(
            f"/api/search/by-image-id/{image_id}",
            json={"top_k": top_k, "mode": mode, "exclude_self": exclude_self},
        )
        response.raise_for_status()
        return response.json()


def search_by_region_id(
    region_id: str, *, top_k: int = 10, mode: str = "hybrid", exclude_self: bool = True
) -> dict:
    with _client() as c:
        response = c.post(
            f"/api/search/by-region-id/{region_id}",
            json={"top_k": top_k, "mode": mode, "exclude_self": exclude_self},
        )
        response.raise_for_status()
        return response.json()


# ---------------------------------------------------------------------------
# QA (used in Phase 6)
# ---------------------------------------------------------------------------
def qa(question: str, *, image_id: str | None = None, top_k: int = 5) -> dict:
    payload: dict = {"question": question, "top_k": top_k}
    if image_id:
        payload["image_id"] = image_id
    with _client() as c:
        r = c.post("/api/qa", json=payload)
        r.raise_for_status()
        return r.json()


def _guess_mime(suffix: str) -> str:
    s = suffix.lower().lstrip(".")
    return {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
        "bmp": "image/bmp",
    }.get(s, "application/octet-stream")
