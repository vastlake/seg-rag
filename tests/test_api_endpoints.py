"""Tests for API endpoints: /api/images, /api/search, /api/qa, DELETE cascade.

All tests run with mock adapters (configs/default.yaml), zero GPU dependency.
Uses FastAPI TestClient with an isolated temp DB + Chroma + data dirs.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest_asyncio
from PIL import Image


def _make_test_image(path: Path, w=300, h=200) -> Path:
    img = Image.new("RGB", (w, h), color=(80, 120, 200))
    img.save(str(path), "JPEG")
    return path


@pytest_asyncio.fixture
async def api_client(tmp_path: Path):
    """Provide a TestClient wired to an isolated app instance with seeded data."""
    from segrag.core.config import reset_settings_cache
    from segrag.db import drop_all, init_db, reset_engine
    from segrag.db import init_engine as db_init_engine

    data_dir = tmp_path / "data"
    prev = os.environ.get("SEGRAG_DATA_DIR")
    os.environ["SEGRAG_DATA_DIR"] = str(data_dir)
    reset_settings_cache()

    from segrag.core.config import get_settings
    settings = get_settings()
    settings.paths.ensure()

    # Wipe any prior engine, then let lifespan re-init with our isolated path.
    try:
        await reset_engine()
    except Exception:
        pass
    db_init_engine(settings.database_url)
    await init_db()

    from fastapi.testclient import TestClient

    from segrag.main import create_app

    app = create_app()

    with TestClient(app) as client:
        # Seed one image via upload so search / QA have data to hit.
        img = _make_test_image(tmp_path / "seed.jpg")
        with open(img, "rb") as f:
            resp = client.post(
                "/api/images",
                files=[("files", ("seed.jpg", f, "image/jpeg"))],
                data={"source": "test", "user_tags": "demo,blue"},
            )
        assert resp.status_code == 202, resp.text
        payload = resp.json()
        assert payload["image_ids"], "upload must produce at least one image_id"
        image_id = payload["image_ids"][0]

        yield {
            "client": client,
            "image_id": image_id,
            "seed_path": str(img),
        }

    await drop_all()
    await reset_engine()
    if prev is None:
        os.environ.pop("SEGRAG_DATA_DIR", None)
    else:
        os.environ["SEGRAG_DATA_DIR"] = prev
    reset_settings_cache()


# =============================================================================
# GET /api/images
# =============================================================================
def test_list_images_returns_items(api_client):
    client = api_client["client"]
    resp = client.get("/api/images")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] >= 1
    assert len(body["items"]) >= 1
    item = body["items"][0]
    assert item["image_id"].startswith("img_")
    assert item["status"] == "done"
    assert item["region_count"] >= 3  # Mock segmenter 3x2 grid + center


def test_get_image_detail(api_client):
    client = api_client["client"]
    image_id = api_client["image_id"]
    resp = client.get(f"/api/images/{image_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["image_id"] == image_id
    assert body["global_caption"] is not None
    assert len(body["regions"]) >= 3
    reg = body["regions"][0]
    assert reg["region_id"].startswith("reg_")
    assert len(reg["bbox"]) == 4
    assert reg["caption"] is not None
    assert reg["crop_url"] is not None


def test_get_image_not_found(api_client):
    client = api_client["client"]
    resp = client.get("/api/images/img_nonexistent")
    assert resp.status_code == 404


# =============================================================================
# POST /api/search
# =============================================================================
def test_search_returns_results(api_client):
    client = api_client["client"]
    resp = client.post("/api/search", json={"query": "blue", "top_k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "blue"
    assert body["strategy"] == "hybrid_region"
    assert len(body["results"]) >= 1
    r = body["results"][0]
    assert r["image_id"].startswith("img_")
    assert "score" in r
    assert 0.0 <= r["score"] <= 1.0
    assert "caption" in r
    assert "reason" in r


def test_search_strategies(api_client):
    """All three strategies should return 200."""
    client = api_client["client"]
    for strategy in ("image_only", "region_only", "hybrid_region"):
        resp = client.post(
            "/api/search",
            json={"query": "blue", "top_k": 5, "strategy": strategy},
        )
        assert resp.status_code == 200, f"strategy={strategy} failed: {resp.text}"


def test_search_respects_top_k(api_client):
    client = api_client["client"]
    resp = client.post("/api/search", json={"query": "blue", "top_k": 3})
    assert len(resp.json()["results"]) <= 3


def test_search_empty_query_handled(api_client):
    """Empty query should not 500."""
    client = api_client["client"]
    resp = client.post("/api/search", json={"query": "", "top_k": 5})
    assert resp.status_code in (200, 422)


# =============================================================================
# POST /api/qa
# =============================================================================
def test_qa_returns_answer_and_citations(api_client):
    client = api_client["client"]
    resp = client.post("/api/qa", json={"question": "what is in this imagex", "top_k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["answer"]) > 0
    assert len(body["citations"]) >= 1
    c = body["citations"][0]
    assert c["image_id"].startswith("img_")
    assert "caption" in c
    assert "reason" in c


def test_qa_empty_question(api_client):
    """Empty question should not crash."""
    client = api_client["client"]
    resp = client.post("/api/qa", json={"question": "", "top_k": 3})
    assert resp.status_code in (200, 422)


def test_qa_scoped_to_image(api_client):
    """QA with image_id filter should only use that image's regions."""
    client = api_client["client"]
    image_id = api_client["image_id"]
    resp = client.post(
        "/api/qa",
        json={"question": "what is thisx", "image_id": image_id, "top_k": 3},
    )
    assert resp.status_code == 200


# =============================================================================
# DELETE /api/images/{id}
# =============================================================================
def test_delete_image_cascade(api_client):
    client = api_client["client"]
    image_id = api_client["image_id"]

    # Verify it exists
    assert client.get(f"/api/images/{image_id}").status_code == 200

    # Delete
    resp = client.delete(f"/api/images/{image_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["deleted"] is True
    assert body["image_id"] == image_id
    assert body["region_count"] >= 1

    # Should be gone
    assert client.get(f"/api/images/{image_id}").status_code == 404


def test_delete_nonexistent(api_client):
    client = api_client["client"]
    resp = client.delete("/api/images/img_fake_000000")
    assert resp.status_code == 404


# =============================================================================
# POST /api/search/by-image
# =============================================================================
def test_image_search_uploaded_reference_returns_visual_matches(api_client):
    client = api_client["client"]
    with open(api_client["seed_path"], "rb") as handle:
        response = client.post(
            "/api/search/by-image",
            files={"file": ("reference.jpg", handle, "image/jpeg")},
            data={"mode": "hybrid", "top_k": "5"},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["query"]["kind"] == "uploaded_image"
    assert body["mode"] == "hybrid"
    assert body["results"]
    assert body["results"][0]["image_id"] == api_client["image_id"]
    assert body["results"][0]["match_type"] in {"image_visual", "region_visual"}


def test_image_search_accepts_roi(api_client):
    client = api_client["client"]
    with open(api_client["seed_path"], "rb") as handle:
        response = client.post(
            "/api/search/by-image",
            files={"file": ("reference.jpg", handle, "image/jpeg")},
            data={"mode": "region", "top_k": "5", "roi": "[0, 0, 100, 100]"},
        )
    assert response.status_code == 200, response.text
    assert response.json()["query"]["roi"] == [0, 0, 100, 100]


def test_image_search_rejects_unknown_mode(api_client):
    client = api_client["client"]
    with open(api_client["seed_path"], "rb") as handle:
        response = client.post(
            "/api/search/by-image",
            files={"file": ("reference.jpg", handle, "image/jpeg")},
            data={"mode": "invalid", "top_k": "5"},
        )
    assert response.status_code == 422


def test_stored_image_visual_search_endpoint(api_client):
    client = api_client["client"]
    response = client.post(
        f"/api/search/by-image-id/{api_client['image_id']}",
        json={"mode": "hybrid", "top_k": 5},
    )
    assert response.status_code == 200, response.text
    assert response.json()["query"]["kind"] == "stored_image"


def test_stored_region_visual_search_endpoint(api_client):
    client = api_client["client"]
    detail = client.get(f"/api/images/{api_client['image_id']}").json()
    region_id = detail["regions"][0]["region_id"]
    response = client.post(
        f"/api/search/by-region-id/{region_id}",
        json={"mode": "region", "top_k": 5},
    )
    assert response.status_code == 200, response.text
    assert response.json()["query"]["kind"] == "stored_region"
