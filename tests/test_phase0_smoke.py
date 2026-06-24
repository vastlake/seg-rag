"""Phase 0 smoke tests: app boots, /health works, ID/path utilities behave."""

from __future__ import annotations

from fastapi.testclient import TestClient

from segrag.core.config import load_settings
from segrag.core.ids import is_id, new_id
from segrag.core.paths import PathManager


def test_new_id_format_and_kind() -> None:
    img_id = new_id("image")
    assert img_id.startswith("img_")
    assert is_id(img_id, kind="image")
    assert not is_id(img_id, kind="region")
    assert is_id("reg_01HZABCDEF", kind="region")
    assert not is_id("not-an-id")


def test_path_manager_layout(tmp_path) -> None:
    pm = PathManager(tmp_path)
    pm.ensure()
    for d in (pm.images_dir, pm.thumbnails_dir, pm.masks_dir, pm.crops_dir, pm.indexes_dir):
        assert d.exists() and d.is_dir()
    assert pm.image_path("img_x", "png").name == "img_x.png"
    assert pm.thumbnail_path("img_x").suffix == ".jpg"
    assert pm.mask_path("reg_y").suffix == ".png"
    assert "sqlite" in pm.sqlite_url


def test_default_config_loads() -> None:
    settings = load_settings("configs/default.yaml")
    assert settings.models.segmenter == "mock"
    assert settings.models.captioner == "mock"
    assert settings.retrieval.default_strategy == "hybrid_region"
    assert settings.segmentation.max_regions_per_image == 30


def test_health_endpoint() -> None:
    # Importing here so that any conftest env tweaks have already run.
    from segrag.main import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert body["models"]["segmenter"] == "mock"


def test_stub_endpoints_return_501() -> None:
    from segrag.main import app

    client = TestClient(app)
    # Only tasks stub is still unimplemented
    assert client.get("/api/tasks/fake_task").status_code == 501
