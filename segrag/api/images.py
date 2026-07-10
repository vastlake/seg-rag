"""Images API: upload, list, detail.

Synchronous ingestion in MVP — the spec allows this and it keeps wiring
simple. If batches grow large, swap ``ingest_file`` for an async task queue
without changing the route shape.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from segrag.core.config import get_settings
from segrag.core.logging import get_logger
from segrag.db import (
    ImageRepository,
    RegionRepository,
    get_db,
)
from segrag.ingestion.pipeline import ingest_file

router = APIRouter(prefix="/api/images", tags=["images"])
_log = get_logger("segrag.api.images")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _image_url(image_id: str, ext: str = "jpg") -> str:
    return f"/assets/images/{image_id}.{ext}"


def _thumbnail_url(image_id: str | None) -> str | None:
    if not image_id:
        return None
    return f"/assets/thumbnails/{image_id}.jpg"


def _crop_url(region_id: str) -> str:
    return f"/assets/crops/{region_id}.jpg"


def _mask_url(region_id: str | None) -> str | None:
    if not region_id:
        return None
    return f"/assets/masks/{region_id}.png"


def _ext_from_path(p: str | None, default: str = "jpg") -> str:
    if not p:
        return default
    suf = Path(p).suffix.lstrip(".").lower()
    return suf or default


def _parse_user_tags(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [t.strip() for t in raw.split(",") if t.strip()]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def upload_images(
    files: list[UploadFile] = File(...),
    source: str | None = Form(default=None),
    user_tags: str | None = Form(default=None),
) -> dict[str, Any]:
    """Upload one or more images and ingest synchronously.

    The MVP runs ingestion inline because mock adapters are fast. The route
    still returns ``202 Accepted`` so the API contract leaves room for
    background processing later.
    """
    if not files:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "no files uploaded")

    tags = _parse_user_tags(user_tags)
    image_ids: list[str] = []
    duplicates: list[str] = []
    failures: list[dict[str, str]] = []

    for upload in files:
        # Persist to a temp file so the pipeline (which expects a path) can
        # hash, sniff size, and copy without seeking through SpooledTemporaryFile.
        suffix = Path(upload.filename or "").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            data = await upload.read()
            tmp.write(data)

        try:
            res = await ingest_file(tmp_path, source=source, user_tags=tags, original_name=upload.filename)
            image_ids.append(res.image_id)
            if res.is_duplicate:
                duplicates.append(res.image_id)
            if res.error:
                failures.append({"file": upload.filename or "", "error": res.error})
        except Exception as e:
            _log.exception("api.upload_failed", filename=upload.filename)
            failures.append({"file": upload.filename or "", "error": str(e)})
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    return {
        "image_ids": image_ids,
        "duplicates": duplicates,
        "failures": failures,
        "status": "accepted",
    }


@router.get("")
async def list_images(
    limit: int = 100,
    offset: int = 0,
    source: str | None = None,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    repo = ImageRepository(session)
    images = await repo.list(limit=limit, offset=offset, source=source)
    region_repo = RegionRepository(session)

    items = []
    for img in images:
        region_count = await region_repo.count_for_image(img.image_id)
        ext = _ext_from_path(img.image_path)
        items.append(
            {
                "image_id": img.image_id,
                "file_name": img.file_name,
                "thumbnail_url": _thumbnail_url(img.image_id),
                "image_url": _image_url(img.image_id, ext),
                "global_caption": img.global_caption,
                "status": img.status.value,
                "source": img.source,
                "user_tags": img.user_tags,
                "width": img.width,
                "height": img.height,
                "region_count": region_count,
                "error_message": img.error_message,
                "created_at": img.created_at.isoformat() if img.created_at else None,
            }
        )

    total = await repo.count()
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{image_id}")
async def get_image(
    image_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    repo = ImageRepository(session)
    img = await repo.get(image_id)
    if img is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"image {image_id} not found")

    region_repo = RegionRepository(session)
    regions = await region_repo.list_for_image(image_id)
    ext = _ext_from_path(img.image_path)

    return {
        "image_id": img.image_id,
        "file_name": img.file_name,
        "image_url": _image_url(img.image_id, ext),
        "thumbnail_url": _thumbnail_url(img.image_id),
        "width": img.width,
        "height": img.height,
        "global_caption": img.global_caption,
        "status": img.status.value,
        "source": img.source,
        "user_tags": img.user_tags,
        "model_version": img.model_version,
        "error_message": img.error_message,
        "created_at": img.created_at.isoformat() if img.created_at else None,
        "regions": [
            {
                "region_id": r.region_id,
                "bbox": r.bbox,
                "area_ratio": r.area_ratio,
                "confidence": r.confidence,
                "category": r.category,
                "caption": r.caption,
                "tags": r.tags,
                "position": r.position,
                "crop_url": _crop_url(r.region_id),
                "mask_url": _mask_url(r.region_id) if r.mask_path else None,
            }
            for r in regions
        ],
    }


@router.delete("/{image_id}")
async def delete_image(
    image_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Delete image + cascade regions + remove vectors from all collections."""
    repo = ImageRepository(session)
    region_repo = RegionRepository(session)
    img = await repo.get(image_id)
    if img is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"image {image_id} not found")

    region_ids = [r.region_id for r in await region_repo.list_for_image(image_id)]
    await repo.delete(image_id)

    # Best-effort vector cleanup; do not fail the request if vector store breaks.
    try:
        from segrag import factories

        settings = get_settings()
        store = factories.build_vector_store(settings)
        store.delete("image_text", [image_id])
        store.delete("image_visual", [image_id])
        if region_ids:
            store.delete("region_text", region_ids)
            store.delete("region_visual", region_ids)
        if settings.retrieval.enable_lexical:
            lexical_store = factories.build_lexical_store(settings)
            lexical_store.delete("image_text", [image_id])
            if region_ids:
                lexical_store.delete("region_text", region_ids)
    except Exception as e:
        _log.warning("api.delete.vector_cleanup_failed", error=str(e))

    # Best-effort file cleanup. Schemas keep paths so deletion is straightforward.
    await asyncio.to_thread(_cleanup_files, img.image_path, img.thumbnail_path, region_ids)
    return {"image_id": image_id, "deleted": True, "region_count": len(region_ids)}


def _cleanup_files(image_path: str | None, thumb_path: str | None, region_ids: list[str]) -> None:
    settings = get_settings()
    paths = settings.paths
    for p in (image_path, thumb_path):
        if p:
            try:
                Path(p).unlink(missing_ok=True)
            except Exception:
                pass
    for rid in region_ids:
        for p in (paths.crop_path(rid), paths.mask_path(rid)):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
