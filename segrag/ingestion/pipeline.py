"""Image ingestion pipeline.

Glues preprocessing, segmentation, captioning, embedding, and indexing into
``process_image()``. Each adapter is built via ``segrag.factories`` and may
be ``None`` when the corresponding phase is mocked or unavailable; the
pipeline simply skips that step in that case.

Public entry points:
    - ``ingest_file``: end-to-end for a single source file.
    - ``ingest_paths``: batch helper.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from segrag.core.config import get_settings
from segrag.core.exceptions import IngestionError
from segrag.core.ids import new_id
from segrag.core.logging import get_logger
from segrag.db import (
    ImageCreate,
    ImageRepository,
    ImageStatus,
    RegionCreate,
    RegionRepository,
    session_scope,
)
from segrag.ingestion.preprocess import (
    detect_extension,
    file_hash,
    make_thumbnail,
    open_image_oriented,
    save_original,
)

_log = get_logger("segrag.ingestion")


@dataclass
class IngestResult:
    image_id: str
    status: ImageStatus
    is_duplicate: bool = False
    region_count: int = 0
    error: str | None = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
async def ingest_file(
    src_path: str | Path,
    *,
    source: str | None = None,
    user_tags: list[str] | None = None,
    original_name: str | None = None,
) -> IngestResult:
    """Ingest a single file end-to-end.

    Steps:
        1. Compute hash; skip if duplicate.
        2. Copy original; build thumbnail; insert Image row (status=processing).
        3. Run segmenter -> postprocess -> save mask/crop -> insert Regions.
        4. Run captioner / embedder / vector-store upsert (Phase 4).
        5. Mark Image done. Errors mark it failed and re-raise.
    """
    settings = get_settings()
    paths = settings.paths
    paths.ensure()
    user_tags = user_tags or []

    src = Path(src_path)
    if not src.exists():
        raise IngestionError(f"source file not found: {src}")

    # Hash and dedup BEFORE creating any DB rows.
    digest = file_hash(src)
    async with session_scope() as session:
        repo = ImageRepository(session)
        existing = await repo.get_by_hash(digest)
        if existing is not None:
            _log.info("ingest.duplicate", image_id=existing.image_id, src=str(src))
            return IngestResult(
                image_id=existing.image_id,
                status=existing.status,
                is_duplicate=True,
                region_count=len(existing.regions),
            )

    # Allocate ID + copy original + thumbnail (still outside the DB session).
    image_id = new_id("image")
    ext = detect_extension(src)
    dest_image = paths.image_path(image_id, ext)
    save_original(src, dest_image)

    try:
        pil = open_image_oriented(dest_image)
        width, height = pil.size
        thumb_path = paths.thumbnail_path(image_id)
        make_thumbnail(pil, thumb_path)
        pil.close()
    except Exception as e:
        return IngestResult(
            image_id=image_id,
            status=ImageStatus.failed,
            error=str(e),
        )

    # Insert Image row (processing).
    async with session_scope() as session:
        repo = ImageRepository(session)
        await repo.create(
            ImageCreate(
                image_id=image_id,
                file_name=original_name or src.name,
                image_path=str(dest_image),
                thumbnail_path=str(thumb_path),
                width=width,
                height=height,
                file_hash=digest,
                source=source,
                user_tags=user_tags,
            )
        )
        await repo.update_status(image_id, ImageStatus.processing)

    region_count = 0
    error: str | None = None

    try:
        region_count = await _enrich_image(image_id=image_id, image_path=dest_image)
        async with session_scope() as session:
            await ImageRepository(session).update_status(image_id, ImageStatus.done)
    except Exception as e:
        error = str(e)
        _log.exception("ingest.failed", image_id=image_id)
        async with session_scope() as session:
            await ImageRepository(session).update_status(
                image_id, ImageStatus.failed, error=error
            )

    return IngestResult(
        image_id=image_id,
        status=ImageStatus.failed if error else ImageStatus.done,
        region_count=region_count,
        error=error,
    )


async def ingest_paths(
    paths_iter,
    *,
    source: str | None = None,
    user_tags: list[str] | None = None,
) -> list[IngestResult]:
    """Sequentially ingest a list of files (one failure does not abort others)."""
    results: list[IngestResult] = []
    for p in paths_iter:
        try:
            res = await ingest_file(p, source=source, user_tags=user_tags)
        except Exception as e:  # defensive: ingest_file already swallows most errors.
            _log.exception("ingest.batch.unhandled", path=str(p))
            results.append(
                IngestResult(image_id="", status=ImageStatus.failed, error=str(e))
            )
            continue
        results.append(res)
    return results


# ---------------------------------------------------------------------------
# Enrichment (segmentation / caption / embedding / index)
# ---------------------------------------------------------------------------
async def _enrich_image(*, image_id: str, image_path: Path) -> int:
    """Run segmenter -> caption -> embed -> upsert. Returns region count."""
    from segrag import factories

    settings = get_settings()
    paths = settings.paths

    segmenter = factories.build_segmenter(settings)
    captioner = factories.build_captioner(settings)
    text_embedder = factories.build_text_embedder(settings)
    image_embedder = factories.build_image_embedder(settings)
    try:
        vector_store = factories.build_vector_store(settings)
    except Exception as e:
        _log.warning("ingest.vector_store_unavailable", error=str(e))
        vector_store = None

    # ------------------------------------------------------------------
    # Whole-image caption
    # ------------------------------------------------------------------
    global_caption: str | None = None
    global_tags: list[str] = []
    if captioner is not None:
        try:
            res = captioner.caption_image(str(image_path))
            global_caption = res.caption
            global_tags = list(res.tags or [])
            async with session_scope() as session:
                await ImageRepository(session).update_caption(
                    image_id, global_caption, model_version=res.model_version
                )
        except Exception as e:
            _log.warning("ingest.global_caption_failed", error=str(e))

    # ------------------------------------------------------------------
    # Segmentation -> Regions
    # ------------------------------------------------------------------
    region_payloads: list[RegionCreate] = []
    region_caption_map: dict[str, str] = {}
    region_tag_map: dict[str, list[str]] = {}

    if segmenter is not None:
        from segrag.segmentation.postprocess import postprocess_regions, save_crop, save_mask

        try:
            raw = segmenter.segment(str(image_path))
        except Exception as e:
            _log.warning("ingest.segment_failed", error=str(e))
            raw = []

        kept = postprocess_regions(
            raw,
            min_area_ratio=settings.segmentation.min_area_ratio,
            max_area_ratio=settings.segmentation.max_area_ratio,
            iou_threshold=settings.segmentation.nms_iou_threshold,
            max_regions=settings.segmentation.max_regions_per_image,
        )

        from PIL import Image as PILImage

        with PILImage.open(image_path) as pil:
            pil = pil.convert("RGB")
            img_w, img_h = pil.size
            for seg in kept:
                region_id = new_id("region")
                bbox = seg.bbox
                crop_path = paths.crop_path(region_id)
                save_crop(
                    pil,
                    bbox,
                    crop_path,
                    padding_ratio=settings.segmentation.crop_padding_ratio,
                )
                mask_path: str | None = None
                if seg.mask is not None:
                    mp = paths.mask_path(region_id)
                    save_mask(seg.mask, (img_w, img_h), bbox, mp)
                    mask_path = str(mp)

                payloads_position = _bbox_position(bbox, img_w, img_h)

                # Region caption — with position + global context (C+D).
                caption = None
                tags: list[str] = []
                category = None
                if captioner is not None:
                    try:
                        res = captioner.caption_region(
                            str(image_path),
                            str(crop_path),
                            list(bbox),
                            position=payloads_position,
                            global_caption=global_caption or "",
                        )
                        caption = res.caption
                        tags = list(res.tags or [])
                        category = res.category
                    except Exception as e:
                        _log.warning(
                            "ingest.region_caption_failed",
                            region_id=region_id,
                            error=str(e),
                        )

                region_caption_map[region_id] = caption or ""
                region_tag_map[region_id] = tags
                region_payloads.append(
                    RegionCreate(
                        region_id=region_id,
                        image_id=image_id,
                        mask_path=mask_path,
                        crop_path=str(crop_path),
                        bbox=list(bbox),
                        area_ratio=float(seg.area_ratio),
                        confidence=float(seg.confidence) if seg.confidence is not None else None,
                        category=category,
                        caption=caption,
                        tags=tags,
                        position=payloads_position,
                        model_version=getattr(captioner, "model_version", None) if captioner else None,
                    )
                )

    if region_payloads:
        async with session_scope() as session:
            await RegionRepository(session).bulk_create(region_payloads)

    # ------------------------------------------------------------------
    # Embedding + vector index
    # ------------------------------------------------------------------
    if vector_store is not None:
        try:
            _index_image(
                vector_store=vector_store,
                text_embedder=text_embedder,
                image_embedder=image_embedder,
                image_id=image_id,
                image_path=image_path,
                global_caption=global_caption,
                global_tags=global_tags,
                region_payloads=region_payloads,
            )
        except Exception as e:
            _log.warning("ingest.index_failed", error=str(e))

    return len(region_payloads)


def _index_image(
    *,
    vector_store,
    text_embedder,
    image_embedder,
    image_id: str,
    image_path: Path,
    global_caption: str | None,
    global_tags: list[str],
    region_payloads: list[RegionCreate],
) -> None:
    """Upsert image-level and region-level vectors into all 4 collections."""
    # Image-text
    if text_embedder is not None and global_caption:
        vec = text_embedder.embed_texts([global_caption])
        vector_store.upsert(
            collection="image_text",
            ids=[image_id],
            vectors=vec,
            metadatas=[{"image_id": image_id, "tags": ",".join(global_tags)}],
            documents=[global_caption],
        )

    # Image-visual
    if image_embedder is not None:
        try:
            vec = image_embedder.embed_images([str(image_path)])
            vector_store.upsert(
                collection="image_visual",
                ids=[image_id],
                vectors=vec,
                metadatas=[{"image_id": image_id}],
                documents=[image_id],
            )
        except Exception as e:
            _log.warning("ingest.image_visual_failed", error=str(e))

    # Region-text
    if text_embedder is not None and region_payloads:
        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict] = []
        for r in region_payloads:
            text = (r.caption or "").strip()
            if not text and r.tags:
                text = ", ".join(r.tags)
            if not text:
                continue
            ids.append(r.region_id)
            docs.append(text)
            metas.append(
                {
                    "image_id": image_id,
                    "region_id": r.region_id,
                    "tags": ",".join(r.tags or []),
                    "area_ratio": float(r.area_ratio),
                    "position": r.position or "",
                }
            )
        if ids:
            vec = text_embedder.embed_texts(docs)
            vector_store.upsert(
                collection="region_text",
                ids=ids,
                vectors=vec,
                metadatas=metas,
                documents=docs,
            )

    # Region-visual
    if image_embedder is not None and region_payloads:
        ids = [r.region_id for r in region_payloads]
        crops = [r.crop_path for r in region_payloads]
        try:
            vec = image_embedder.embed_images(crops)
            vector_store.upsert(
                collection="region_visual",
                ids=ids,
                vectors=vec,
                metadatas=[
                    {
                        "image_id": image_id,
                        "region_id": rid,
                    }
                    for rid in ids
                ],
                documents=ids,
            )
        except Exception as e:
            _log.warning("ingest.region_visual_failed", error=str(e))


def _bbox_position(bbox, img_w: int, img_h: int) -> str:
    """Coarse positional label (e.g. ``top-left``) used for retrieval boost."""
    x, y, w, h = bbox
    cx = x + w / 2
    cy = y + h / 2
    horiz = "left" if cx < img_w / 3 else "right" if cx > img_w * 2 / 3 else "center"
    vert = "top" if cy < img_h / 3 else "bottom" if cy > img_h * 2 / 3 else "middle"
    if horiz == "center" and vert == "middle":
        return "center"
    return f"{vert}-{horiz}" if horiz != "center" else vert
