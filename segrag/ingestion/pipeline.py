"""Image ingestion pipeline with semantic-document indexing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from segrag.core.config import get_settings
from segrag.core.exceptions import IngestionError
from segrag.core.ids import new_id
from segrag.core.logging import get_logger
from segrag.db import ImageCreate, ImageRepository, ImageStatus, RegionCreate, RegionRepository, session_scope
from segrag.ingestion.preprocess import detect_extension, file_hash, make_thumbnail, open_image_oriented, save_original

_log = get_logger("segrag.ingestion")


@dataclass
class IngestResult:
    image_id: str
    status: ImageStatus
    is_duplicate: bool = False
    region_count: int = 0
    error: str | None = None


async def ingest_file(
    src_path: str | Path,
    *,
    source: str | None = None,
    user_tags: list[str] | None = None,
    original_name: str | None = None,
) -> IngestResult:
    """Store an image, derive region semantics, and index search documents."""
    settings = get_settings()
    paths = settings.paths
    paths.ensure()
    user_tags = user_tags or []
    src = Path(src_path)
    if not src.exists():
        raise IngestionError(f"source file not found: {src}")

    digest = file_hash(src)
    async with session_scope() as session:
        existing = await ImageRepository(session).get_by_hash(digest)
        if existing is not None:
            _log.info("ingest.duplicate", image_id=existing.image_id, src=str(src))
            return IngestResult(existing.image_id, existing.status, True, len(existing.regions))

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
    except Exception as exc:
        return IngestResult(image_id, ImageStatus.failed, error=str(exc))

    async with session_scope() as session:
        repo = ImageRepository(session)
        await repo.create(ImageCreate(
            image_id=image_id,
            file_name=original_name or src.name,
            image_path=str(dest_image),
            thumbnail_path=str(thumb_path),
            width=width,
            height=height,
            file_hash=digest,
            source=source,
            user_tags=user_tags,
        ))
        await repo.update_status(image_id, ImageStatus.processing)

    try:
        region_count = await _enrich_image(
            image_id=image_id,
            image_path=dest_image,
            source=source,
            user_tags=user_tags,
        )
        async with session_scope() as session:
            await ImageRepository(session).update_status(image_id, ImageStatus.done)
        return IngestResult(image_id, ImageStatus.done, region_count=region_count)
    except Exception as exc:
        error = str(exc)
        _log.exception("ingest.failed", image_id=image_id)
        async with session_scope() as session:
            await ImageRepository(session).update_status(image_id, ImageStatus.failed, error=error)
        return IngestResult(image_id, ImageStatus.failed, error=error)


async def ingest_paths(paths_iter, *, source: str | None = None, user_tags: list[str] | None = None) -> list[IngestResult]:
    results: list[IngestResult] = []
    for path in paths_iter:
        try:
            results.append(await ingest_file(path, source=source, user_tags=user_tags))
        except Exception as exc:
            _log.exception("ingest.batch.unhandled", path=str(path))
            results.append(IngestResult("", ImageStatus.failed, error=str(exc)))
    return results


async def _enrich_image(
    *,
    image_id: str,
    image_path: Path,
    source: str | None,
    user_tags: list[str],
) -> int:
    """Create whole-image and region semantics, then index the same documents twice."""
    from segrag import factories
    from segrag.segmentation.postprocess import postprocess_regions, save_crop, save_mask
    from segrag.segmentation.text_merge import merge_text_regions

    settings = get_settings()
    paths = settings.paths
    segmenter = factories.build_segmenter(settings)
    captioner = factories.build_captioner(settings)
    text_embedder = factories.build_text_embedder(settings)
    image_embedder = factories.build_image_embedder(settings)
    try:
        vector_store = factories.build_vector_store(settings)
    except Exception as exc:
        _log.warning("ingest.vector_store_unavailable", error=str(exc))
        vector_store = None
    try:
        lexical_store = factories.build_lexical_store(settings) if settings.retrieval.enable_lexical else None
    except Exception as exc:
        _log.warning("ingest.lexical_store_unavailable", error=str(exc))
        lexical_store = None

    global_caption: str | None = None
    global_tags: list[str] = []
    global_attributes: dict = {}
    if captioner is not None:
        try:
            result = captioner.caption_image(str(image_path))
            global_caption = result.caption
            global_tags = list(result.tags or [])
            global_attributes = dict(result.attributes or {})
            async with session_scope() as session:
                await ImageRepository(session).update_caption(
                    image_id,
                    global_caption,
                    model_version=result.model_version,
                    semantic_attributes=global_attributes,
                )
        except Exception as exc:
            _log.warning("ingest.global_caption_failed", error=str(exc))

    region_payloads: list[RegionCreate] = []
    if segmenter is not None:
        try:
            raw_regions = segmenter.segment(str(image_path))
        except Exception as exc:
            _log.warning("ingest.segment_failed", error=str(exc))
            raw_regions = []
        kept = postprocess_regions(
            raw_regions,
            min_area_ratio=settings.segmentation.min_area_ratio,
            max_area_ratio=settings.segmentation.max_area_ratio,
            iou_threshold=settings.segmentation.nms_iou_threshold,
            max_regions=settings.segmentation.max_regions_per_image,
            containment_threshold=settings.segmentation.containment_threshold,
            cluster_iou_threshold=settings.segmentation.cluster_iou_threshold,
            max_regions_per_cluster=settings.segmentation.max_regions_per_cluster,
        )
        from PIL import Image as PILImage
        with PILImage.open(image_path) as pil:
            pil = pil.convert("RGB")
            img_w, img_h = pil.size
            for segmentation in kept:
                region_id = new_id("region")
                bbox = segmentation.bbox
                crop_path = paths.crop_path(region_id)
                save_crop(pil, bbox, crop_path, padding_ratio=settings.segmentation.crop_padding_ratio)
                mask_path: str | None = None
                if segmentation.mask is not None:
                    mask = paths.mask_path(region_id)
                    save_mask(segmentation.mask, (img_w, img_h), bbox, mask)
                    mask_path = str(mask)

                caption = None
                tags: list[str] = []
                category = None
                attributes: dict = {}
                model_version = None
                if captioner is not None:
                    try:
                        result = captioner.caption_region(
                            str(image_path),
                                str(crop_path),
                                list(bbox),
                                position=_bbox_position(bbox, img_w, img_h),
                                global_caption=global_caption or "",
                        )
                        caption = result.caption
                        tags = list(result.tags or [])
                        category = result.category
                        attributes = dict(result.attributes or {})
                        model_version = result.model_version
                    except Exception as exc:
                        _log.warning("ingest.region_caption_failed", region_id=region_id, error=str(exc))
                region_payloads.append(RegionCreate(
                    region_id=region_id,
                    image_id=image_id,
                    mask_path=mask_path,
                    crop_path=str(crop_path),
                    bbox=list(bbox),
                    area_ratio=float(segmentation.area_ratio),
                    confidence=float(segmentation.confidence) if segmentation.confidence is not None else None,
                    category=category,
                    caption=caption,
                    tags=tags,
                    visual_attributes=attributes,
                    position=_bbox_position(bbox, img_w, img_h),
                    model_version=model_version,
                ))

    # ── Text-region merging: group fragmented letter regions into words ──
    if region_payloads and captioner is not None:
        try:
            region_payloads = merge_text_regions(
                region_payloads,
                image_path=image_path,
                captioner=captioner,
                paths=paths,
                img_w=img_w,
                img_h=img_h,
                global_caption=global_caption or "",
            )
        except Exception as exc:
            _log.warning("ingest.text_merge_failed", error=str(exc))

    if region_payloads:
        async with session_scope() as session:
            await RegionRepository(session).bulk_create(region_payloads)

    if vector_store is not None or lexical_store is not None:
        _index_image(
            vector_store=vector_store,
            lexical_store=lexical_store,
            text_embedder=text_embedder,
            image_embedder=image_embedder,
            image_id=image_id,
            image_path=image_path,
            global_caption=global_caption,
            global_tags=global_tags,
            global_attributes=global_attributes,
            source=source,
            user_tags=user_tags,
            region_payloads=region_payloads,
        )
    return len(region_payloads)


def _index_image(
    *,
    vector_store,
    lexical_store,
    text_embedder,
    image_embedder,
    image_id: str,
    image_path: Path,
    global_caption: str | None,
    global_tags: list[str],
    global_attributes: dict,
    source: str | None,
    user_tags: list[str],
    region_payloads: list[RegionCreate],
    index_visual: bool = True,
) -> None:
    """Index one canonical semantic document in dense and lexical stores."""
    from segrag.retrieval.semantic_documents import (
        build_image_search_document,
        build_region_search_document,
        metadata_terms,
    )

    image_document = build_image_search_document(
        caption=global_caption,
        attributes=global_attributes,
        tags=global_tags,
        source=source,
        user_tags=user_tags,
    )
    image_metadata = {
        "image_id": image_id,
        "region_id": "",
        "tags": ",".join(global_tags),
        "source": source or "",
        **metadata_terms(global_attributes),
    }
    if global_caption or global_tags:
        if text_embedder is not None and vector_store is not None:
            vectors = text_embedder.embed_texts([image_document])
            vector_store.upsert("image_text", [image_id], vectors, [image_metadata], [image_document])
        if lexical_store is not None:
            lexical_store.upsert("image_text", [image_id], [image_document], [image_metadata])

    region_ids: list[str] = []
    region_documents: list[str] = []
    region_metadata: list[dict] = []
    for region in region_payloads:
        document = build_region_search_document(
            caption=region.caption,
            attributes=region.visual_attributes,
            tags=region.tags,
            category=region.category,
            position=region.position,
            image_context=global_caption,
            source=source,
            user_tags=user_tags,
        )
        if not (region.caption or region.tags or region.visual_attributes):
            continue
        region_ids.append(region.region_id)
        region_documents.append(document)
        region_metadata.append({
            "image_id": image_id,
            "region_id": region.region_id,
            "tags": ",".join(region.tags or []),
            "source": source or "",
            "position": region.position or "",
            "area_ratio": float(region.area_ratio),
            **metadata_terms(region.visual_attributes),
        })
    if region_ids:
        if text_embedder is not None and vector_store is not None:
            vectors = text_embedder.embed_texts(region_documents)
            vector_store.upsert("region_text", region_ids, vectors, region_metadata, region_documents)
        if lexical_store is not None:
            lexical_store.upsert("region_text", region_ids, region_documents, region_metadata)

    # Visual vectors remain useful for future image-to-image search. They are
    # deliberately not queried with a BGE text vector by HybridRetriever.
    if image_embedder is not None and vector_store is not None:
        try:
            vectors = image_embedder.embed_images([str(image_path)])
            vector_store.upsert("image_visual", [image_id], vectors, [{"image_id": image_id}], [image_id])
        except Exception as exc:
            _log.warning("ingest.image_visual_failed", error=str(exc))
        if region_payloads:
            ids = [region.region_id for region in region_payloads]
            crops = [region.crop_path for region in region_payloads]
            try:
                vectors = image_embedder.embed_images(crops)
                vector_store.upsert(
                    "region_visual", ids, vectors,
                    [{"image_id": image_id, "region_id": region_id} for region_id in ids], ids,
                )
            except Exception as exc:
                _log.warning("ingest.region_visual_failed", error=str(exc))


def _bbox_position(bbox, img_w: int, img_h: int) -> str:
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    horiz = "left" if cx < img_w / 3 else "right" if cx > img_w * 2 / 3 else "center"
    vert = "top" if cy < img_h / 3 else "bottom" if cy > img_h * 2 / 3 else "middle"
    if horiz == "center" and vert == "middle":
        return "center"
    return f"{vert}-{horiz}" if horiz != "center" else vert
