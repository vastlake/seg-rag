"""Backfill structured semantics and text indexes for existing assets.

This keeps original files, image IDs, existing SAM2 regions, and visual
vectors. It only refreshes image/region semantic annotations plus BGE and
FTS5 text indexes.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import select

from segrag import factories
from segrag.core.config import get_settings
from segrag.core.logging import get_logger, setup_logging
from segrag.db import (
    Image,
    ImageStatus,
    RegionCreate,
    RegionRepository,
    init_db,
    init_engine,
    reset_engine,
    session_scope,
)
from segrag.ingestion.pipeline import _index_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill semantic retrieval documents for existing assets.")
    parser.add_argument("--image-id", action="append", default=[], help="process one image ID; repeatable")
    parser.add_argument("--limit", type=int, default=0, help="maximum images to process (0 means all)")
    parser.add_argument("--dry-run", action="store_true", help="report selected images without loading models or writing")
    return parser.parse_args()


def _region_payload(region) -> RegionCreate:
    return RegionCreate(
        region_id=region.region_id,
        image_id=region.image_id,
        mask_path=region.mask_path,
        crop_path=region.crop_path,
        bbox=list(region.bbox),
        area_ratio=float(region.area_ratio),
        confidence=region.confidence,
        category=region.category,
        caption=region.caption,
        tags=list(region.tags or []),
        visual_attributes=dict(region.visual_attributes or {}),
        position=region.position,
        model_version=region.model_version,
    )


async def _select_images(args: argparse.Namespace) -> list[Image]:
    async with session_scope() as session:
        statement = select(Image).where(Image.status == ImageStatus.done).order_by(Image.created_at.asc())
        if args.image_id:
            statement = statement.where(Image.image_id.in_(args.image_id))
        if args.limit:
            statement = statement.limit(args.limit)
        return list((await session.execute(statement)).scalars().all())


async def _backfill_one(image_id: str, *, captioner, text_embedder, vector_store, lexical_store) -> tuple[int, str]:
    async with session_scope() as session:
        image = await session.get(Image, image_id)
        if image is None:
            return 0, "missing"
        image_path = Path(image.image_path)
        if not image_path.exists():
            return 0, f"missing_original:{image_path}"

        global_result = captioner.caption_image(str(image_path))
        image.global_caption = global_result.caption
        image.semantic_attributes = dict(global_result.attributes or {})
        image.model_version = global_result.model_version

        regions = await RegionRepository(session).list_for_image(image_id)
        refreshed: list[RegionCreate] = []
        for region in regions:
            crop_path = Path(region.crop_path)
            if not crop_path.exists():
                continue
            result = captioner.caption_region(
                str(image_path),
                str(crop_path),
                list(region.bbox),
                position=region.position or "",
                global_caption=global_result.caption,
            )
            region.caption = result.caption
            region.tags = list(result.tags or [])
            region.category = result.category
            region.visual_attributes = dict(result.attributes or {})
            region.model_version = result.model_version
            refreshed.append(_region_payload(region))
        await session.flush()

        # Replace only semantic/text channels; preserve visual vectors.
        vector_store.delete("image_text", [image_id])
        if regions:
            vector_store.delete("region_text", [region.region_id for region in regions])
        lexical_store.delete("image_text", [image_id])
        if regions:
            lexical_store.delete("region_text", [region.region_id for region in regions])
        _index_image(
            vector_store=vector_store,
            lexical_store=lexical_store,
            text_embedder=text_embedder,
            image_embedder=None,
            image_id=image.image_id,
            image_path=image_path,
            global_caption=image.global_caption,
            global_tags=list(global_result.tags or []),
            global_attributes=dict(image.semantic_attributes or {}),
            source=image.source,
            user_tags=list(image.user_tags or []),
            region_payloads=refreshed,
            index_visual=False,
        )
        return len(refreshed), "ok"


async def main_async() -> int:
    setup_logging()
    log = get_logger("scripts.reindex_semantic_assets")
    args = parse_args()
    settings = get_settings()
    settings.paths.ensure()
    init_engine(settings.database_url)
    await init_db()
    images = await _select_images(args)
    log.info("semantic_backfill.selected", count=len(images), dry_run=args.dry_run)
    if args.dry_run:
        for image in images:
            print(f"{image.image_id}	{image.file_name}	{image.image_path}")
        await reset_engine()
        return 0
    if not images:
        await reset_engine()
        return 0

    captioner = factories.build_captioner(settings)
    text_embedder = factories.build_text_embedder(settings)
    vector_store = factories.build_vector_store(settings)
    lexical_store = factories.build_lexical_store(settings)
    if captioner is None or text_embedder is None:
        raise RuntimeError("captioner and text_embedder are required for semantic backfill")

    succeeded = 0
    failed = 0
    for image in images:
        try:
            regions, status = await _backfill_one(
                image.image_id,
                captioner=captioner,
                text_embedder=text_embedder,
                vector_store=vector_store,
                lexical_store=lexical_store,
            )
            if status == "ok":
                succeeded += 1
                log.info("semantic_backfill.done", image_id=image.image_id, regions=regions)
            else:
                failed += 1
                log.warning("semantic_backfill.skipped", image_id=image.image_id, reason=status)
        except Exception as exc:
            failed += 1
            log.exception("semantic_backfill.failed", image_id=image.image_id, error=str(exc))
    await reset_engine()
    log.info("semantic_backfill.summary", succeeded=succeeded, failed=failed, total=len(images))
    return 0 if failed == 0 else 2


def main() -> None:
    raise SystemExit(asyncio.run(main_async()))


if __name__ == "__main__":
    main()
