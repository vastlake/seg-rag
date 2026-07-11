"""Rebuild the image_visual and region_visual Chroma collections from stored assets.

Run from the project root, for example:
    SEGRAG_CONFIG=configs/gpu.yaml /root/autodl-tmp/seg-rag/.venv/bin/python scripts/rebuild_visual_index.py
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild visual Chroma collections from image and crop artifacts")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="0 means all done images")
    return parser.parse_args()


async def main_async() -> int:
    from segrag.core.config import get_settings
    from segrag.db import (
        ImageRepository,
        ImageStatus,
        RegionRepository,
        init_db,
        init_engine,
        session_scope,
    )

    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    settings = get_settings()
    settings.paths.ensure()
    init_engine(settings.database_url)
    await init_db()

    from segrag import factories

    store = factories.build_vector_store(settings)
    embedder = factories.build_image_embedder(settings)
    limit = args.limit or 100_000
    async with session_scope() as session:
        images = list(await ImageRepository(session).list(status=ImageStatus.done, limit=limit))
        image_rows = [(image.image_id, image.image_path) for image in images]
        region_rows = []
        for image in images:
            for region in await RegionRepository(session).list_for_image(image.image_id):
                region_rows.append((region.region_id, region.image_id, region.crop_path))

    indexed_images, skipped_images = _rebuild_images(store, embedder, image_rows, args.batch_size)
    indexed_regions, skipped_regions = _rebuild_regions(store, embedder, region_rows, args.batch_size)
    print({
        "indexed_images": indexed_images,
        "skipped_images": skipped_images,
        "indexed_regions": indexed_regions,
        "skipped_regions": skipped_regions,
        "image_visual_count": store.count("image_visual"),
        "region_visual_count": store.count("region_visual"),
    })
    return 0


def _rebuild_images(store, embedder, rows: list[tuple[str, str]], batch_size: int) -> tuple[int, int]:
    indexed = skipped = 0
    for batch in _batches(rows, batch_size):
        valid = [(image_id, path) for image_id, path in batch if Path(path).is_file()]
        skipped += len(batch) - len(valid)
        if not valid:
            continue
        vectors = embedder.embed_images([path for _, path in valid])
        ids = [image_id for image_id, _ in valid]
        store.upsert(
            "image_visual", ids, vectors,
            [{"image_id": image_id, "encoder": type(embedder).__name__} for image_id in ids],
            ids,
        )
        indexed += len(valid)
    return indexed, skipped


def _rebuild_regions(store, embedder, rows: list[tuple[str, str, str]], batch_size: int) -> tuple[int, int]:
    indexed = skipped = 0
    for batch in _batches(rows, batch_size):
        valid = [(region_id, image_id, path) for region_id, image_id, path in batch if Path(path).is_file()]
        skipped += len(batch) - len(valid)
        if not valid:
            continue
        vectors = embedder.embed_images([path for _, _, path in valid])
        ids = [region_id for region_id, _, _ in valid]
        store.upsert(
            "region_visual", ids, vectors,
            [
                {"image_id": image_id, "region_id": region_id, "encoder": type(embedder).__name__}
                for region_id, image_id, _ in valid
            ],
            ids,
        )
        indexed += len(valid)
    return indexed, skipped


def _batches(rows, size: int):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async()))
