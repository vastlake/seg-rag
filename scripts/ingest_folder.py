"""Batch ingest a folder of images into Seg-RAG.

Usage:
    python scripts/ingest_folder.py --input ./sample_images --source course_material
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Allow running as a script without installing.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from segrag.core.config import get_settings
from segrag.core.logging import get_logger, setup_logging
from segrag.db import init_db, init_engine, reset_engine
from segrag.ingestion.pipeline import ingest_paths
from segrag.ingestion.preprocess import SUPPORTED_EXTENSIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest a folder of images into Seg-RAG.")
    parser.add_argument("--input", required=True, help="folder of images to ingest")
    parser.add_argument("--source", default=None, help="logical source label (e.g. course_material)")
    parser.add_argument("--tags", default="", help="comma-separated user tags applied to every image")
    parser.add_argument("--limit", type=int, default=0, help="stop after N images (0 = no limit)")
    return parser.parse_args()


def collect_images(folder: Path, *, limit: int = 0) -> list[Path]:
    found = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            found.append(p)
            if limit and len(found) >= limit:
                break
    return found


async def main_async() -> int:
    setup_logging()
    log = get_logger("scripts.ingest_folder")
    args = parse_args()

    folder = Path(args.input).expanduser().resolve()
    if not folder.exists():
        log.error("input.missing", path=str(folder))
        return 1

    settings = get_settings()
    settings.paths.ensure()
    init_engine(settings.database_url)
    await init_db()

    images = collect_images(folder, limit=args.limit)
    if not images:
        log.warning("ingest.no_images", path=str(folder))
        return 0

    log.info("ingest.start", count=len(images))
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    results = await ingest_paths(images, source=args.source, user_tags=tags)

    ok = sum(1 for r in results if r.status.value == "done")
    dup = sum(1 for r in results if r.is_duplicate)
    fail = sum(1 for r in results if r.error)
    log.info("ingest.done", ok=ok, duplicates=dup, failed=fail, total=len(results))

    await reset_engine()
    return 0 if fail == 0 else 2


def main() -> None:
    raise SystemExit(asyncio.run(main_async()))


if __name__ == "__main__":
    main()
