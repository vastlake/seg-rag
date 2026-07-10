"""Centralized path generation for all on-disk artifacts.

All filesystem paths are derived from the data directory in Settings,
so flipping configs (default vs gpu) does not require touching call sites.
"""

from __future__ import annotations

from pathlib import Path


class PathManager:
    """Single source of truth for filesystem layout under ``data/``."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "images"
        self.thumbnails_dir = self.data_dir / "thumbnails"
        self.masks_dir = self.data_dir / "masks"
        self.crops_dir = self.data_dir / "crops"
        self.indexes_dir = self.data_dir / "indexes"
        self.db_dir = self.data_dir / "db"
        self.eval_dir = self.data_dir / "eval"
        self.raw_demo_dir = self.data_dir / "raw_demo"

    def ensure(self) -> None:
        """Create all required directories."""
        for d in (
            self.images_dir,
            self.thumbnails_dir,
            self.masks_dir,
            self.crops_dir,
            self.indexes_dir,
            self.db_dir,
            self.eval_dir,
            self.raw_demo_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Image-level paths
    # ------------------------------------------------------------------
    def image_path(self, image_id: str, ext: str = "jpg") -> Path:
        return self.images_dir / f"{image_id}.{ext.lstrip('.')}"

    def thumbnail_path(self, image_id: str) -> Path:
        return self.thumbnails_dir / f"{image_id}.jpg"

    # ------------------------------------------------------------------
    # Region-level paths
    # ------------------------------------------------------------------
    def mask_path(self, region_id: str) -> Path:
        return self.masks_dir / f"{region_id}.png"

    def crop_path(self, region_id: str, ext: str = "jpg") -> Path:
        return self.crops_dir / f"{region_id}.{ext.lstrip('.')}"

    # ------------------------------------------------------------------
    # Vector index / DB paths
    # ------------------------------------------------------------------
    @property
    def chroma_dir(self) -> Path:
        return self.indexes_dir / "chroma"

    @property
    def fts_path(self) -> Path:
        return self.indexes_dir / "semantic_fts.sqlite3"

    @property
    def sqlite_url(self) -> str:
        return f"sqlite+aiosqlite:///{(self.db_dir / 'segrag.sqlite3').as_posix()}"

    @property
    def sqlite_url_sync(self) -> str:
        return f"sqlite:///{(self.db_dir / 'segrag.sqlite3').as_posix()}"
