"""Pytest fixtures shared across tests."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio

# Force a known config before any import that reaches into segrag.core.config.
os.environ.setdefault("SEGRAG_CONFIG", "configs/default.yaml")


@pytest.fixture
def tmp_data_dir(tmp_path: Path):
    """Provide an isolated data directory and reset the cached settings."""
    from segrag.core.config import reset_settings_cache

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)

    prev = os.environ.get("SEGRAG_DATA_DIR")
    os.environ["SEGRAG_DATA_DIR"] = str(data_dir)
    reset_settings_cache()
    try:
        yield data_dir
    finally:
        if prev is None:
            os.environ.pop("SEGRAG_DATA_DIR", None)
        else:
            os.environ["SEGRAG_DATA_DIR"] = prev
        reset_settings_cache()


@pytest_asyncio.fixture
async def db_session(tmp_path: Path) -> AsyncIterator:
    """Provide a fresh isolated SQLite DB and yield an AsyncSession."""
    from segrag.db import (
        drop_all,
        get_session_factory,
        init_db,
        init_engine,
        reset_engine,
    )

    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'test.sqlite3').as_posix()}"
    await reset_engine()
    init_engine(db_url)
    await init_db()

    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

    await drop_all()
    await reset_engine()
