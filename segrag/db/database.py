"""Async SQLAlchemy engine and session management.

Provides:
    - ``init_engine(url)``        : create the engine (idempotent)
    - ``get_session_factory()``   : returns the session factory
    - ``session_scope()``         : async context manager
    - ``get_db()``                : FastAPI dependency yielding an AsyncSession
    - ``init_db()``               : create_all (Phase 1 bootstrap; Alembic later)
    - ``drop_all()``              : test helper
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from segrag.core.config import get_settings
from segrag.core.logging import get_logger
from segrag.db.models import Base

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None
_log = get_logger("segrag.db")


def init_engine(url: str | None = None) -> AsyncEngine:
    """Initialize the global async engine. Idempotent."""
    global _engine, _session_factory
    if _engine is not None:
        return _engine

    db_url = url or get_settings().database_url
    _log.info("db.engine.init", url=db_url)
    _engine = create_async_engine(db_url, future=True, echo=False)
    _session_factory = async_sessionmaker(_engine, expire_on_commit=False, class_=AsyncSession)
    return _engine


def get_engine() -> AsyncEngine:
    if _engine is None:
        return init_engine()
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    if _session_factory is None:
        init_engine()
    assert _session_factory is not None
    return _session_factory


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Async context manager for short-lived sessions outside FastAPI."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency. Commits on success, rolls back on exception."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """Create tables and apply the small backwards-compatible bootstrap migration."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_legacy_columns)
    _log.info("db.schema.created")


def _ensure_legacy_columns(connection) -> None:
    """Keep existing SQLite installations readable before Alembic is introduced."""
    if connection.dialect.name != "sqlite":
        return
    columns = {
        row[1]
        for row in connection.exec_driver_sql("PRAGMA table_info(images)").fetchall()
    }
    if "semantic_attributes" not in columns:
        connection.exec_driver_sql(
            "ALTER TABLE images ADD COLUMN semantic_attributes JSON DEFAULT '{}'"
        )


async def drop_all() -> None:
    """Drop all tables (test helper only)."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


async def reset_engine() -> None:
    """Dispose of the engine and clear cached factory (test helper)."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None
