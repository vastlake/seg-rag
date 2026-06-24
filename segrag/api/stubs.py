"""Stub routers for endpoints implemented in later phases.

Each router exposes its planned routes returning HTTP 501 Not Implemented,
so the OpenAPI spec is shaped correctly from Phase 0 even before the logic
is in place. They are replaced with real implementations in Phases 5-6.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

# ---------------------------------------------------------------------------
# Search (Phase 5)
# ---------------------------------------------------------------------------
search_router = APIRouter(prefix="/api/search", tags=["search"])


@search_router.post("")
def search() -> dict:
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "Phase 5: not yet implemented")


# ---------------------------------------------------------------------------
# QA (Phase 6)
# ---------------------------------------------------------------------------
qa_router = APIRouter(prefix="/api/qa", tags=["qa"])


@qa_router.post("")
def qa() -> dict:
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "Phase 6: not yet implemented")


# ---------------------------------------------------------------------------
# Tasks (Phase 2)
# ---------------------------------------------------------------------------
tasks_router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@tasks_router.get("/{task_id}")
def get_task(task_id: str) -> dict:
    raise HTTPException(
        status.HTTP_501_NOT_IMPLEMENTED, "Async task tracking not implemented in MVP"
    )
