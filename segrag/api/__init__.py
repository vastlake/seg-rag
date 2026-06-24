"""FastAPI routers."""

from segrag.api.health import router as health_router
from segrag.api.images import router as images_router
from segrag.api.qa import router as qa_router
from segrag.api.search import router as search_router
from segrag.api.stubs import tasks_router

__all__ = [
    "health_router",
    "images_router",
    "qa_router",
    "search_router",
    "tasks_router",
]
