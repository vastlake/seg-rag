"""FastAPI application entrypoint.

Run:
    uvicorn segrag.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from segrag import __version__
from segrag.api import health_router, images_router, qa_router, search_router, tasks_router
from segrag.core.config import get_settings
from segrag.core.logging import get_logger, setup_logging
from segrag.db import init_db, init_engine, reset_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    del app  # unused but required by signature
    setup_logging()
    log = get_logger("segrag.main")
    settings = get_settings()
    settings.paths.ensure()
    init_engine(settings.database_url)
    await init_db()
    log.info(
        "segrag.startup",
        version=__version__,
        config=settings.config_path,
        data_dir=settings.storage.data_dir,
        database=settings.database_url,
    )
    yield
    await reset_engine()
    log.info("segrag.shutdown")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Seg-RAG API",
        description="Segmentation-augmented multimodal semantic asset library and QA system.",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers
    app.include_router(health_router)
    app.include_router(images_router)
    app.include_router(search_router)
    app.include_router(qa_router)
    app.include_router(tasks_router)

    # Static files: serve images/thumbnails/masks/crops directly so the frontend
    # can reference URLs like /assets/images/img_xxx.jpg
    paths = settings.paths
    paths.ensure()
    app.mount("/assets/images", StaticFiles(directory=paths.images_dir), name="images")
    app.mount("/assets/thumbnails", StaticFiles(directory=paths.thumbnails_dir), name="thumbnails")
    app.mount("/assets/masks", StaticFiles(directory=paths.masks_dir), name="masks")
    app.mount("/assets/crops", StaticFiles(directory=paths.crops_dir), name="crops")

    return app


app = create_app()


def main() -> None:
    """CLI entrypoint for `segrag` console script."""
    import uvicorn

    settings = get_settings()
    host = os.getenv("SEGRAG_HOST", settings.server.host)
    port = int(os.getenv("SEGRAG_PORT", str(settings.server.port)))
    uvicorn.run("segrag.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
