"""FastAPI application entry point."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import health
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.db.session import check_database_connection, create_engine, create_session_factory

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared resources on startup and release them on shutdown."""
    settings = get_settings()
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)

    engine = create_engine(settings.database_url)
    app.state.engine = engine
    app.state.session_factory = create_session_factory(engine)
    if await check_database_connection(engine):
        logger.info("PostgreSQL connection OK")
    else:
        logger.error("PostgreSQL is unreachable; database-backed requests will return 503")
    # Later phases: Qdrant collection + Redis (3).

    try:
        yield
    finally:
        await engine.dispose()
        logger.info("Shutting down")


def create_app() -> FastAPI:
    """Application factory."""
    settings = get_settings()
    configure_logging(settings.debug)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
    )
    register_exception_handlers(app)
    app.include_router(health.router, prefix="/api")
    return app


app = create_app()
