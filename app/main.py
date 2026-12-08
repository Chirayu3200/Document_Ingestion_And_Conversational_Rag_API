"""FastAPI application entry point."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import chat, health, ingestion
from app.core.config import get_settings
from app.core.exceptions import (
    EmbeddingError,
    LLMError,
    VectorStoreError,
    register_exception_handlers,
)
from app.core.logging import configure_logging
from app.db.session import check_database_connection, create_engine, create_session_factory
from app.infrastructure.redis_memory import (
    check_redis_connection,
    close_redis_client,
    create_redis_client,
)
from app.infrastructure.vector_store import create_vector_store
from app.services.embeddings import load_embedding_service
from app.services.llm import create_llm_client

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared resources on startup and release them on shutdown."""
    settings = get_settings()
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)

    # Clients connect lazily, so creating them never fails; the checks below report problems.
    engine = create_engine(settings.database_url)
    vector_store = create_vector_store(settings)
    redis_client = create_redis_client(settings.redis_url, settings.service_timeout_seconds)
    app.state.engine = engine
    app.state.session_factory = create_session_factory(engine)
    app.state.vector_store = vector_store
    app.state.redis = redis_client
    app.state.embedding_service = None
    app.state.llm = None

    if await check_database_connection(engine):
        logger.info("PostgreSQL connection OK")
    else:
        logger.error("PostgreSQL is unreachable; database-backed requests will return 503")

    try:
        await vector_store.ensure_collection()
        logger.info("Qdrant collection '%s' is ready", vector_store.collection_name)
    except VectorStoreError as exc:
        logger.error("Qdrant is not ready: %s", exc.message)

    if await check_redis_connection(redis_client):
        logger.info("Redis connection OK")
    else:
        logger.error("Redis is unreachable; chat requests will return 503")

    try:
        # Loading is slow and blocking, so it runs in a worker thread.
        app.state.embedding_service = await asyncio.to_thread(
            load_embedding_service,
            settings.embedding_model,
            settings.embedding_dimension,
            settings.embedding_batch_size,
        )
        logger.info("Embedding model ready (%s)", settings.embedding_model)
    except EmbeddingError as exc:
        logger.error("Embedding model not loaded: %s", exc.message)

    try:
        app.state.llm = create_llm_client(settings)
        logger.info("LLM ready (%s: %s)", settings.llm_provider, app.state.llm.model_name)
    except LLMError as exc:
        logger.error("LLM not available: %s", exc.message)

    try:
        yield
    finally:
        if app.state.llm is not None:
            await app.state.llm.close()
        await vector_store.close()
        await close_redis_client(redis_client)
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
    app.include_router(ingestion.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    return app


app = create_app()
