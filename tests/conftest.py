"""Shared pytest fixtures."""

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from dotenv import dotenv_values
from httpx import ASGITransport, AsyncClient
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import EmbeddingError
from app.db.session import check_database_connection, create_engine, create_session_factory
from app.infrastructure.redis_memory import (
    check_redis_connection,
    close_redis_client,
    create_redis_client,
)
from app.services.embeddings import EmbeddingService, load_embedding_service
from app.services.llm import LLMClient, create_llm_client

# Unit tests must not depend on a developer's local .env file.
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def _dotenv(name: str) -> str | None:
    """Read one value from the project's .env file (None if absent)."""
    return dotenv_values(ENV_FILE).get(name)


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    """HTTP client that talks to the app in-process (no server needed)."""
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as test_client:
        yield test_client


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    """Real PostgreSQL session for integration tests. Skips if the DB is unreachable."""
    url = os.environ.get("TEST_DATABASE_URL") or _dotenv("DATABASE_URL")
    if url is None:
        pytest.skip("No DATABASE_URL available for integration tests")
    engine = create_engine(url)
    if not await check_database_connection(engine):
        await engine.dispose()
        pytest.skip("PostgreSQL is not reachable (run: docker compose up -d)")
    async with create_session_factory(engine)() as session:
        yield session
    await engine.dispose()


@pytest.fixture
async def real_qdrant() -> AsyncIterator[AsyncQdrantClient]:
    """Real Qdrant client for integration tests. Skips if Qdrant is unreachable."""
    url = os.environ.get("QDRANT_URL") or _dotenv("QDRANT_URL") or "http://localhost:6333"
    qdrant = AsyncQdrantClient(url=url, timeout=5)
    try:
        await qdrant.get_collections()
    except (UnexpectedResponse, ResponseHandlingException, OSError):
        await qdrant.close()
        pytest.skip("Qdrant is not reachable (run: docker compose up -d)")
    yield qdrant
    await qdrant.close()


@pytest.fixture
async def real_redis() -> AsyncIterator[Redis]:
    """Real Redis client for integration tests. Skips if Redis is unreachable."""
    url = os.environ.get("REDIS_URL") or _dotenv("REDIS_URL") or "redis://localhost:6379/0"
    redis_client = create_redis_client(url, 2)
    if not await check_redis_connection(redis_client):
        await close_redis_client(redis_client)
        pytest.skip("Redis is not reachable (run: docker compose up -d)")
    yield redis_client
    await close_redis_client(redis_client)


@pytest.fixture(scope="module")
def real_embedding_service() -> EmbeddingService:
    """The real all-MiniLM-L6-v2 model. Skips if it cannot be loaded (e.g. offline first run)."""
    try:
        return load_embedding_service("sentence-transformers/all-MiniLM-L6-v2", 384, 32)
    except EmbeddingError as exc:
        pytest.skip(f"Embedding model unavailable: {exc.message}")


@pytest.fixture
async def real_llm() -> AsyncIterator[LLMClient]:
    """The real Gemini client. Skips if GEMINI_API_KEY is not configured."""
    settings = Settings()  # reads GEMINI_API_KEY and GEMINI_MODEL from the environment or .env
    if not settings.gemini_api_key.get_secret_value():
        pytest.skip("GEMINI_API_KEY is not set")
    llm = create_llm_client(settings)
    yield llm
    await llm.close()
