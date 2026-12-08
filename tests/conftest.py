"""Shared pytest fixtures."""

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from dotenv import dotenv_values
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import check_database_connection, create_engine, create_session_factory

# Unit tests must not depend on a developer's local .env file.
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    """HTTP client that talks to the app in-process (no server needed)."""
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as test_client:
        yield test_client


def _integration_database_url() -> str | None:
    """TEST_DATABASE_URL if set, otherwise DATABASE_URL from the project's .env."""
    env_file = Path(__file__).resolve().parent.parent / ".env"
    return os.environ.get("TEST_DATABASE_URL") or dotenv_values(env_file).get("DATABASE_URL")


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    """Real PostgreSQL session for integration tests. Skips if the DB is unreachable."""
    url = _integration_database_url()
    if url is None:
        pytest.skip("No DATABASE_URL available for integration tests")
    engine = create_engine(url)
    if not await check_database_connection(engine):
        await engine.dispose()
        pytest.skip("PostgreSQL is not reachable (run: docker compose up -d postgres)")
    async with create_session_factory(engine)() as session:
        yield session
    await engine.dispose()
