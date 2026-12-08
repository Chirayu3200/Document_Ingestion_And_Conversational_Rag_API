from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import deps
from app.api.routes import health


def _build_app(
    monkeypatch: pytest.MonkeyPatch, *, postgres: bool, qdrant: bool, redis: bool
) -> FastAPI:
    app = FastAPI()
    app.include_router(health.router, prefix="/api")

    vector_store = AsyncMock()
    vector_store.ping.return_value = qdrant
    app.dependency_overrides[deps.get_engine] = lambda: object()
    app.dependency_overrides[deps.get_vector_store] = lambda: vector_store
    app.dependency_overrides[deps.get_redis] = lambda: object()

    monkeypatch.setattr(health, "check_database_connection", AsyncMock(return_value=postgres))
    monkeypatch.setattr(health, "check_redis_connection", AsyncMock(return_value=redis))
    return app


@pytest.fixture
async def make_client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[object]:
    async def _make(*, postgres: bool, qdrant: bool, redis: bool) -> AsyncClient:
        app = _build_app(monkeypatch, postgres=postgres, qdrant=qdrant, redis=redis)
        return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")

    yield _make


async def test_ready_when_all_services_up(make_client) -> None:  # type: ignore[no-untyped-def]
    client = await make_client(postgres=True, qdrant=True, redis=True)
    async with client:
        response = await client.get("/api/health/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "services": {"postgres": "up", "qdrant": "up", "redis": "up"},
    }


async def test_degraded_returns_503_and_names_the_failed_service(make_client) -> None:  # type: ignore[no-untyped-def]
    client = await make_client(postgres=True, qdrant=True, redis=False)
    async with client:
        response = await client.get("/api/health/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["services"] == {"postgres": "up", "qdrant": "up", "redis": "down"}
