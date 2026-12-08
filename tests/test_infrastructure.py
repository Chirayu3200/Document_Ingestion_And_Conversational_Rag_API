import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.models import Distance, VectorParams
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.exceptions import VectorStoreError
from app.infrastructure.redis_memory import check_redis_connection
from app.infrastructure.vector_store import VectorStore


def _collection_info(size: int, distance: Distance = Distance.COSINE) -> SimpleNamespace:
    """Minimal stand-in for qdrant's CollectionInfo."""
    params = SimpleNamespace(vectors=VectorParams(size=size, distance=distance))
    return SimpleNamespace(config=SimpleNamespace(params=params))


# ---------- Qdrant wrapper (mocked client, no server needed) ----------


async def test_ensure_collection_creates_when_missing() -> None:
    client = AsyncMock()
    client.collection_exists.return_value = False
    client.get_collection.return_value = _collection_info(384)

    await VectorStore(client, "docs", 384).ensure_collection()

    client.create_collection.assert_awaited_once()


async def test_ensure_collection_keeps_existing() -> None:
    client = AsyncMock()
    client.collection_exists.return_value = True
    client.get_collection.return_value = _collection_info(384)

    await VectorStore(client, "docs", 384).ensure_collection()

    client.create_collection.assert_not_awaited()


async def test_ensure_collection_rejects_wrong_dimension() -> None:
    client = AsyncMock()
    client.collection_exists.return_value = True
    client.get_collection.return_value = _collection_info(768)

    with pytest.raises(VectorStoreError, match="size=768"):
        await VectorStore(client, "docs", 384).ensure_collection()


async def test_ensure_collection_wraps_connection_errors() -> None:
    client = AsyncMock()
    client.collection_exists.side_effect = ResponseHandlingException(Exception("refused"))

    with pytest.raises(VectorStoreError):
        await VectorStore(client, "docs", 384).ensure_collection()


async def test_ping_true_when_qdrant_answers() -> None:
    assert await VectorStore(AsyncMock(), "docs", 384).ping() is True


async def test_ping_false_when_qdrant_fails() -> None:
    client = AsyncMock()
    client.get_collections.side_effect = ResponseHandlingException(Exception("refused"))
    assert await VectorStore(client, "docs", 384).ping() is False


# ---------- Redis check (mocked client) ----------


async def test_redis_check_true_on_pong() -> None:
    client = AsyncMock()
    client.ping.return_value = True
    assert await check_redis_connection(client) is True


async def test_redis_check_false_on_connection_error() -> None:
    client = AsyncMock()
    client.ping.side_effect = RedisConnectionError("down")
    assert await check_redis_connection(client) is False


# ---------- Integration (need: docker compose up -d) ----------


@pytest.mark.integration
async def test_real_qdrant_collection_setup_is_idempotent(real_qdrant: AsyncQdrantClient) -> None:
    name = f"test_{uuid.uuid4().hex[:8]}"
    store = VectorStore(real_qdrant, name, 384)
    try:
        await store.ensure_collection()
        await store.ensure_collection()  # second call must not fail or recreate
        assert await real_qdrant.collection_exists(name)
    finally:
        await real_qdrant.delete_collection(name)


@pytest.mark.integration
async def test_real_qdrant_detects_dimension_mismatch(real_qdrant: AsyncQdrantClient) -> None:
    name = f"test_{uuid.uuid4().hex[:8]}"
    try:
        await VectorStore(real_qdrant, name, 384).ensure_collection()
        with pytest.raises(VectorStoreError):
            await VectorStore(real_qdrant, name, 768).ensure_collection()
    finally:
        await real_qdrant.delete_collection(name)


@pytest.mark.integration
async def test_real_redis_roundtrip(real_redis: Redis) -> None:
    key = f"test:{uuid.uuid4().hex}"
    try:
        await real_redis.set(key, "hello", ex=30)
        assert await real_redis.get(key) == "hello"
        assert await real_redis.ttl(key) > 0
    finally:
        await real_redis.delete(key)
