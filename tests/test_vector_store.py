import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app.core.exceptions import VectorStoreError
from app.infrastructure.vector_store import (
    UPSERT_BATCH_SIZE,
    ChunkPoint,
    VectorStore,
    make_point_id,
)
from app.services.embeddings import EmbeddingService

DIMENSION = 4


def chunk(document_id: uuid.UUID, index: int, vector: list[float] | None = None) -> ChunkPoint:
    return ChunkPoint(
        document_id=document_id,
        filename="doc.pdf",
        chunk_index=index,
        text=f"text {index}",
        page_number=index + 1,
        chunking_strategy="recursive",
        vector=vector or [0.1] * DIMENSION,
    )


def hit(score: float = 0.9, **overrides: object) -> SimpleNamespace:
    payload: dict[str, object] = {
        "document_id": "doc-1",
        "filename": "doc.pdf",
        "chunk_id": "chunk-1",
        "chunk_index": 2,
        "chunk_text": "some text",
        "page_number": 3,
        "chunking_strategy": "fixed",
    }
    payload.update(overrides)
    return SimpleNamespace(score=score, payload=payload)


# ---------- Point IDs ----------


def test_point_id_is_stable() -> None:
    document_id = uuid.uuid4()
    assert make_point_id(document_id, 0) == make_point_id(document_id, 0)


def test_point_id_differs_per_chunk_and_per_document() -> None:
    first, second = uuid.uuid4(), uuid.uuid4()
    ids = {make_point_id(first, 0), make_point_id(first, 1), make_point_id(second, 0)}
    assert len(ids) == 3


# ---------- Upsert ----------


async def test_upsert_stores_the_required_payload() -> None:
    client = AsyncMock()
    document_id = uuid.uuid4()

    await VectorStore(client, "docs", DIMENSION).upsert_chunks([chunk(document_id, 0)])

    point = client.upsert.await_args.kwargs["points"][0]
    assert point.id == make_point_id(document_id, 0)
    assert point.payload == {
        "document_id": str(document_id),
        "filename": "doc.pdf",
        "chunk_id": point.id,
        "chunk_index": 0,
        "chunk_text": "text 0",
        "page_number": 1,
        "chunking_strategy": "recursive",
    }


async def test_upsert_sends_batches() -> None:
    client = AsyncMock()
    document_id = uuid.uuid4()
    chunks = [chunk(document_id, i) for i in range(UPSERT_BATCH_SIZE * 2 + 50)]

    await VectorStore(client, "docs", DIMENSION).upsert_chunks(chunks)

    assert client.upsert.await_count == 3


async def test_upsert_rejects_wrong_vector_size_before_calling_qdrant() -> None:
    client = AsyncMock()
    bad = chunk(uuid.uuid4(), 0, vector=[0.1, 0.2])

    with pytest.raises(VectorStoreError, match="2-dimension"):
        await VectorStore(client, "docs", DIMENSION).upsert_chunks([bad])

    client.upsert.assert_not_awaited()


async def test_upsert_failure_becomes_vector_store_error() -> None:
    client = AsyncMock()
    client.upsert.side_effect = ResponseHandlingException(Exception("refused"))

    with pytest.raises(VectorStoreError):
        await VectorStore(client, "docs", DIMENSION).upsert_chunks([chunk(uuid.uuid4(), 0)])


# ---------- Search ----------


async def test_search_maps_hits_to_results() -> None:
    client = AsyncMock()
    client.query_points.return_value = SimpleNamespace(
        points=[hit(0.91), hit(0.5, page_number=None)]
    )

    results = await VectorStore(client, "docs", DIMENSION).search([0.1] * DIMENSION, top_k=2)

    assert [r.score for r in results] == [0.91, 0.5]
    assert results[0].text == "some text"
    assert results[0].page_number == 3
    assert results[1].page_number is None
    assert client.query_points.await_args.kwargs["limit"] == 2


async def test_search_skips_hits_with_incomplete_payload() -> None:
    client = AsyncMock()
    broken = SimpleNamespace(score=0.8, payload={"filename": "x.pdf"})
    client.query_points.return_value = SimpleNamespace(points=[broken, hit()])

    results = await VectorStore(client, "docs", DIMENSION).search([0.1] * DIMENSION)

    assert len(results) == 1


async def test_search_with_no_hits_returns_empty_list() -> None:
    client = AsyncMock()
    client.query_points.return_value = SimpleNamespace(points=[])
    assert await VectorStore(client, "docs", DIMENSION).search([0.1] * DIMENSION) == []


async def test_search_failure_becomes_vector_store_error() -> None:
    client = AsyncMock()
    client.query_points.side_effect = ResponseHandlingException(Exception("refused"))

    with pytest.raises(VectorStoreError):
        await VectorStore(client, "docs", DIMENSION).search([0.1] * DIMENSION)


# ---------- Delete ----------


async def test_delete_document_filters_on_document_id() -> None:
    client = AsyncMock()
    document_id = uuid.uuid4()

    await VectorStore(client, "docs", DIMENSION).delete_document(document_id)

    selector = client.delete.await_args.kwargs["points_selector"]
    condition = selector.filter.must[0]
    assert condition.key == "document_id"
    assert condition.match.value == str(document_id)


async def test_delete_failure_becomes_vector_store_error() -> None:
    client = AsyncMock()
    client.delete.side_effect = ResponseHandlingException(Exception("refused"))

    with pytest.raises(VectorStoreError):
        await VectorStore(client, "docs", DIMENSION).delete_document(uuid.uuid4())


# ---------- Integration: real Qdrant + real model ----------


@pytest.mark.integration
async def test_real_store_roundtrip(
    real_qdrant: AsyncQdrantClient, real_embedding_service: EmbeddingService
) -> None:
    name = f"test_{uuid.uuid4().hex[:8]}"
    store = VectorStore(real_qdrant, name, 384)
    document_id = uuid.uuid4()
    texts = [
        "Pasta is cooked in boiling salted water for about ten minutes.",
        "The Eiffel Tower is a wrought-iron tower in Paris.",
        "Python is a popular programming language for data science.",
    ]
    vectors = await real_embedding_service.embed_documents(texts)
    chunks = [
        ChunkPoint(document_id, "demo.txt", index, text, None, "fixed", vector)
        for index, (text, vector) in enumerate(zip(texts, vectors, strict=True))
    ]
    try:
        await store.ensure_collection()
        await store.upsert_chunks(chunks)
        await store.upsert_chunks(chunks)  # same chunks again: stable IDs, so no duplicates
        assert (await real_qdrant.count(collection_name=name, exact=True)).count == 3

        query = await real_embedding_service.embed_query("How long should I boil spaghetti?")
        results = await store.search(query, top_k=2)
        assert len(results) == 2
        assert "Pasta" in results[0].text
        assert results[0].filename == "demo.txt"
        assert results[0].score > results[1].score

        await store.delete_document(document_id)
        assert (await real_qdrant.count(collection_name=name, exact=True)).count == 0
    finally:
        await real_qdrant.delete_collection(name)
