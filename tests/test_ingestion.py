import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import fitz
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import deps
from app.api.routes import ingestion
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    DatabaseError,
    DocumentNotFoundError,
    EmbeddingError,
    EmptyDocumentError,
    InvalidRequestError,
    UnsupportedFileTypeError,
    VectorStoreError,
    register_exception_handlers,
)
from app.db.models import DocumentMeta, DocumentStatus
from app.services.chunking import ChunkingConfig, ChunkingStrategy
from app.services.ingestion import IngestionService, build_chunking_config

FIXED_CONFIG = ChunkingConfig(ChunkingStrategy.FIXED, chunk_size=50, chunk_overlap=10)
TEXT_150 = b"a" * 150  # fixed chunks of 50 with overlap 10 -> exactly 4 chunks


class FakeDocumentRepository:
    """In-memory stand-in for DocumentRepository."""

    def __init__(self, *, fail_create: bool = False, fail_complete: bool = False) -> None:
        self.documents: dict[uuid.UUID, DocumentMeta] = {}
        self.fail_create = fail_create
        self.fail_complete = fail_complete

    async def create(
        self,
        *,
        filename: str,
        file_type: str,
        file_size: int,
        chunking_strategy: str,
        embedding_model: str,
    ) -> DocumentMeta:
        if self.fail_create:
            raise DatabaseError("create failed")
        document = DocumentMeta(
            id=uuid.uuid4(),
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            chunk_count=0,
            chunking_strategy=chunking_strategy,
            embedding_model=embedding_model,
            status=DocumentStatus.PENDING.value,
            error_message=None,
            created_at=datetime.now(UTC),
        )
        self.documents[document.id] = document
        return document

    async def get(self, document_id: uuid.UUID) -> DocumentMeta | None:
        return self.documents.get(document_id)

    async def list_documents(self, *, limit: int = 50, offset: int = 0) -> list[DocumentMeta]:
        return list(self.documents.values())[offset : offset + limit]

    async def update_status(
        self,
        document_id: uuid.UUID,
        status: DocumentStatus,
        *,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> DocumentMeta:
        if self.fail_complete and status == DocumentStatus.COMPLETED:
            raise DatabaseError("update failed")
        document = self.documents.get(document_id)
        if document is None:
            raise DocumentNotFoundError()
        document.status = status.value
        if chunk_count is not None:
            document.chunk_count = chunk_count
        document.error_message = error_message
        return document


class FakeEmbeddings:
    model_name = "fake-model"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.fail:
            raise EmbeddingError("embedding exploded")
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


@dataclass
class Harness:
    service: IngestionService
    repo: FakeDocumentRepository
    store: AsyncMock
    embeddings: FakeEmbeddings


def make_harness(
    *, fail_create: bool = False, fail_complete: bool = False, fail_embedding: bool = False
) -> Harness:
    repo = FakeDocumentRepository(fail_create=fail_create, fail_complete=fail_complete)
    store = AsyncMock()
    embeddings = FakeEmbeddings(fail=fail_embedding)
    service = IngestionService(repo, store, embeddings)  # type: ignore[arg-type]
    return Harness(service, repo, store, embeddings)


def make_pdf(pages: list[str]) -> bytes:
    document = fitz.open()
    for text in pages:
        document.new_page().insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


# ---------- Service: success ----------


async def test_successful_ingestion_stores_chunks_and_completes() -> None:
    harness = make_harness()

    document = await harness.service.ingest("notes.txt", TEXT_150, FIXED_CONFIG)

    points = harness.store.upsert_chunks.await_args.args[0]
    assert len(points) == 4
    assert [point.chunk_index for point in points] == [0, 1, 2, 3]
    assert all(point.document_id == document.id for point in points)
    assert document.status == "completed"
    assert document.chunk_count == 4
    assert document.file_size == 150
    assert document.embedding_model == "fake-model"
    assert harness.embeddings.calls == 1
    harness.store.delete_document.assert_not_awaited()


async def test_pdf_page_numbers_reach_the_vector_payload() -> None:
    harness = make_harness()
    config = ChunkingConfig(ChunkingStrategy.RECURSIVE, chunk_size=800, chunk_overlap=100)

    await harness.service.ingest("two.pdf", make_pdf(["Page one text", "Page two text"]), config)

    points = harness.store.upsert_chunks.await_args.args[0]
    assert [point.page_number for point in points] == [1, 2]
    assert {point.filename for point in points} == {"two.pdf"}


# ---------- Service: files rejected before any record exists ----------


async def test_unsupported_file_type_creates_nothing() -> None:
    harness = make_harness()
    with pytest.raises(UnsupportedFileTypeError):
        await harness.service.ingest("report.docx", b"content", FIXED_CONFIG)
    assert harness.repo.documents == {}
    assert harness.embeddings.calls == 0
    harness.store.upsert_chunks.assert_not_awaited()


async def test_empty_document_creates_nothing() -> None:
    harness = make_harness()
    with pytest.raises(EmptyDocumentError):
        await harness.service.ingest("empty.txt", b"   \n", FIXED_CONFIG)
    assert harness.repo.documents == {}
    harness.store.upsert_chunks.assert_not_awaited()


# ---------- Service: failures after the record exists ----------


async def test_embedding_failure_marks_failed_and_cleans_up() -> None:
    harness = make_harness(fail_embedding=True)

    with pytest.raises(EmbeddingError):
        await harness.service.ingest("notes.txt", TEXT_150, FIXED_CONFIG)

    [document] = harness.repo.documents.values()
    assert document.status == "failed"
    assert document.error_message == "embedding exploded"
    harness.store.upsert_chunks.assert_not_awaited()
    harness.store.delete_document.assert_awaited_once_with(document.id)


async def test_qdrant_failure_marks_failed_and_cleans_up() -> None:
    harness = make_harness()
    harness.store.upsert_chunks.side_effect = VectorStoreError("qdrant down")

    with pytest.raises(VectorStoreError):
        await harness.service.ingest("notes.txt", TEXT_150, FIXED_CONFIG)

    [document] = harness.repo.documents.values()
    assert document.status == "failed"
    harness.store.delete_document.assert_awaited_once_with(document.id)


async def test_metadata_failure_after_storing_removes_vectors() -> None:
    harness = make_harness(fail_complete=True)

    with pytest.raises(DatabaseError):
        await harness.service.ingest("notes.txt", TEXT_150, FIXED_CONFIG)

    [document] = harness.repo.documents.values()
    assert document.status == "failed"  # never left as 'completed'
    harness.store.upsert_chunks.assert_awaited_once()
    harness.store.delete_document.assert_awaited_once_with(document.id)


async def test_create_failure_does_nothing_else() -> None:
    harness = make_harness(fail_create=True)

    with pytest.raises(DatabaseError):
        await harness.service.ingest("notes.txt", TEXT_150, FIXED_CONFIG)

    assert harness.embeddings.calls == 0
    harness.store.upsert_chunks.assert_not_awaited()
    harness.store.delete_document.assert_not_awaited()


async def test_cleanup_failure_does_not_hide_the_original_error() -> None:
    harness = make_harness(fail_embedding=True)
    harness.store.delete_document.side_effect = VectorStoreError("cleanup failed")

    with pytest.raises(EmbeddingError):  # not VectorStoreError
        await harness.service.ingest("notes.txt", TEXT_150, FIXED_CONFIG)

    [document] = harness.repo.documents.values()
    assert document.status == "failed"


# ---------- Chunking config defaults ----------


def test_config_uses_defaults() -> None:
    settings = Settings(database_url="postgresql+asyncpg://t:t@localhost/t")
    config = build_chunking_config(settings, ChunkingStrategy.RECURSIVE, None, None)
    assert (config.chunk_size, config.chunk_overlap) == (800, 100)


def test_small_chunk_size_scales_the_default_overlap() -> None:
    settings = Settings(database_url="postgresql+asyncpg://t:t@localhost/t")
    config = build_chunking_config(settings, ChunkingStrategy.FIXED, 50, None)
    assert (config.chunk_size, config.chunk_overlap) == (50, 6)


def test_explicit_invalid_values_are_rejected() -> None:
    settings = Settings(database_url="postgresql+asyncpg://t:t@localhost/t")
    with pytest.raises(InvalidRequestError):
        build_chunking_config(settings, ChunkingStrategy.FIXED, 50, 50)


# ---------- Route ----------


@pytest.fixture
def harness() -> Harness:
    return make_harness()


@pytest.fixture
async def api(harness: Harness) -> AsyncIterator[AsyncClient]:
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(ingestion.router, prefix="/api")
    settings = Settings(database_url="postgresql+asyncpg://t:t@localhost/t", max_upload_bytes=200)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[deps.get_ingestion_service] = lambda: harness.service
    app.dependency_overrides[deps.get_document_repository] = lambda: harness.repo
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


def upload(content: bytes = TEXT_150, name: str = "notes.txt") -> dict[str, tuple[str, bytes, str]]:
    return {"file": (name, content, "application/octet-stream")}


FIXED_FORM = {"chunking_strategy": "fixed", "chunk_size": "50", "chunk_overlap": "10"}


async def test_upload_returns_201_with_real_chunk_count(api: AsyncClient) -> None:
    response = await api.post("/api/documents/ingest", files=upload(), data=FIXED_FORM)

    assert response.status_code == 201
    body = response.json()
    uuid.UUID(body["document_id"])
    assert body["filename"] == "notes.txt"
    assert body["file_type"] == "txt"
    assert body["chunking_strategy"] == "fixed"
    assert body["total_chunks"] == 4
    assert body["status"] == "completed"


async def test_unsupported_type_returns_415(api: AsyncClient) -> None:
    response = await api.post("/api/documents/ingest", files=upload(name="report.docx"))
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"


async def test_oversized_file_returns_413(api: AsyncClient) -> None:
    response = await api.post("/api/documents/ingest", files=upload(b"a" * 300))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


async def test_unknown_chunking_strategy_returns_422(api: AsyncClient) -> None:
    response = await api.post(
        "/api/documents/ingest", files=upload(), data={"chunking_strategy": "semantic"}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_overlap_not_smaller_than_size_returns_400(api: AsyncClient) -> None:
    response = await api.post(
        "/api/documents/ingest",
        files=upload(),
        data={"chunking_strategy": "fixed", "chunk_size": "50", "chunk_overlap": "50"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


async def test_blank_document_returns_422(api: AsyncClient) -> None:
    response = await api.post("/api/documents/ingest", files=upload(b"   \n"))
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_document"


async def test_embedding_failure_returns_500_and_marks_failed() -> None:
    harness = make_harness(fail_embedding=True)
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(ingestion.router, prefix="/api")
    app.dependency_overrides[deps.get_ingestion_service] = lambda: harness.service

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/documents/ingest", files=upload(), data=FIXED_FORM)

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "embedding_failed"
    [document] = harness.repo.documents.values()
    assert document.status == "failed"


async def test_get_document_returns_stored_metadata(api: AsyncClient) -> None:
    created = (await api.post("/api/documents/ingest", files=upload(), data=FIXED_FORM)).json()

    response = await api.get(f"/api/documents/{created['document_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == created["document_id"]
    assert body["chunk_count"] == 4
    assert body["file_size"] == 150
    assert body["error_message"] is None


async def test_get_unknown_document_returns_404(api: AsyncClient) -> None:
    response = await api.get(f"/api/documents/{uuid.uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


async def test_list_documents(api: AsyncClient) -> None:
    await api.post("/api/documents/ingest", files=upload(), data=FIXED_FORM)
    response = await api.get("/api/documents")
    assert response.status_code == 200
    assert len(response.json()) == 1
