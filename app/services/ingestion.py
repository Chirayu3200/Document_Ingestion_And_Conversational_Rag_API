"""Document ingestion workflow: extract, chunk, embed, store vectors, record metadata."""

import asyncio
import logging
import uuid

from app.core.config import Settings
from app.core.exceptions import AppError, EmptyDocumentError
from app.db.models import DocumentMeta, DocumentStatus
from app.infrastructure.vector_store import ChunkPoint, VectorStore
from app.repositories.document_repo import DocumentRepository
from app.services.chunking import Chunk, ChunkingConfig, ChunkingStrategy, chunk_document
from app.services.embeddings import EmbeddingService
from app.services.extraction import extract_text

logger = logging.getLogger(__name__)

_MAX_ERROR_MESSAGE_LENGTH = 500


def build_chunking_config(
    settings: Settings,
    strategy: ChunkingStrategy,
    chunk_size: int | None,
    chunk_overlap: int | None,
) -> ChunkingConfig:
    """Combine request values with defaults. Invalid combinations raise InvalidRequestError."""
    size = chunk_size if chunk_size is not None else settings.default_chunk_size
    if chunk_overlap is not None:
        overlap = chunk_overlap
    elif settings.default_chunk_overlap < size:
        overlap = settings.default_chunk_overlap
    else:
        overlap = size // 8  # the default overlap would not fit a small chunk size
    return ChunkingConfig(strategy, size, overlap)


class IngestionService:
    """Runs the full ingestion pipeline for one uploaded document."""

    def __init__(
        self,
        documents: DocumentRepository,
        vector_store: VectorStore,
        embeddings: EmbeddingService,
    ) -> None:
        self._documents = documents
        self._vector_store = vector_store
        self._embeddings = embeddings

    async def ingest(self, filename: str, content: bytes, config: ChunkingConfig) -> DocumentMeta:
        """Ingest a document and return its completed record.

        Files that cannot be read raise before anything is stored. Once the record
        exists, any failure removes the document's vectors, marks it 'failed' and
        re-raises the original error.
        """
        extraction = await asyncio.to_thread(extract_text, filename, content)
        chunks = await asyncio.to_thread(chunk_document, extraction, config)
        if not chunks:
            raise EmptyDocumentError("The document produced no chunks.")

        document = await self._documents.create(
            filename=extraction.filename,
            file_type=extraction.file_type,
            file_size=len(content),
            chunking_strategy=config.strategy.value,
            embedding_model=self._embeddings.model_name,
        )
        try:
            await self._embed_and_store(document, chunks)
            completed = await self._documents.update_status(
                document.id, DocumentStatus.COMPLETED, chunk_count=len(chunks)
            )
        except Exception as exc:
            await self._compensate(document.id, exc)
            raise

        logger.info("Ingested document %s with %d chunk(s)", completed.id, len(chunks))
        return completed

    async def _embed_and_store(self, document: DocumentMeta, chunks: list[Chunk]) -> None:
        vectors = await self._embeddings.embed_documents([chunk.text for chunk in chunks])
        points = [
            ChunkPoint(
                document_id=document.id,
                filename=document.filename,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                page_number=chunk.page_number,
                chunking_strategy=chunk.chunking_strategy,
                vector=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        await self._vector_store.upsert_chunks(points)

    async def _compensate(self, document_id: uuid.UUID, cause: Exception) -> None:
        """Best-effort cleanup. Problems here are logged and never replace the real error."""
        logger.error("Ingestion of %s failed (%s); cleaning up", document_id, cause)
        try:
            await self._vector_store.delete_document(document_id)
        except AppError as exc:
            logger.error("Could not remove vectors of %s: %s", document_id, exc.message)

        message = cause.message if isinstance(cause, AppError) else "Unexpected internal error."
        try:
            await self._documents.update_status(
                document_id,
                DocumentStatus.FAILED,
                error_message=message[:_MAX_ERROR_MESSAGE_LENGTH],
            )
        except AppError as exc:
            logger.error("Could not mark %s as failed: %s", document_id, exc.message)
