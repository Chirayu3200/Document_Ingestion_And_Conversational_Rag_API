"""Data access for document metadata."""

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import DocumentNotFoundError
from app.db.models import DocumentMeta, DocumentStatus
from app.repositories.base import translate_db_errors


class DocumentRepository:
    """Create, read and update DocumentMeta records."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        filename: str,
        file_type: str,
        file_size: int,
        chunking_strategy: str,
        embedding_model: str,
    ) -> DocumentMeta:
        """Insert a new record with status 'pending' and return it."""
        document = DocumentMeta(
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            chunking_strategy=chunking_strategy,
            embedding_model=embedding_model,
            status=DocumentStatus.PENDING.value,
        )
        async with translate_db_errors(self._session, "creating the document record"):
            self._session.add(document)
            await self._session.commit()
            await self._session.refresh(document)
        return document

    async def get(self, document_id: uuid.UUID) -> DocumentMeta | None:
        """Return the document, or None if it does not exist."""
        async with translate_db_errors(self._session, "reading the document"):
            document = await self._session.get(DocumentMeta, document_id)
        return document

    async def list_documents(self, *, limit: int = 50, offset: int = 0) -> list[DocumentMeta]:
        """Return documents, newest first."""
        statement = (
            select(DocumentMeta)
            .order_by(DocumentMeta.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        async with translate_db_errors(self._session, "listing documents"):
            result = await self._session.execute(statement)
            documents = list(result.scalars().all())
        return documents

    async def update_status(
        self,
        document_id: uuid.UUID,
        status: DocumentStatus,
        *,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> DocumentMeta:
        """Set the ingestion status (and optionally chunk count / error message)."""
        async with translate_db_errors(self._session, "updating the document status"):
            document = await self._session.get(DocumentMeta, document_id)
            if document is None:
                raise DocumentNotFoundError(f"Document {document_id} was not found.")
            document.status = status.value
            if chunk_count is not None:
                document.chunk_count = chunk_count
            document.error_message = error_message
            await self._session.commit()
            await self._session.refresh(document)
        return document
