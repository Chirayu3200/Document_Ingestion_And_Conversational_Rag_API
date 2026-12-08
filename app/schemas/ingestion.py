"""Request/response models for document ingestion."""

import uuid
from datetime import datetime

from pydantic import BaseModel

from app.db.models import DocumentMeta


class IngestionResponse(BaseModel):
    """Returned after a document has been ingested."""

    document_id: uuid.UUID
    filename: str
    file_type: str
    chunking_strategy: str
    total_chunks: int
    status: str
    message: str

    @classmethod
    def from_document(cls, document: DocumentMeta) -> "IngestionResponse":
        return cls(
            document_id=document.id,
            filename=document.filename,
            file_type=document.file_type,
            chunking_strategy=document.chunking_strategy,
            total_chunks=document.chunk_count,
            status=document.status,
            message="Document ingested successfully",
        )


class DocumentInfo(BaseModel):
    """Stored metadata about one document."""

    document_id: uuid.UUID
    filename: str
    file_type: str
    file_size: int
    chunk_count: int
    chunking_strategy: str
    embedding_model: str
    status: str
    error_message: str | None
    created_at: datetime

    @classmethod
    def from_document(cls, document: DocumentMeta) -> "DocumentInfo":
        return cls(
            document_id=document.id,
            filename=document.filename,
            file_type=document.file_type,
            file_size=document.file_size,
            chunk_count=document.chunk_count,
            chunking_strategy=document.chunking_strategy,
            embedding_model=document.embedding_model,
            status=document.status,
            error_message=document.error_message,
            created_at=document.created_at,
        )
