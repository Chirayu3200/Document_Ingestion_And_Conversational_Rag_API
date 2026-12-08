"""Document ingestion endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, UploadFile

from app.api.deps import DocumentRepoDep, IngestionServiceDep, SettingsDep
from app.core.exceptions import DocumentNotFoundError, FileTooLargeError
from app.schemas.ingestion import DocumentInfo, IngestionResponse
from app.services.chunking import ChunkingStrategy
from app.services.ingestion import build_chunking_config

router = APIRouter(prefix="/documents", tags=["documents"])


async def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read the upload, refusing anything larger than max_bytes."""
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise FileTooLargeError(f"The file exceeds the maximum upload size of {max_bytes} bytes.")
    return content


@router.post(
    "/ingest",
    response_model=IngestionResponse,
    status_code=201,
    summary="Upload and ingest a PDF or TXT document",
)
async def ingest_document(
    service: IngestionServiceDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="A PDF or TXT file")],
    chunking_strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.RECURSIVE,
    chunk_size: Annotated[int | None, Form(description="Characters per chunk")] = None,
    chunk_overlap: Annotated[int | None, Form(description="Characters of overlap")] = None,
) -> IngestionResponse:
    """Extract text, split it into chunks, embed them and store them for retrieval."""
    config = build_chunking_config(settings, chunking_strategy, chunk_size, chunk_overlap)
    content = await _read_upload(file, settings.max_upload_bytes)
    document = await service.ingest(file.filename or "", content, config)
    return IngestionResponse.from_document(document)


@router.get("", response_model=list[DocumentInfo], summary="List ingested documents")
async def list_documents(
    repo: DocumentRepoDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[DocumentInfo]:
    documents = await repo.list_documents(limit=limit, offset=offset)
    return [DocumentInfo.from_document(document) for document in documents]


@router.get("/{document_id}", response_model=DocumentInfo, summary="Get one document")
async def get_document(document_id: uuid.UUID, repo: DocumentRepoDep) -> DocumentInfo:
    document = await repo.get(document_id)
    if document is None:
        raise DocumentNotFoundError(f"Document {document_id} was not found.")
    return DocumentInfo.from_document(document)
