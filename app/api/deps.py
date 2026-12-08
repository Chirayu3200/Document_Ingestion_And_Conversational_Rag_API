"""Reusable FastAPI dependency providers."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    DatabaseError,
    EmbeddingError,
    LLMError,
    RedisMemoryError,
    VectorStoreError,
)
from app.infrastructure.redis_memory import RedisMemory
from app.infrastructure.vector_store import VectorStore
from app.repositories.booking_repo import BookingRepository
from app.repositories.document_repo import DocumentRepository
from app.services.booking import BookingService
from app.services.booking_extractor import BookingExtractor
from app.services.chat import ChatService
from app.services.embeddings import EmbeddingService
from app.services.ingestion import IngestionService
from app.services.llm import LLMClient
from app.services.rag import RagService

SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_engine(request: Request) -> AsyncEngine:
    """Return the app-wide database engine created at startup."""
    engine: AsyncEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        raise DatabaseError("The database is not initialised.")
    return engine


def get_vector_store(request: Request) -> VectorStore:
    """Return the app-wide Qdrant wrapper created at startup."""
    vector_store: VectorStore | None = getattr(request.app.state, "vector_store", None)
    if vector_store is None:
        raise VectorStoreError("The vector store is not initialised.")
    return vector_store


def get_redis(request: Request) -> Redis:
    """Return the app-wide Redis client created at startup."""
    redis_client: Redis | None = getattr(request.app.state, "redis", None)
    if redis_client is None:
        raise RedisMemoryError("Redis is not initialised.")
    return redis_client


def get_embedding_service(request: Request) -> EmbeddingService:
    """Return the app-wide embedding service created at startup."""
    service: EmbeddingService | None = getattr(request.app.state, "embedding_service", None)
    if service is None:
        raise EmbeddingError("The embedding model is not loaded.")
    return service


EmbeddingServiceDep = Annotated[EmbeddingService, Depends(get_embedding_service)]
EngineDep = Annotated[AsyncEngine, Depends(get_engine)]
VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
RedisDep = Annotated[Redis, Depends(get_redis)]


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield one AsyncSession per request, using the app-wide session factory."""
    session_factory: async_sessionmaker[AsyncSession] | None = getattr(
        request.app.state, "session_factory", None
    )
    if session_factory is None:
        raise DatabaseError("The database is not initialised.")
    async with session_factory() as session:
        yield session


DbSession = Annotated[AsyncSession, Depends(get_db_session)]


def get_document_repository(session: DbSession) -> DocumentRepository:
    return DocumentRepository(session)


def get_booking_repository(session: DbSession) -> BookingRepository:
    return BookingRepository(session)


DocumentRepoDep = Annotated[DocumentRepository, Depends(get_document_repository)]
BookingRepoDep = Annotated[BookingRepository, Depends(get_booking_repository)]


def get_ingestion_service(
    documents: DocumentRepoDep,
    vector_store: VectorStoreDep,
    embeddings: EmbeddingServiceDep,
) -> IngestionService:
    return IngestionService(documents, vector_store, embeddings)


IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]


def get_llm(request: Request) -> LLMClient:
    """Return the app-wide LLM client created at startup."""
    llm: LLMClient | None = getattr(request.app.state, "llm", None)
    if llm is None:
        raise LLMError("The language model is not configured.")
    return llm


LLMDep = Annotated[LLMClient, Depends(get_llm)]


def get_rag_service(
    embeddings: EmbeddingServiceDep,
    vector_store: VectorStoreDep,
    llm: LLMDep,
    settings: SettingsDep,
) -> RagService:
    return RagService(
        embeddings,
        vector_store,
        llm,
        top_k=settings.rag_top_k,
        score_threshold=settings.rag_score_threshold,
    )


RagServiceDep = Annotated[RagService, Depends(get_rag_service)]


def get_memory(redis_client: RedisDep, settings: SettingsDep) -> RedisMemory:
    return RedisMemory(
        redis_client,
        ttl_seconds=settings.conversation_ttl_seconds,
        max_messages=settings.chat_history_max_messages,
    )


MemoryDep = Annotated[RedisMemory, Depends(get_memory)]


def get_booking_service(
    memory: MemoryDep, bookings: BookingRepoDep, llm: LLMDep
) -> BookingService:
    return BookingService(memory, bookings, BookingExtractor(llm))


BookingServiceDep = Annotated[BookingService, Depends(get_booking_service)]


def get_chat_service(
    memory: MemoryDep, rag: RagServiceDep, booking: BookingServiceDep
) -> ChatService:
    return ChatService(memory, rag, booking)


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
