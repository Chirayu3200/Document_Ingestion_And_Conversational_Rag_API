"""Reusable FastAPI dependency providers."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import DatabaseError, RedisMemoryError, VectorStoreError
from app.infrastructure.vector_store import VectorStore
from app.repositories.booking_repo import BookingRepository
from app.repositories.document_repo import DocumentRepository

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
