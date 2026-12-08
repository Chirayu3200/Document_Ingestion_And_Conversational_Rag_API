"""Reusable FastAPI dependency providers."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import DatabaseError
from app.repositories.booking_repo import BookingRepository
from app.repositories.document_repo import DocumentRepository

SettingsDep = Annotated[Settings, Depends(get_settings)]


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
