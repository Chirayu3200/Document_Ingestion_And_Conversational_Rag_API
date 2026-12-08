import uuid
from datetime import date, time

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import DatabaseError, DocumentNotFoundError
from app.db.models import DocumentStatus
from app.db.session import create_engine, create_session_factory
from app.repositories.booking_repo import BookingRepository
from app.repositories.document_repo import DocumentRepository


async def test_database_unavailable_raises_database_error() -> None:
    """Port 1 refuses connections, so no real database is needed for this test."""
    engine = create_engine("postgresql+asyncpg://user:pw@127.0.0.1:1/none")
    try:
        async with create_session_factory(engine)() as session:
            with pytest.raises(DatabaseError):
                await DocumentRepository(session).get(uuid.uuid4())
    finally:
        await engine.dispose()


@pytest.mark.integration
async def test_document_lifecycle(db_session: AsyncSession) -> None:
    repo = DocumentRepository(db_session)
    document = await repo.create(
        filename="phase2-test.txt",
        file_type="txt",
        file_size=123,
        chunking_strategy="fixed",
        embedding_model="test-model",
    )
    try:
        assert document.status == DocumentStatus.PENDING
        assert document.chunk_count == 0
        assert document.created_at is not None

        updated = await repo.update_status(document.id, DocumentStatus.COMPLETED, chunk_count=5)
        assert updated.status == DocumentStatus.COMPLETED
        assert updated.chunk_count == 5

        fetched = await repo.get(document.id)
        assert fetched is not None
        assert fetched.filename == "phase2-test.txt"
    finally:
        await db_session.delete(document)
        await db_session.commit()


@pytest.mark.integration
async def test_update_unknown_document_raises(db_session: AsyncSession) -> None:
    repo = DocumentRepository(db_session)
    with pytest.raises(DocumentNotFoundError):
        await repo.update_status(uuid.uuid4(), DocumentStatus.FAILED)


@pytest.mark.integration
async def test_booking_create_is_idempotent(db_session: AsyncSession) -> None:
    repo = BookingRepository(db_session)
    email = f"phase2-{uuid.uuid4().hex[:8]}@example.com"
    details = {
        "session_id": "phase2-session",
        "candidate_name": "Test Candidate",
        "email": email,
        "interview_date": date(2026, 12, 15),
        "interview_time": time(10, 0),
    }
    first = await repo.create_confirmed(**details)
    try:
        second = await repo.create_confirmed(**details)
        assert second.id == first.id
        assert first.status == "confirmed"
    finally:
        await db_session.delete(first)
        await db_session.commit()


@pytest.mark.integration
async def test_booking_retrieval(db_session: AsyncSession) -> None:
    repo = BookingRepository(db_session)
    session_id = f"phase2-{uuid.uuid4().hex[:8]}"
    booking = await repo.create_confirmed(
        session_id=session_id,
        candidate_name="Test Candidate",
        email=f"{session_id}@example.com",
        interview_date=date(2026, 12, 16),
        interview_time=time(14, 30),
    )
    try:
        assert (await repo.get(booking.id)) is not None
        listed = await repo.list_by_session(session_id)
        assert [b.id for b in listed] == [booking.id]
    finally:
        await db_session.delete(booking)
        await db_session.commit()
