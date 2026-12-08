"""Data access for interview bookings."""

import logging
import uuid
from datetime import date, time

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Booking, BookingStatus
from app.repositories.base import translate_db_errors

logger = logging.getLogger(__name__)


class BookingRepository:
    """Persist and read confirmed bookings."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_confirmed(
        self,
        *,
        session_id: str,
        candidate_name: str,
        email: str,
        interview_date: date,
        interview_time: time,
    ) -> Booking:
        """Save a confirmed booking. If the same candidate slot already exists,
        return the existing booking instead of creating a duplicate."""
        async with translate_db_errors(self._session, "saving the booking"):
            booking = await self._insert_or_get_existing(
                session_id=session_id,
                candidate_name=candidate_name,
                email=email,
                interview_date=interview_date,
                interview_time=interview_time,
            )
        return booking

    async def get(self, booking_id: uuid.UUID) -> Booking | None:
        """Return a booking by id, or None."""
        async with translate_db_errors(self._session, "reading the booking"):
            booking = await self._session.get(Booking, booking_id)
        return booking

    async def list_by_session(self, session_id: str) -> list[Booking]:
        """Return all bookings made in a chat session, oldest first."""
        statement = (
            select(Booking).where(Booking.session_id == session_id).order_by(Booking.created_at)
        )
        async with translate_db_errors(self._session, "listing bookings"):
            result = await self._session.execute(statement)
            bookings = list(result.scalars().all())
        return bookings

    async def _find_duplicate(
        self, email: str, interview_date: date, interview_time: time
    ) -> Booking | None:
        statement = select(Booking).where(
            Booking.email == email,
            Booking.interview_date == interview_date,
            Booking.interview_time == interview_time,
        )
        result = await self._session.execute(statement)
        return result.scalar_one_or_none()

    async def _insert_or_get_existing(
        self,
        *,
        session_id: str,
        candidate_name: str,
        email: str,
        interview_date: date,
        interview_time: time,
    ) -> Booking:
        existing = await self._find_duplicate(email, interview_date, interview_time)
        if existing is not None:
            logger.info("Duplicate booking request; returning existing booking %s", existing.id)
            return existing

        booking = Booking(
            session_id=session_id,
            candidate_name=candidate_name,
            email=email,
            interview_date=interview_date,
            interview_time=interview_time,
            status=BookingStatus.CONFIRMED.value,
        )
        self._session.add(booking)
        try:
            await self._session.commit()
        except IntegrityError:
            # Another request inserted the same slot between our check and commit.
            await self._session.rollback()
            existing = await self._find_duplicate(email, interview_date, interview_time)
            if existing is None:
                raise
            return existing
        await self._session.refresh(booking)
        return booking
