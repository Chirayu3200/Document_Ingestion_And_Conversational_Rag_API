"""Interview booking workflow: a deterministic state machine backed by Redis."""

import logging
from collections.abc import Callable
from datetime import datetime

from pydantic import ValidationError

from app.core.exceptions import InvalidBookingError, RedisMemoryError
from app.infrastructure.redis_memory import RedisMemory
from app.prompts import booking as texts
from app.repositories.booking_repo import BookingRepository
from app.schemas.booking import BookingDraft, BookingField, BookingStage
from app.services import booking_parser as parser
from app.services import booking_rules as rules
from app.services.booking_extractor import BookingDetailsExtractor

logger = logging.getLogger(__name__)


class BookingService:
    """Collect, validate, confirm and persist an interview booking over several turns.

    Pending state lives in Redis. A booking reaches PostgreSQL only through
    `_finalise`, after the user has explicitly confirmed a complete, valid draft.
    """

    def __init__(
        self,
        memory: RedisMemory,
        bookings: BookingRepository,
        extractor: BookingDetailsExtractor,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._memory = memory
        self._bookings = bookings
        self._extractor = extractor
        self._clock = clock

    async def handle(self, session_id: str, message: str) -> str | None:
        """Return the booking reply, or None if this message is not part of a booking."""
        draft = await self._load_draft(session_id)
        if draft is None:
            if not parser.is_booking_request(message):
                return None
            return await self._collect(session_id, BookingDraft(), message, fresh=True)
        if parser.is_cancel(message):
            await self._memory.clear_pending_booking(session_id)
            return texts.CANCELLED
        if draft.stage is BookingStage.CONFIRMING:
            return await self._confirm_stage(session_id, draft, message)
        return await self._collect(session_id, draft, message, fresh=False)

    # ---------- Collecting ----------

    async def _collect(
        self, session_id: str, draft: BookingDraft, message: str, *, fresh: bool
    ) -> str:
        now = self._clock()
        asked = draft.next_missing()
        found = await self._extractor.extract_details(
            message, now=now, expected_field=asked if not fresh else None
        )
        changed = _merge(draft, found)
        errors = list(found.errors)
        if (problem := _revalidate(draft, now)) is not None:
            errors.append(problem)

        missing = draft.next_missing()
        if missing is None:
            draft.stage = BookingStage.CONFIRMING
            await self._save(session_id, draft)
            return _with_notices(errors, texts.confirmation_prompt(draft.to_details()))

        await self._save(session_id, draft)
        parts = list(errors)
        if fresh:
            parts.insert(0, texts.INTRO)
        elif not errors:
            parts.append(texts.THANKS if changed else texts.hint_for(missing))
        parts.append(texts.question_for(missing))
        return " ".join(parts)

    # ---------- Confirming ----------

    async def _confirm_stage(self, session_id: str, draft: BookingDraft, message: str) -> str:
        now = self._clock()
        found = await self._extractor.extract_details(
            message, now=now, expected_field=None
        )
        changed = _merge(draft, found)
        errors = list(found.errors)
        if changed:
            draft.awaiting_change = False
            if (problem := _revalidate(draft, now)) is not None:
                errors.append(problem)

        missing = draft.next_missing()
        if missing is not None:  # a re-check emptied a field: go back to collecting
            draft.stage = BookingStage.COLLECTING
            await self._save(session_id, draft)
            return " ".join([*errors, texts.question_for(missing)])

        if changed or errors:
            await self._save(session_id, draft)
            notices = [*errors, texts.UPDATED] if changed else errors
            return _with_notices(notices, texts.confirmation_prompt(draft.to_details()))

        if draft.awaiting_change or parser.is_negative(message) or parser.wants_change(message):
            return await self._start_change(session_id, draft, message)
        if parser.is_affirmative(message):
            return await self._finalise(session_id, draft, now)
        return texts.CONFIRM_REMINDER

    async def _start_change(self, session_id: str, draft: BookingDraft, message: str) -> str:
        for field_name in parser.mentioned_fields(message):
            _clear_field(draft, field_name)
        missing = draft.next_missing()
        if missing is None:  # no field was named: ask which one
            draft.awaiting_change = True
            await self._save(session_id, draft)
            return texts.ASK_WHICH_CHANGE
        draft.stage = BookingStage.COLLECTING
        draft.awaiting_change = False
        await self._save(session_id, draft)
        return texts.question_for(missing)

    async def _finalise(self, session_id: str, draft: BookingDraft, now: datetime) -> str:
        """Save the booking. The success message is built only after the commit succeeds."""
        if (problem := _revalidate(draft, now)) is not None:
            draft.stage = BookingStage.COLLECTING
            await self._save(session_id, draft)
            missing = draft.next_missing()
            return f"{problem} {texts.question_for(missing)}" if missing else problem

        details = draft.to_details()  # raises InvalidBookingError if incomplete
        booking = await self._bookings.create_confirmed(
            session_id=session_id,
            candidate_name=details.name,
            email=details.email,
            interview_date=details.interview_date,
            interview_time=details.interview_time,
        )
        try:
            await self._memory.clear_pending_booking(session_id)
        except RedisMemoryError:
            # The booking IS saved. Re-confirming later returns the same booking (no duplicate).
            logger.warning("Booking %s saved, but the pending state was not cleared", booking.id)
        logger.info("Booking %s confirmed", booking.id)
        return texts.confirmed_reply(details, str(booking.id))

    # ---------- State ----------

    async def _load_draft(self, session_id: str) -> BookingDraft | None:
        state = await self._memory.get_pending_booking(session_id)
        if state is None:
            return None
        try:
            return BookingDraft.model_validate(state)
        except ValidationError:
            logger.warning("Ignoring an unreadable pending booking")
            return None

    async def _save(self, session_id: str, draft: BookingDraft) -> None:
        await self._memory.set_pending_booking(session_id, draft.model_dump(mode="json"))


def _merge(draft: BookingDraft, found: parser.ExtractedDetails) -> bool:
    """Copy newly found values into the draft. Returns True if anything changed."""
    changed = False
    if found.name is not None and found.name != draft.name:
        draft.name, changed = found.name, True
    if found.email is not None and found.email != draft.email:
        draft.email, changed = found.email, True
    if found.interview_date is not None and found.interview_date != draft.interview_date:
        draft.interview_date, changed = found.interview_date, True
    if found.interview_time is not None and found.interview_time != draft.interview_time:
        draft.interview_time, changed = found.interview_time, True
    return changed


def _revalidate(draft: BookingDraft, now: datetime) -> str | None:
    """Re-check the date and slot against the current time. Clears the offending field."""
    if draft.interview_date is not None:
        try:
            rules.validate_date(draft.interview_date, now.date())
        except InvalidBookingError as exc:
            draft.interview_date = None
            return exc.message
        if draft.interview_time is not None:
            try:
                rules.validate_slot(draft.interview_date, draft.interview_time, now)
            except InvalidBookingError as exc:
                draft.interview_time = None
                return exc.message
    return None


def _clear_field(draft: BookingDraft, field_name: BookingField) -> None:
    if field_name == "name":
        draft.name = None
    elif field_name == "email":
        draft.email = None
    elif field_name == "interview_date":
        draft.interview_date = None
    else:
        draft.interview_time = None


def _with_notices(notices: list[str], body: str) -> str:
    return f"{' '.join(notices)}\n\n{body}" if notices else body
