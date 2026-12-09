import uuid
from collections.abc import Callable
from datetime import datetime, time
from typing import Any

import pytest
from redis.asyncio import Redis
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import DatabaseError, RedisMemoryError
from app.db.models import Booking
from app.infrastructure.redis_memory import RedisMemory
from app.repositories.booking_repo import BookingRepository
from app.services import booking_parser
from app.services.booking import BookingService
from tests.fakes import FakeRedis

NOW = datetime(2026, 12, 8, 12, 0)


class FakeBookingRepository:
    """In-memory stand-in for BookingRepository."""

    def __init__(self, *, fail: bool = False) -> None:
        self.saved: list[Booking] = []
        self.fail = fail

    async def create_confirmed(
        self,
        *,
        session_id: str,
        candidate_name: str,
        email: str,
        interview_date: Any,
        interview_time: time,
    ) -> Booking:
        if self.fail:
            raise DatabaseError("db down")
        booking = Booking(
            id=uuid.uuid4(),
            session_id=session_id,
            candidate_name=candidate_name,
            email=email,
            interview_date=interview_date,
            interview_time=interview_time,
            status="confirmed",
            created_at=NOW,
        )
        self.saved.append(booking)
        return booking


class ClearFailsMemory(RedisMemory):
    async def clear_pending_booking(self, session_id: str) -> None:
        raise RedisMemoryError("cannot clear")


class DeterministicBookingExtractor:
    """Keep state-machine tests independent of an external LLM."""

    async def extract_details(
        self, message: str, *, now: datetime, expected_field: str | None
    ) -> booking_parser.ExtractedDetails:
        return booking_parser.extract_details(
            message, now=now, expecting_name=expected_field == "name"
        )


def make_booking(
    *,
    fail_db: bool = False,
    clock: Callable[[], datetime] = lambda: NOW,
    memory: RedisMemory | None = None,
) -> tuple[BookingService, RedisMemory, FakeBookingRepository, FakeRedis]:
    fake = FakeRedis()
    memory = memory or RedisMemory(fake, ttl_seconds=60, max_messages=20)  # type: ignore[arg-type]
    repo = FakeBookingRepository(fail=fail_db)
    service = BookingService(
        memory,
        repo,
        DeterministicBookingExtractor(),
        clock=clock,  # type: ignore[arg-type]
    )
    return service, memory, repo, fake


async def say(service: BookingService, text: str, session: str = "s1") -> str:
    reply = await service.handle(session, text)
    assert reply is not None, f"expected a booking reply to {text!r}"
    return reply


def booking_message(date_text: str = "December 15, 2026", time_text: str = "10:00 AM") -> str:
    return (
        "I want to book an interview, my name is John Smith, "
        f"email john@example.com on {date_text} at {time_text}"
    )


async def pending(memory: RedisMemory, session: str = "s1") -> dict[str, Any]:
    state = await memory.get_pending_booking(session)
    assert state is not None
    return state


# ---------- Routing ----------


@pytest.mark.parametrize("text", ["What is chunking?", "yes", "Summarize the document"])
async def test_non_booking_messages_are_left_alone(text: str) -> None:
    service, memory, repo, _ = make_booking()
    assert await service.handle("s1", text) is None
    assert await memory.get_pending_booking("s1") is None
    assert repo.saved == []


async def test_booking_intent_starts_a_pending_booking() -> None:
    service, memory, _, fake = make_booking()

    reply = await say(service, "I want to book an interview.")

    assert "full name" in reply
    state = await pending(memory)
    assert state["stage"] == "collecting"
    assert state["name"] is None
    assert fake.ttls["chat:s1:booking"] == 60


# ---------- The conversation from the spec ----------


async def test_full_conversation_saves_only_after_confirmation() -> None:
    service, memory, repo, _ = make_booking()

    assert "full name" in await say(service, "I want to book an interview.")
    assert "email" in (await say(service, "John Smith")).lower()
    assert "date" in (await say(service, "john@example.com")).lower()
    assert "time" in (await say(service, "December 15, 2026")).lower()
    summary = await say(service, "10:00 AM")

    assert "Please confirm your booking" in summary
    for expected in ("John Smith", "john@example.com", "December 15, 2026", "10:00 AM"):
        assert expected in summary
    assert repo.saved == []  # nothing saved before confirmation

    reply = await say(service, "Yes, confirm it")

    assert "recorded successfully" in reply
    [booking] = repo.saved
    assert booking.candidate_name == "John Smith"
    assert booking.email == "john@example.com"
    assert booking.interview_date.isoformat() == "2026-12-15"
    assert booking.interview_time == time(10, 0)
    assert booking.session_id == "s1"
    assert await memory.get_pending_booking("s1") is None  # state cleared


async def test_all_details_in_one_message_go_straight_to_confirmation() -> None:
    service, memory, repo, _ = make_booking()

    reply = await say(service, booking_message())

    assert "Please confirm your booking" in reply
    assert (await pending(memory))["stage"] == "confirming"
    assert repo.saved == []


async def test_sessions_do_not_share_bookings() -> None:
    service, _, repo, _ = make_booking()
    await say(service, booking_message(), "s1")

    assert await service.handle("s2", "yes") is None
    assert repo.saved == []


# ---------- Validation ----------


@pytest.mark.parametrize("answer", ["john@", "john.example.com", "john@@example.com"])
async def test_invalid_email_is_not_stored(answer: str) -> None:
    service, memory, _, _ = make_booking()
    await say(service, "I want to book an interview")
    await say(service, "John Smith")

    reply = await say(service, answer)

    assert "email" in reply.lower()
    assert (await pending(memory))["email"] is None


@pytest.mark.parametrize("answer", ["Madonna", "John123 Smith", "What is chunking?"])
async def test_invalid_name_is_not_stored(answer: str) -> None:
    service, memory, _, _ = make_booking()
    await say(service, "I want to book an interview")

    reply = await say(service, answer)

    assert "full name" in reply
    assert (await pending(memory))["name"] is None


async def _at_date_stage(service: BookingService) -> None:
    await say(service, "I want to book an interview")
    await say(service, "John Smith")
    await say(service, "john@example.com")


@pytest.mark.parametrize(
    ("answer", "fragment"),
    [
        ("December 1, 2026", "past"),
        ("February 30, 2027", "calendar"),
        ("December 15, 2028", "365"),
        ("sometime soon", "couldn't understand that date"),
    ],
)
async def test_invalid_dates_are_rejected(answer: str, fragment: str) -> None:
    service, memory, _, _ = make_booking()
    await _at_date_stage(service)

    reply = await say(service, answer)

    assert fragment in reply
    state = await pending(memory)
    assert state["interview_date"] is None
    assert state["stage"] == "collecting"


@pytest.mark.parametrize("answer", ["8:00 AM", "6:30 PM", "20:00"])
async def test_time_outside_interview_hours_is_rejected(answer: str) -> None:
    service, memory, _, _ = make_booking()
    await _at_date_stage(service)
    await say(service, "December 15, 2026")

    reply = await say(service, answer)

    assert "9:00 AM" in reply
    assert (await pending(memory))["interview_time"] is None


async def test_impossible_time_is_rejected() -> None:
    service, memory, _, _ = make_booking()
    await _at_date_stage(service)
    await say(service, "December 15, 2026")

    reply = await say(service, "13pm")

    assert "valid time" in reply
    assert (await pending(memory))["interview_time"] is None


async def test_time_that_already_passed_today_is_rejected() -> None:
    service, memory, _, _ = make_booking()

    reply = await say(service, booking_message("December 8, 2026", "10:00 AM"))

    assert "already passed" in reply
    state = await pending(memory)
    assert state["interview_date"] == "2026-12-08"
    assert state["interview_time"] is None


# ---------- Corrections ----------


async def test_correcting_an_earlier_detail_while_collecting() -> None:
    service, memory, _, _ = make_booking()
    await _at_date_stage(service)

    reply = await say(service, "Actually my email is jane@example.com")

    assert "date" in reply.lower()  # still asking for the date
    assert (await pending(memory))["email"] == "jane@example.com"


async def test_correcting_the_time_at_confirmation() -> None:
    service, _, repo, _ = make_booking()
    await say(service, booking_message())

    reply = await say(service, "Actually, change the time to 11:30 AM")

    assert "11:30 AM" in reply
    assert "Please confirm your booking" in reply
    assert repo.saved == []

    await say(service, "yes")

    assert repo.saved[0].interview_time == time(11, 30)


async def test_correcting_the_name_at_confirmation() -> None:
    service, _, repo, _ = make_booking()
    await say(service, booking_message())

    reply = await say(service, "Actually, my name is Jane Doe")
    assert "Jane Doe" in reply

    await say(service, "yes")
    assert repo.saved[0].candidate_name == "Jane Doe"


async def test_saying_no_then_naming_a_field_reopens_that_field() -> None:
    service, memory, repo, _ = make_booking()
    await say(service, booking_message())

    assert "Which detail" in await say(service, "no")
    assert "What time" in await say(service, "time")
    assert (await pending(memory))["interview_time"] is None
    assert "3:00 PM" in await say(service, "3:00 PM")

    await say(service, "yes")

    assert repo.saved[0].interview_time == time(15, 0)


# ---------- Confirmation is required ----------


@pytest.mark.parametrize("answer", ["maybe", "what time is it?", "hmm", "no"])
async def test_nothing_is_saved_without_an_explicit_yes(answer: str) -> None:
    service, memory, repo, _ = make_booking()
    await say(service, booking_message())

    await say(service, answer)

    assert repo.saved == []
    assert await memory.get_pending_booking("s1") is not None


async def test_yes_with_a_new_detail_updates_instead_of_saving() -> None:
    service, _, repo, _ = make_booking()
    await say(service, booking_message())

    reply = await say(service, "yes, but 2:00 PM please")

    assert "Please confirm your booking" in reply
    assert repo.saved == []


async def test_cancel_clears_the_pending_booking() -> None:
    service, memory, repo, _ = make_booking()
    await say(service, "I want to book an interview")

    reply = await say(service, "cancel")

    assert "cancelled" in reply.lower()
    assert await memory.get_pending_booking("s1") is None
    assert repo.saved == []
    assert await service.handle("s1", "What is chunking?") is None


# ---------- Persistence failures ----------


async def test_database_failure_is_not_reported_as_success() -> None:
    service, memory, repo, _ = make_booking(fail_db=True)
    await say(service, booking_message())

    with pytest.raises(DatabaseError):
        await service.handle("s1", "yes")

    assert (await pending(memory))["stage"] == "confirming"  # kept so the user can retry
    repo.fail = False

    reply = await say(service, "yes")

    assert "recorded successfully" in reply
    assert len(repo.saved) == 1
    assert await memory.get_pending_booking("s1") is None


async def test_failure_to_clear_state_after_saving_still_confirms() -> None:
    fake = FakeRedis()
    memory = ClearFailsMemory(fake, ttl_seconds=60, max_messages=20)  # type: ignore[arg-type]
    service, _, repo, _ = make_booking(memory=memory)
    await say(service, booking_message())

    reply = await say(service, "yes")

    assert "recorded successfully" in reply
    assert len(repo.saved) == 1


async def test_redis_outage_stops_the_booking_flow() -> None:
    service, _, repo, fake = make_booking()
    fake.fail = True

    with pytest.raises(RedisMemoryError):
        await service.handle("s1", "I want to book an interview")

    assert repo.saved == []


async def test_slot_that_expires_before_confirmation_is_not_saved() -> None:
    clock_value = [NOW]
    service, memory, repo, _ = make_booking(clock=lambda: clock_value[0])
    await say(service, booking_message("December 9, 2026"))
    clock_value[0] = datetime(2026, 12, 10, 12, 0)  # a day passes before the user answers

    reply = await say(service, "yes")

    assert "past" in reply
    assert repo.saved == []
    state = await pending(memory)
    assert state["stage"] == "collecting"
    assert state["interview_date"] is None


# ---------- Integration: real PostgreSQL and Redis ----------


@pytest.mark.integration
async def test_confirmed_booking_is_stored_in_postgres(
    db_session: AsyncSession, real_redis: Redis
) -> None:
    session_id = f"p9-{uuid.uuid4().hex[:8]}"
    memory = RedisMemory(real_redis, ttl_seconds=60, max_messages=20)
    service = BookingService(
        memory,
        BookingRepository(db_session),
        DeterministicBookingExtractor(),
        clock=lambda: NOW,
    )
    message = (
        "I want to book an interview, my name is Test Candidate, "
        f"email {session_id}@example.com on December 15, 2026 at 10:00 AM"
    )

    def rows_for_session() -> Any:
        return select(Booking).where(Booking.session_id == session_id)

    try:
        await say(service, message, session_id)
        assert (await db_session.execute(rows_for_session())).first() is None  # not yet

        reply = await say(service, "yes", session_id)

        assert "recorded successfully" in reply
        rows = (await db_session.execute(rows_for_session())).scalars().all()
        assert len(rows) == 1
        assert rows[0].candidate_name == "Test Candidate"
        assert rows[0].email == f"{session_id}@example.com"
        assert rows[0].interview_date.isoformat() == "2026-12-15"
        assert rows[0].interview_time == time(10, 0)
        assert rows[0].status == "confirmed"
        assert await memory.get_pending_booking(session_id) is None
    finally:
        await memory.clear_pending_booking(session_id)
        await db_session.rollback()
        await db_session.execute(delete(Booking).where(Booking.session_id == session_id))
        await db_session.commit()
