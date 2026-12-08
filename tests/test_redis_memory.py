import uuid

import pytest
from redis.asyncio import Redis

from app.core.exceptions import RedisMemoryError
from app.infrastructure.redis_memory import RedisMemory
from app.schemas.chat import ChatMessage
from tests.fakes import FakeRedis


def user(text: str) -> ChatMessage:
    return ChatMessage(role="user", content=text)


def assistant(text: str) -> ChatMessage:
    return ChatMessage(role="assistant", content=text)


def make_memory(fake: FakeRedis, max_messages: int = 20) -> RedisMemory:
    return RedisMemory(fake, ttl_seconds=60, max_messages=max_messages)  # type: ignore[arg-type]


# ---------- Conversation history ----------


async def test_messages_roundtrip_in_order() -> None:
    memory = make_memory(FakeRedis())
    await memory.append_messages("s1", [user("hi"), assistant("hello")])
    await memory.append_messages("s1", [user("more"), assistant("sure")])

    history = await memory.get_history("s1")

    assert [m.content for m in history] == ["hi", "hello", "more", "sure"]
    assert [m.role for m in history] == ["user", "assistant", "user", "assistant"]


async def test_sessions_are_isolated() -> None:
    memory = make_memory(FakeRedis())
    await memory.append_messages("s1", [user("for s1")])
    await memory.append_messages("s2", [user("for s2")])

    assert [m.content for m in await memory.get_history("s1")] == ["for s1"]
    assert [m.content for m in await memory.get_history("s2")] == ["for s2"]


async def test_history_keeps_only_the_most_recent_messages() -> None:
    memory = make_memory(FakeRedis(), max_messages=4)
    for number in (1, 2, 3):
        await memory.append_messages("s1", [user(f"u{number}"), assistant(f"a{number}")])

    history = await memory.get_history("s1")

    assert [m.content for m in history] == ["u2", "a2", "u3", "a3"]


async def test_append_sets_a_ttl() -> None:
    fake = FakeRedis()
    await make_memory(fake).append_messages("s1", [user("hi")])
    assert fake.ttls["chat:s1:messages"] == 60


async def test_unknown_session_has_empty_history() -> None:
    assert await make_memory(FakeRedis()).get_history("nobody") == []


async def test_appending_nothing_creates_nothing() -> None:
    fake = FakeRedis()
    await make_memory(fake).append_messages("s1", [])
    assert fake.lists == {}


async def test_clear_history() -> None:
    memory = make_memory(FakeRedis())
    await memory.append_messages("s1", [user("hi")])

    await memory.clear_history("s1")

    assert await memory.get_history("s1") == []


async def test_clearing_history_keeps_pending_booking() -> None:
    memory = make_memory(FakeRedis())
    await memory.append_messages("s1", [user("hi")])
    await memory.set_pending_booking("s1", {"step": "email"})

    await memory.clear_history("s1")

    assert await memory.get_pending_booking("s1") == {"step": "email"}


async def test_damaged_entries_are_skipped() -> None:
    fake = FakeRedis()
    memory = make_memory(fake)
    await memory.append_messages("s1", [user("good")])
    fake.lists["chat:s1:messages"] += ["not json", '{"role": "system", "content": "x"}']

    history = await memory.get_history("s1")

    assert [m.content for m in history] == ["good"]


async def test_read_failure_raises_redis_memory_error() -> None:
    fake = FakeRedis()
    fake.fail = True
    with pytest.raises(RedisMemoryError):
        await make_memory(fake).get_history("s1")


async def test_write_failure_raises_redis_memory_error() -> None:
    fake = FakeRedis()
    fake.fail = True
    with pytest.raises(RedisMemoryError):
        await make_memory(fake).append_messages("s1", [user("hi")])


# ---------- Pending booking state ----------


async def test_pending_booking_roundtrip() -> None:
    fake = FakeRedis()
    memory = make_memory(fake)
    state = {"name": "John Smith", "email": None, "step": "email"}

    await memory.set_pending_booking("s1", state)

    assert await memory.get_pending_booking("s1") == state
    assert fake.ttls["chat:s1:booking"] == 60


async def test_missing_pending_booking_is_none() -> None:
    assert await make_memory(FakeRedis()).get_pending_booking("s1") is None


async def test_clear_pending_booking() -> None:
    memory = make_memory(FakeRedis())
    await memory.set_pending_booking("s1", {"step": "name"})

    await memory.clear_pending_booking("s1")

    assert await memory.get_pending_booking("s1") is None


@pytest.mark.parametrize("raw", ["{broken", "[1, 2, 3]"])
async def test_damaged_pending_booking_is_none(raw: str) -> None:
    fake = FakeRedis()
    fake.strings["chat:s1:booking"] = raw
    assert await make_memory(fake).get_pending_booking("s1") is None


# ---------- Integration: real Redis (needs: docker compose up -d) ----------


@pytest.mark.integration
async def test_real_redis_history_cap_and_ttl(real_redis: Redis) -> None:
    session = f"test-{uuid.uuid4().hex[:8]}"
    memory = RedisMemory(real_redis, ttl_seconds=60, max_messages=4)
    try:
        for number in range(3):
            await memory.append_messages(session, [user(f"u{number}"), assistant(f"a{number}")])

        history = await memory.get_history(session)

        assert [m.content for m in history] == ["u1", "a1", "u2", "a2"]
        assert 0 < await real_redis.ttl(f"chat:{session}:messages") <= 60
    finally:
        await memory.clear_history(session)


@pytest.mark.integration
async def test_real_redis_pending_booking(real_redis: Redis) -> None:
    session = f"test-{uuid.uuid4().hex[:8]}"
    memory = RedisMemory(real_redis, ttl_seconds=60, max_messages=20)
    try:
        await memory.set_pending_booking(session, {"name": "Test", "step": "email"})
        assert await memory.get_pending_booking(session) == {"name": "Test", "step": "email"}
        assert 0 < await real_redis.ttl(f"chat:{session}:booking") <= 60

        await memory.clear_pending_booking(session)
        assert await memory.get_pending_booking(session) is None
    finally:
        await memory.clear_pending_booking(session)
