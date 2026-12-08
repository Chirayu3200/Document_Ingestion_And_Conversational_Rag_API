from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import deps
from app.api.routes import chat
from app.core.exceptions import (
    LLMError,
    LLMTimeoutError,
    RedisMemoryError,
    register_exception_handlers,
)
from app.infrastructure.redis_memory import RedisMemory
from app.schemas.chat import ChatMessage, ChatResponse, SourceInfo
from app.services.chat import ChatService
from app.services.rag import RagAnswer
from tests.fakes import FakeRedis

SOURCE = SourceInfo(
    document_id="doc-1",
    filename="sample.txt",
    page_number=None,
    chunk_index=0,
    score=0.8,
    snippet="Chunking splits...",
)
ANSWER = "Chunking splits documents [1]."


def make_service(
    booking_reply: str | None = None,
) -> tuple[ChatService, RedisMemory, AsyncMock, FakeRedis]:
    fake = FakeRedis()
    memory = RedisMemory(fake, ttl_seconds=60, max_messages=20)  # type: ignore[arg-type]
    rag = AsyncMock()
    rag.answer.return_value = RagAnswer(ANSWER, [SOURCE])
    booking = AsyncMock()
    booking.handle.return_value = booking_reply  # None means "not a booking message"
    return ChatService(memory, rag, booking), memory, rag, fake


# ---------- Service ----------


async def test_first_message_starts_with_empty_history() -> None:
    service, _, rag, _ = make_service()

    await service.handle("s1", "What is chunking?")

    rag.answer.assert_awaited_once_with("What is chunking?", [])


async def test_response_contains_answer_intent_and_sources() -> None:
    service, _, _, _ = make_service()

    response = await service.handle("s1", "What is chunking?")

    assert response.session_id == "s1"
    assert response.response == ANSWER
    assert response.intent == "rag"
    assert response.sources == [SOURCE]


async def test_user_and_assistant_messages_are_saved() -> None:
    service, memory, _, _ = make_service()

    await service.handle("s1", "What is chunking?")

    assert await memory.get_history("s1") == [
        ChatMessage(role="user", content="What is chunking?"),
        ChatMessage(role="assistant", content=ANSWER),
    ]


async def test_second_turn_receives_the_first_turn() -> None:
    service, _, rag, _ = make_service()

    await service.handle("s1", "first question")
    await service.handle("s1", "second question")

    second_history = rag.answer.await_args_list[1].args[1]
    assert [m.content for m in second_history] == ["first question", ANSWER]


async def test_sessions_do_not_share_history() -> None:
    service, _, rag, _ = make_service()

    await service.handle("s1", "private question")
    await service.handle("s2", "another question")

    assert rag.answer.await_args_list[1].args[1] == []


async def test_failed_answer_saves_nothing() -> None:
    service, memory, rag, _ = make_service()
    rag.answer.side_effect = LLMError("down")

    with pytest.raises(LLMError):
        await service.handle("s1", "What is chunking?")

    assert await memory.get_history("s1") == []


async def test_redis_outage_stops_before_answering() -> None:
    service, _, rag, fake = make_service()
    fake.fail = True

    with pytest.raises(RedisMemoryError):
        await service.handle("s1", "What is chunking?")

    rag.answer.assert_not_awaited()


async def test_booking_reply_skips_rag_and_history() -> None:
    service, memory, rag, _ = make_service(booking_reply="Certainly! May I have your full name?")

    response = await service.handle("s1", "I want to book an interview")

    assert response.intent == "booking"
    assert response.response == "Certainly! May I have your full name?"
    assert response.sources == []
    rag.answer.assert_not_awaited()
    assert await memory.get_history("s1") == []  # booking turns stay out of the RAG history


async def test_non_booking_message_still_uses_rag() -> None:
    service, _, rag, _ = make_service(booking_reply=None)

    response = await service.handle("s1", "What is chunking?")

    assert response.intent == "rag"
    rag.answer.assert_awaited_once()


# ---------- Route ----------


@pytest.fixture
async def chat_client() -> AsyncIterator[tuple[AsyncClient, AsyncMock]]:
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(chat.router, prefix="/api")
    service = AsyncMock()
    service.handle.return_value = ChatResponse(
        session_id="demo-1", response=ANSWER, intent="rag", sources=[SOURCE]
    )
    app.dependency_overrides[deps.get_chat_service] = lambda: service
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client, service


async def test_chat_returns_the_service_response(
    chat_client: tuple[AsyncClient, AsyncMock],
) -> None:
    client, service = chat_client

    response = await client.post(
        "/api/chat", json={"session_id": "demo-1", "message": "  What is chunking?  "}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "demo-1"
    assert body["response"] == ANSWER
    assert body["intent"] == "rag"
    assert body["sources"][0]["filename"] == "sample.txt"
    service.handle.assert_awaited_once_with("demo-1", "What is chunking?")  # whitespace stripped


@pytest.mark.parametrize("session_id", ["has space", "a/b", ""])
async def test_chat_rejects_bad_session_id(
    chat_client: tuple[AsyncClient, AsyncMock], session_id: str
) -> None:
    client, service = chat_client
    response = await client.post("/api/chat", json={"session_id": session_id, "message": "hi"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    service.handle.assert_not_awaited()


@pytest.mark.parametrize("message", ["", "   "])
async def test_chat_rejects_blank_message(
    chat_client: tuple[AsyncClient, AsyncMock], message: str
) -> None:
    client, service = chat_client
    response = await client.post("/api/chat", json={"session_id": "s1", "message": message})
    assert response.status_code == 422
    service.handle.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (LLMError("boom"), 502, "llm_error"),
        (LLMTimeoutError(), 504, "llm_timeout"),
        (RedisMemoryError(), 503, "redis_error"),
    ],
)
async def test_chat_maps_service_errors_to_http_status(
    chat_client: tuple[AsyncClient, AsyncMock], error: Exception, status: int, code: str
) -> None:
    client, service = chat_client
    service.handle.side_effect = error
    response = await client.post("/api/chat", json={"session_id": "s1", "message": "hi"})
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
