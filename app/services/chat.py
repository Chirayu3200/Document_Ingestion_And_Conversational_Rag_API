"""Chat orchestration: route each message to the booking flow or the RAG pipeline."""

import logging

from app.infrastructure.redis_memory import RedisMemory
from app.schemas.chat import ChatMessage, ChatResponse
from app.services.booking import BookingService
from app.services.rag import RagService

logger = logging.getLogger(__name__)


class ChatService:
    """Handle one chat turn."""

    def __init__(self, memory: RedisMemory, rag: RagService, booking: BookingService) -> None:
        self._memory = memory
        self._rag = rag
        self._booking = booking

    async def handle(self, session_id: str, message: str) -> ChatResponse:
        # The booking service answers only if a booking is pending or the user asks for one.
        # Booking turns are not stored in the chat history: that keeps candidate details
        # out of later RAG prompts, which are sent to the LLM provider.
        booking_reply = await self._booking.handle(session_id, message)
        if booking_reply is not None:
            return ChatResponse(
                session_id=session_id, response=booking_reply, intent="booking", sources=[]
            )

        history = await self._memory.get_history(session_id)
        result = await self._rag.answer(message, history)

        # Saved only after a successful answer, so history never holds an unanswered question.
        await self._memory.append_messages(
            session_id,
            [
                ChatMessage(role="user", content=message),
                ChatMessage(role="assistant", content=result.answer),
            ],
        )
        logger.info("Handled RAG turn (history length before: %d)", len(history))
        return ChatResponse(
            session_id=session_id,
            response=result.answer,
            intent="rag",
            sources=result.sources,
        )
