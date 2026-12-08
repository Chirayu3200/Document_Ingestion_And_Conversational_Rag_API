"""Chat orchestration: conversation memory around the RAG pipeline."""

import logging

from app.infrastructure.redis_memory import RedisMemory
from app.schemas.chat import ChatMessage, ChatResponse
from app.services.rag import RagService

logger = logging.getLogger(__name__)


class ChatService:
    """Handle one chat turn: load history, answer, then remember the turn."""

    def __init__(self, memory: RedisMemory, rag: RagService) -> None:
        self._memory = memory
        self._rag = rag

    async def handle(self, session_id: str, message: str) -> ChatResponse:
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
        logger.info("Handled chat turn (history length before: %d)", len(history))
        return ChatResponse(
            session_id=session_id,
            response=result.answer,
            intent="rag",
            sources=result.sources,
        )
