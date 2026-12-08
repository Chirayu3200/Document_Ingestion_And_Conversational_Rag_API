"""Redis helpers: connection handling, conversation memory and pending-booking state."""

import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.exceptions import RedisMemoryError
from app.schemas.chat import ChatMessage

logger = logging.getLogger(__name__)


def create_redis_client(url: str, timeout_seconds: float) -> Redis:
    """Create an async Redis client. It connects lazily, on first command."""
    return Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=timeout_seconds,
        socket_timeout=timeout_seconds,
    )


async def check_redis_connection(client: Redis) -> bool:
    """Return True if Redis answers PING, False otherwise."""
    try:
        reply = client.ping()
        # redis-py's type hints say ping() may return a plain bool or an awaitable.
        if isinstance(reply, Awaitable):
            await reply
    except (RedisError, OSError) as exc:
        logger.error("Redis connection check failed: %s", exc)
        return False
    return True


async def close_redis_client(client: Redis) -> None:
    """Close the client, ignoring errors during shutdown."""
    try:
        await client.aclose()
    except (RedisError, OSError) as exc:
        logger.warning("Error while closing the Redis client: %s", exc)


def _history_key(session_id: str) -> str:
    return f"chat:{session_id}:messages"


def _booking_key(session_id: str) -> str:
    return f"chat:{session_id}:booking"


class RedisMemory:
    """Per-session conversation history and pending-booking state, stored in Redis."""

    def __init__(self, client: Redis, *, ttl_seconds: int, max_messages: int) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds
        self._max_messages = max_messages

    # ---------- Conversation history ----------

    async def append_messages(self, session_id: str, messages: Sequence[ChatMessage]) -> None:
        """Add messages to the end of the history, trim it, and refresh its TTL."""
        if not messages:
            return
        key = _history_key(session_id)
        payloads = [message.model_dump_json() for message in messages]

        def queue(pipe: Any) -> None:
            pipe.rpush(key, *payloads)
            pipe.ltrim(key, -self._max_messages, -1)  # keep only the newest messages
            pipe.expire(key, self._ttl_seconds)

        await self._execute("saving the conversation", queue, transaction=True)

    async def get_history(self, session_id: str) -> list[ChatMessage]:
        """Return the session's messages, oldest first (empty for an unknown session)."""
        key = _history_key(session_id)
        results = await self._execute(
            "loading the conversation", lambda pipe: pipe.lrange(key, 0, -1), transaction=False
        )
        return _parse_messages(results[0])

    async def clear_history(self, session_id: str) -> None:
        """Delete the session's conversation history."""
        key = _history_key(session_id)
        await self._execute(
            "clearing the conversation", lambda pipe: pipe.delete(key), transaction=False
        )

    # ---------- Pending booking state (used by the booking flow in Phase 9) ----------

    async def set_pending_booking(self, session_id: str, state: Mapping[str, Any]) -> None:
        """Store the in-progress booking, replacing any earlier state and refreshing the TTL."""
        key = _booking_key(session_id)
        payload = json.dumps(dict(state))
        await self._execute(
            "saving the pending booking",
            lambda pipe: pipe.set(key, payload, ex=self._ttl_seconds),
            transaction=False,
        )

    async def get_pending_booking(self, session_id: str) -> dict[str, Any] | None:
        """Return the in-progress booking, or None if there is none (or it is unreadable)."""
        key = _booking_key(session_id)
        results = await self._execute(
            "loading the pending booking", lambda pipe: pipe.get(key), transaction=False
        )
        return _parse_state(results[0])

    async def clear_pending_booking(self, session_id: str) -> None:
        """Delete the in-progress booking."""
        key = _booking_key(session_id)
        await self._execute(
            "clearing the pending booking", lambda pipe: pipe.delete(key), transaction=False
        )

    # ---------- Internals ----------

    async def _execute(
        self, action: str, queue: Callable[[Any], object], *, transaction: bool
    ) -> list[Any]:
        """Run queued commands in one round trip, translating Redis errors."""
        try:
            async with self._client.pipeline(transaction=transaction) as pipe:
                queue(pipe)
                return list(await pipe.execute())
        except (RedisError, OSError) as exc:
            logger.error("Redis error while %s: %s", action, exc)
            raise RedisMemoryError(f"Redis error while {action}.") from exc


def _parse_messages(raw_items: list[str]) -> list[ChatMessage]:
    messages: list[ChatMessage] = []
    for raw in raw_items:
        try:
            messages.append(ChatMessage.model_validate_json(raw))
        except ValidationError:
            logger.warning("Skipping a damaged conversation entry in Redis")
    return messages


def _parse_state(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        state = json.loads(raw)
    except json.JSONDecodeError:
        state = None
    if not isinstance(state, dict):
        logger.warning("Ignoring a damaged pending-booking entry in Redis")
        return None
    return state
