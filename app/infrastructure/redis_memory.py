"""Redis connection helpers.

The conversation-memory and pending-booking methods are added in Phase 8.
"""

import logging
from collections.abc import Awaitable

from redis.asyncio import Redis
from redis.exceptions import RedisError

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
