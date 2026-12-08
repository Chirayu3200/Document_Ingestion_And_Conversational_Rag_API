"""Test doubles shared by several test modules."""

from collections.abc import Callable
from typing import Any

from redis.exceptions import ConnectionError as RedisConnectionError


class FakePipeline:
    """Queues commands and runs them on execute(), like a Redis pipeline."""

    def __init__(self, redis: "FakeRedis") -> None:
        self._redis = redis
        self._queue: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def __aenter__(self) -> "FakePipeline":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    def __getattr__(self, name: str) -> Callable[..., "FakePipeline"]:
        def queue_command(*args: Any, **kwargs: Any) -> "FakePipeline":
            self._queue.append((name, args, kwargs))
            return self

        return queue_command

    async def execute(self) -> list[Any]:
        if self._redis.fail:
            raise RedisConnectionError("redis is down")
        return [getattr(self._redis, f"_{name}")(*a, **k) for name, a, k in self._queue]


class FakeRedis:
    """Just enough of Redis for RedisMemory. Set `fail = True` to simulate an outage."""

    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}
        self.strings: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.fail = False

    def pipeline(self, transaction: bool = True) -> FakePipeline:
        return FakePipeline(self)

    def _rpush(self, key: str, *values: str) -> int:
        self.lists.setdefault(key, []).extend(values)
        return len(self.lists[key])

    def _ltrim(self, key: str, start: int, end: int) -> bool:
        items = self.lists.get(key, [])
        self.lists[key] = items[start:] if start < 0 else items[start : end + 1]
        return True

    def _lrange(self, key: str, start: int, end: int) -> list[str]:
        stop = None if end == -1 else end + 1
        return self.lists.get(key, [])[start:stop]

    def _expire(self, key: str, seconds: int) -> bool:
        if key not in self.lists and key not in self.strings:
            return False
        self.ttls[key] = seconds
        return True

    def _get(self, key: str) -> str | None:
        return self.strings.get(key)

    def _set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.strings[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    def _delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            found = self.lists.pop(key, None) is not None or self.strings.pop(key, None) is not None
            self.ttls.pop(key, None)
            removed += int(found)
        return removed
