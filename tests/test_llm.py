import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import errors as genai_errors
from pydantic import SecretStr

from app.core.config import Settings
from app.core.exceptions import LLMError, LLMTimeoutError
from app.services.llm import GeminiLLM, LLMClient, create_llm_client

DB_URL = "postgresql+asyncpg://t:t@localhost/t"


def make_llm(client: MagicMock, timeout: float = 5.0) -> GeminiLLM:
    return GeminiLLM(
        client, "test-model", timeout_seconds=timeout, temperature=0.1, max_output_tokens=256
    )


def fake_client(response: object | None = None, error: BaseException | None = None) -> MagicMock:
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(return_value=response, side_effect=error)
    client.aio.aclose = AsyncMock()
    return client


async def test_generate_returns_stripped_text() -> None:
    client = fake_client(SimpleNamespace(text="  Hello there \n", candidates=[]))
    assert await make_llm(client).generate(system_prompt="s", user_prompt="u") == "Hello there"


async def test_generate_sends_prompts_and_settings() -> None:
    client = fake_client(SimpleNamespace(text="ok", candidates=[]))

    await make_llm(client).generate(system_prompt="SYSTEM", user_prompt="USER")

    kwargs = client.aio.models.generate_content.await_args.kwargs
    assert kwargs["model"] == "test-model"
    assert kwargs["contents"] == "USER"
    assert kwargs["config"].system_instruction == "SYSTEM"
    assert kwargs["config"].temperature == 0.1
    assert kwargs["config"].max_output_tokens == 256


async def test_empty_reply_raises_with_finish_reason() -> None:
    response = SimpleNamespace(text=None, candidates=[SimpleNamespace(finish_reason="SAFETY")])
    with pytest.raises(LLMError, match="SAFETY"):
        await make_llm(fake_client(response)).generate(system_prompt="s", user_prompt="u")


async def test_api_error_becomes_llm_error() -> None:
    error = genai_errors.ServerError(503, {"error": {"message": "overloaded"}})
    with pytest.raises(LLMError, match="HTTP 503") as info:
        await make_llm(fake_client(error=error)).generate(system_prompt="s", user_prompt="u")
    assert "overloaded" not in info.value.message  # raw provider text is not leaked


async def test_rate_limit_has_a_helpful_message() -> None:
    error = genai_errors.ClientError(429, {"error": {"message": "quota"}})
    with pytest.raises(LLMError, match="rate-limited"):
        await make_llm(fake_client(error=error)).generate(system_prompt="s", user_prompt="u")


async def test_timeout_becomes_llm_timeout_error() -> None:
    async def slow(**_kwargs: object) -> None:
        await asyncio.sleep(5)

    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(side_effect=slow)
    with pytest.raises(LLMTimeoutError):
        await make_llm(client, timeout=0.05).generate(system_prompt="s", user_prompt="u")


async def test_unexpected_failure_becomes_llm_error() -> None:
    client = fake_client(error=RuntimeError("socket exploded"))
    with pytest.raises(LLMError):
        await make_llm(client).generate(system_prompt="s", user_prompt="u")


def test_factory_requires_an_api_key() -> None:
    settings = Settings(database_url=DB_URL, llm_provider="gemini", gemini_api_key=SecretStr(""))
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        create_llm_client(settings)


def test_factory_rejects_unknown_provider() -> None:
    settings = Settings(database_url=DB_URL, llm_provider="mystery")
    with pytest.raises(LLMError, match="Unsupported"):
        create_llm_client(settings)


def test_factory_builds_gemini_client() -> None:
    settings = Settings(
        database_url=DB_URL,
        llm_provider="gemini",
        gemini_api_key=SecretStr("not-a-real-key"),
        gemini_model="some-model",
    )
    llm = create_llm_client(settings)
    assert llm.model_name == "some-model"


# ---------- Integration: real Gemini (uses a tiny amount of your quota) ----------


@pytest.mark.integration
async def test_real_gemini_follows_instructions(real_llm: LLMClient) -> None:
    reply = await real_llm.generate(
        system_prompt="Reply with exactly one word.",
        user_prompt="What is the capital of France?",
    )
    assert "paris" in reply.lower()
