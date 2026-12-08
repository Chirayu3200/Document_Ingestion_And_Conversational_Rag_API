"""LLM access: a small provider-neutral interface and a Gemini implementation."""

import asyncio
import logging
from typing import Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.config import Settings
from app.core.exceptions import LLMError, LLMTimeoutError

logger = logging.getLogger(__name__)

_HTTP_RATE_LIMITED = 429
_HTTP_REJECTED = (400, 401, 403, 404)
_HTTP_BACKSTOP_SECONDS = 5  # the SDK's own timeout is longer than ours, so ours fires first


class LLMClient(Protocol):
    """What the rest of the app needs from any LLM provider."""

    @property
    def model_name(self) -> str: ...

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        """Return the model's text reply. Raises LLMError or LLMTimeoutError."""
        ...

    async def close(self) -> None: ...


class GeminiLLM:
    """LLMClient backed by the Google Gemini API."""

    def __init__(
        self,
        client: genai.Client,
        model: str,
        *,
        timeout_seconds: float,
        temperature: float,
        max_output_tokens: int,
    ) -> None:
        self._client = client
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens

    @property
    def model_name(self) -> str:
        return self._model

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self._temperature,
            max_output_tokens=self._max_output_tokens,
        )
        try:
            async with asyncio.timeout(self._timeout_seconds):
                response = await self._client.aio.models.generate_content(
                    model=self._model, contents=user_prompt, config=config
                )
        except TimeoutError as exc:
            logger.error("Gemini request timed out after %.0f seconds", self._timeout_seconds)
            raise LLMTimeoutError() from exc
        except genai_errors.APIError as exc:
            logger.error("Gemini API error %s: %s", exc.code, exc)
            raise LLMError(_describe_api_error(exc.code)) from exc
        except Exception as exc:
            # The SDK and its HTTP layer raise many types; report them all alike.
            logger.error("Unexpected Gemini failure: %s", exc)
            raise LLMError("The language model request failed unexpectedly.") from exc

        text = response.text
        if not text or not text.strip():
            raise LLMError(
                f"The language model returned no text (finish reason: {_finish_reason(response)})."
            )
        return text.strip()

    async def close(self) -> None:
        """Release the HTTP client, ignoring errors during shutdown."""
        try:
            await self._client.aio.aclose()
        except Exception as exc:
            logger.warning("Error while closing the Gemini client: %s", exc)


def _describe_api_error(code: int) -> str:
    """A client-safe message. It never includes the raw provider response."""
    if code == _HTTP_RATE_LIMITED:
        return "The language model is rate-limited or out of quota. Try again shortly."
    if code in _HTTP_REJECTED:
        return (
            f"The language model rejected the request (HTTP {code}). "
            "Check GEMINI_API_KEY and GEMINI_MODEL."
        )
    return f"The language model service returned an error (HTTP {code})."


def _finish_reason(response: types.GenerateContentResponse) -> str:
    candidates = response.candidates
    if candidates and candidates[0].finish_reason is not None:
        return str(candidates[0].finish_reason)
    return "unknown"


def create_llm_client(settings: Settings) -> LLMClient:
    """Build the configured LLM client. Raises LLMError if it is not usable."""
    provider = settings.llm_provider.lower()
    if provider != "gemini":
        raise LLMError(f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Supported: gemini.")
    api_key = settings.gemini_api_key.get_secret_value()
    if not api_key:
        raise LLMError("GEMINI_API_KEY is not set.")
    http_timeout_ms = int((settings.llm_timeout_seconds + _HTTP_BACKSTOP_SECONDS) * 1000)
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=http_timeout_ms))
    return GeminiLLM(
        client,
        settings.gemini_model,
        timeout_seconds=settings.llm_timeout_seconds,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_output_tokens,
    )
