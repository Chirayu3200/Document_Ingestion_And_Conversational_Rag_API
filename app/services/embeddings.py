"""Embedding service: loads the model once and turns text into vectors."""

import asyncio
import logging
from typing import Any, Protocol, cast

from app.core.exceptions import EmbeddingError, InvalidRequestError

logger = logging.getLogger(__name__)


class SupportsEncode(Protocol):
    """The small part of a SentenceTransformer that we use (also easy to fake in tests)."""

    def encode(self, sentences: list[str], **kwargs: Any) -> Any: ...

    def get_sentence_embedding_dimension(self) -> int | None: ...


class EmbeddingService:
    """Generate document and query embeddings with one shared model."""

    def __init__(
        self,
        model: SupportsEncode,
        model_name: str,
        dimension: int,
        batch_size: int = 32,
    ) -> None:
        actual = model.get_sentence_embedding_dimension()
        if actual != dimension:
            raise EmbeddingError(
                f"Model '{model_name}' produces {actual}-dimension vectors, "
                f"but EMBEDDING_DIMENSION is {dimension}."
            )
        self._model = model
        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunk texts, returning one vector per text in the same order."""
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise EmbeddingError("Cannot embed empty text.")
        return await asyncio.to_thread(self._encode, texts)

    async def embed_query(self, text: str) -> list[float]:
        """Embed a user question with the same model and settings as the documents."""
        if not text.strip():
            raise InvalidRequestError("The query text is empty.")
        vectors = await asyncio.to_thread(self._encode, [text])
        return vectors[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        """Blocking encode. Runs in a worker thread."""
        try:
            raw = self._model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = [[float(value) for value in row] for row in raw]
        except Exception as exc:
            # The model library can raise many types; report them all as one clear error.
            logger.error("Embedding failed: %s", exc)
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Expected {len(texts)} vectors but the model returned {len(vectors)}."
            )
        for vector in vectors:
            if len(vector) != self._dimension:
                raise EmbeddingError(
                    f"Expected {self._dimension}-dimension vectors but got {len(vector)}."
                )
        return vectors


def load_embedding_service(model_name: str, dimension: int, batch_size: int) -> EmbeddingService:
    """Load the Sentence Transformers model (slow, blocking: call via a thread)."""
    try:
        # Imported here because importing the library takes seconds and pulls in PyTorch.
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
    except Exception as exc:
        raise EmbeddingError(f"Could not load embedding model '{model_name}': {exc}") from exc
    logger.info("Loaded embedding model '%s'", model_name)
    return EmbeddingService(cast(SupportsEncode, model), model_name, dimension, batch_size)
