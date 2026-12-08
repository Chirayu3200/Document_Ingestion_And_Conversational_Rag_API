"""Qdrant wrapper: connection handling and collection management.

Inserting and searching vectors is added in Phase 5.
"""

import logging

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import Distance, VectorParams

from app.core.config import Settings
from app.core.exceptions import VectorStoreError

logger = logging.getLogger(__name__)

_QDRANT_ERRORS = (UnexpectedResponse, ResponseHandlingException, OSError)
_DISTANCE = Distance.COSINE
_HTTP_CONFLICT = 409


class VectorStore:
    """Thin wrapper around one Qdrant collection."""

    def __init__(self, client: AsyncQdrantClient, collection_name: str, vector_size: int) -> None:
        self._client = client
        self._collection_name = collection_name
        self._vector_size = vector_size

    @property
    def collection_name(self) -> str:
        return self._collection_name

    async def ping(self) -> bool:
        """Return True if Qdrant answers a simple request."""
        try:
            await self._client.get_collections()
        except _QDRANT_ERRORS as exc:
            logger.error("Qdrant connection check failed: %s", exc)
            return False
        return True

    async def ensure_collection(self) -> None:
        """Create the collection if it is missing, and verify its configuration.

        Raises VectorStoreError if Qdrant is unreachable or the existing
        collection does not match the configured vector size and distance.
        """
        try:
            if not await self._client.collection_exists(self._collection_name):
                await self._create_collection()
            await self._verify_configuration()
        except _QDRANT_ERRORS as exc:
            raise VectorStoreError(f"Could not prepare Qdrant collection: {exc}") from exc

    async def close(self) -> None:
        """Close the underlying client, ignoring errors during shutdown."""
        try:
            await self._client.close()
        except _QDRANT_ERRORS as exc:
            logger.warning("Error while closing the Qdrant client: %s", exc)

    async def _create_collection(self) -> None:
        logger.info("Creating Qdrant collection '%s'", self._collection_name)
        try:
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(size=self._vector_size, distance=_DISTANCE),
            )
        except UnexpectedResponse as exc:
            if exc.status_code != _HTTP_CONFLICT:
                raise

    async def _verify_configuration(self) -> None:
        info = await self._client.get_collection(self._collection_name)
        vectors = info.config.params.vectors
        if not isinstance(vectors, VectorParams):
            raise VectorStoreError(
                f"Collection '{self._collection_name}' uses named vectors, which this app "
                "does not support."
            )
        if vectors.size != self._vector_size or vectors.distance != _DISTANCE:
            raise VectorStoreError(
                f"Collection '{self._collection_name}' has size={vectors.size} and "
                f"distance={vectors.distance}, but the app expects size={self._vector_size} "
                f"and distance={_DISTANCE}. Use a different QDRANT_COLLECTION or recreate it."
            )


def create_vector_store(settings: Settings) -> VectorStore:
    """Build a VectorStore from settings. The client connects lazily."""
    client = AsyncQdrantClient(url=settings.qdrant_url, timeout=settings.service_timeout_seconds)
    return VectorStore(client, settings.qdrant_collection, settings.embedding_dimension)
