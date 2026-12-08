"""Qdrant wrapper: collection management, storing chunks and searching them."""

import logging
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.core.config import Settings
from app.core.exceptions import VectorStoreError

logger = logging.getLogger(__name__)

# Errors the Qdrant client raises for connection and server problems.
_QDRANT_ERRORS = (UnexpectedResponse, ResponseHandlingException, OSError)
_DISTANCE = Distance.COSINE
_HTTP_CONFLICT = 409
_POINT_NAMESPACE = uuid.UUID("6f1c2d9e-3b7a-4c58-9d41-2a8e5b7c0f13")
UPSERT_BATCH_SIZE = 100


def make_point_id(document_id: uuid.UUID, chunk_index: int) -> str:
    """Stable, unique Qdrant point ID: the same chunk always gets the same ID."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{document_id}:{chunk_index}"))


@dataclass(frozen=True)
class ChunkPoint:
    """A chunk and its vector, ready to be stored."""

    document_id: uuid.UUID
    filename: str
    chunk_index: int
    text: str
    page_number: int | None
    chunking_strategy: str
    vector: list[float]


@dataclass(frozen=True)
class SearchResult:
    """One retrieved chunk."""

    score: float
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    text: str
    page_number: int | None
    chunking_strategy: str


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
        """Create the collection if missing, verify its configuration, ensure the index.

        Raises VectorStoreError if Qdrant is unreachable or the existing
        collection does not match the configured vector size and distance.
        """
        try:
            if not await self._client.collection_exists(self._collection_name):
                await self._create_collection()
            await self._verify_configuration()
            await self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="document_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except _QDRANT_ERRORS as exc:
            raise VectorStoreError(f"Could not prepare Qdrant collection: {exc}") from exc

    async def upsert_chunks(self, chunks: list[ChunkPoint]) -> None:
        """Store chunk vectors with their payload. Re-storing a chunk overwrites it."""
        for chunk in chunks:
            if len(chunk.vector) != self._vector_size:
                raise VectorStoreError(
                    f"Chunk {chunk.chunk_index} has a {len(chunk.vector)}-dimension vector; "
                    f"the collection expects {self._vector_size}."
                )
        points = [self._to_point(chunk) for chunk in chunks]
        try:
            for start in range(0, len(points), UPSERT_BATCH_SIZE):
                await self._client.upsert(
                    collection_name=self._collection_name,
                    points=points[start : start + UPSERT_BATCH_SIZE],
                    wait=True,
                )
        except _QDRANT_ERRORS as exc:
            raise VectorStoreError(f"Could not store vectors: {exc}") from exc

    async def search(
        self,
        vector: list[float],
        *,
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        """Return the chunks most similar to the query vector, best first."""
        if len(vector) != self._vector_size:
            raise VectorStoreError(
                f"Query vector has {len(vector)} dimensions; expected {self._vector_size}."
            )
        try:
            response = await self._client.query_points(
                collection_name=self._collection_name,
                query=vector,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
            )
        except _QDRANT_ERRORS as exc:
            raise VectorStoreError(f"Vector search failed: {exc}") from exc
        results = (_to_result(point) for point in response.points)
        return [result for result in results if result is not None]

    async def delete_document(self, document_id: uuid.UUID) -> None:
        """Remove every vector that belongs to one document (used for cleanup)."""
        selector = FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))]
            )
        )
        try:
            await self._client.delete(
                collection_name=self._collection_name, points_selector=selector, wait=True
            )
        except _QDRANT_ERRORS as exc:
            raise VectorStoreError(f"Could not delete vectors for {document_id}: {exc}") from exc

    async def close(self) -> None:
        """Close the underlying client, ignoring errors during shutdown."""
        try:
            await self._client.close()
        except _QDRANT_ERRORS as exc:
            logger.warning("Error while closing the Qdrant client: %s", exc)

    @staticmethod
    def _to_point(chunk: ChunkPoint) -> PointStruct:
        point_id = make_point_id(chunk.document_id, chunk.chunk_index)
        return PointStruct(
            id=point_id,
            vector=chunk.vector,
            payload={
                "document_id": str(chunk.document_id),
                "filename": chunk.filename,
                "chunk_id": point_id,
                "chunk_index": chunk.chunk_index,
                "chunk_text": chunk.text,
                "page_number": chunk.page_number,
                "chunking_strategy": chunk.chunking_strategy,
            },
        )

    async def _create_collection(self) -> None:
        logger.info("Creating Qdrant collection '%s'", self._collection_name)
        try:
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(size=self._vector_size, distance=_DISTANCE),
            )
        except UnexpectedResponse as exc:
            # Another process created it between our check and now: that is fine.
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


def _to_result(point: Any) -> SearchResult | None:
    """Convert a Qdrant hit to a SearchResult, skipping hits with a damaged payload."""
    payload: dict[str, Any] = point.payload or {}
    try:
        page_number = payload.get("page_number")
        return SearchResult(
            score=float(point.score),
            chunk_id=str(payload["chunk_id"]),
            document_id=str(payload["document_id"]),
            filename=str(payload["filename"]),
            chunk_index=int(payload["chunk_index"]),
            text=str(payload["chunk_text"]),
            page_number=int(page_number) if page_number is not None else None,
            chunking_strategy=str(payload["chunking_strategy"]),
        )
    except (KeyError, TypeError, ValueError):
        logger.warning("Skipping a search hit with an incomplete payload")
        return None


def create_vector_store(settings: Settings) -> VectorStore:
    """Build a VectorStore from settings. The client connects lazily."""
    client = AsyncQdrantClient(url=settings.qdrant_url, timeout=settings.service_timeout_seconds)
    return VectorStore(client, settings.qdrant_collection, settings.embedding_dimension)
