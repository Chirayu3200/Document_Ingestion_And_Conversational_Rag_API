from typing import Any

import pytest

from app.core.exceptions import EmbeddingError, InvalidRequestError
from app.services.embeddings import EmbeddingService


class FakeModel:
    """Stands in for SentenceTransformer: no download, no PyTorch."""

    def __init__(self, dimension: int = 4, output_dimension: int | None = None) -> None:
        self.dimension = dimension
        self.output_dimension = output_dimension or dimension
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, sentences: list[str], **kwargs: Any) -> list[list[float]]:
        self.calls.append((sentences, kwargs))
        return [[float(len(text))] * self.output_dimension for text in sentences]


class BrokenModel(FakeModel):
    def encode(self, sentences: list[str], **kwargs: Any) -> list[list[float]]:
        raise RuntimeError("model exploded")


def make_service(model: FakeModel | None = None, dimension: int = 4) -> EmbeddingService:
    return EmbeddingService(model or FakeModel(dimension), "fake-model", dimension)


async def test_embed_documents_returns_one_vector_per_text() -> None:
    vectors = await make_service().embed_documents(["a", "bb", "ccc"])
    assert len(vectors) == 3
    assert all(len(vector) == 4 for vector in vectors)
    assert [vector[0] for vector in vectors] == [1.0, 2.0, 3.0]  # order preserved


async def test_query_and_document_vectors_have_the_same_dimension() -> None:
    service = make_service()
    document_vector = (await service.embed_documents(["hello"]))[0]
    query_vector = await service.embed_query("hello")
    assert len(query_vector) == len(document_vector) == service.dimension


async def test_empty_list_returns_empty_without_calling_the_model() -> None:
    model = FakeModel()
    assert await make_service(model).embed_documents([]) == []
    assert model.calls == []


async def test_blank_document_text_is_rejected() -> None:
    with pytest.raises(EmbeddingError):
        await make_service().embed_documents(["fine", "   "])


async def test_empty_query_is_an_invalid_request() -> None:
    with pytest.raises(InvalidRequestError):
        await make_service().embed_query("  ")


async def test_vectors_are_requested_normalised() -> None:
    model = FakeModel()
    await make_service(model).embed_documents(["hello"])
    assert model.calls[0][1]["normalize_embeddings"] is True


def test_model_dimension_mismatch_fails_at_construction() -> None:
    with pytest.raises(EmbeddingError, match="768"):
        EmbeddingService(FakeModel(dimension=768), "big-model", 384)


async def test_wrong_sized_output_is_rejected() -> None:
    service = make_service(FakeModel(dimension=4, output_dimension=3))
    with pytest.raises(EmbeddingError, match="Expected 4"):
        await service.embed_documents(["hello"])


async def test_model_failure_becomes_embedding_error() -> None:
    with pytest.raises(EmbeddingError, match="exploded"):
        await make_service(BrokenModel()).embed_documents(["hello"])


# ---------- Integration: the real model ----------


@pytest.mark.integration
async def test_real_model_dimension_and_similarity(
    real_embedding_service: EmbeddingService,
) -> None:
    service = real_embedding_service
    vectors = await service.embed_documents(
        ["How do I boil pasta?", "Cooking spaghetti in hot water", "The stock market fell today"]
    )
    assert all(len(vector) == 384 for vector in vectors)

    def similarity(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))  # normalised, so dot = cosine

    assert similarity(vectors[0], vectors[1]) > similarity(vectors[0], vectors[2])
