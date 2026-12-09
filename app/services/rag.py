"""The RAG pipeline, written out explicitly: embed, retrieve, prompt, generate."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from app.infrastructure.vector_store import SearchResult, VectorStore
from app.prompts.rag import RAG_SYSTEM_PROMPT, build_user_prompt
from app.schemas.chat import ChatMessage, SourceInfo
from app.services.embeddings import EmbeddingService
from app.services.llm import LLMClient

logger = logging.getLogger(__name__)

NO_CONTEXT_REPLY = (
    "I couldn't find anything in the uploaded documents that answers that question. "
    "Try rephrasing it, or upload a document that covers the topic."
)
_SNIPPET_LENGTH = 200


@dataclass(frozen=True)
class RagAnswer:
    """The generated answer and the passages that were given to the model."""

    answer: str
    sources: list[SourceInfo]


class RagService:
    """Answer questions from uploaded documents using retrieved context."""

    def __init__(
        self,
        embeddings: EmbeddingService,
        vector_store: VectorStore,
        llm: LLMClient,
        *,
        top_k: int,
        score_threshold: float | None,
    ) -> None:
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._llm = llm
        self._top_k = top_k
        self._score_threshold = score_threshold

    async def answer(self, question: str, history: Sequence[ChatMessage] = ()) -> RagAnswer:
        """Run the full pipeline for one question."""
        results = await self._retrieve(question, history)
        if not results:
            logger.info("No relevant chunks found; skipping the LLM call")
            return RagAnswer(NO_CONTEXT_REPLY, [])

        user_prompt = build_user_prompt(question, results, history)
        answer = await self._llm.generate(system_prompt=RAG_SYSTEM_PROMPT, user_prompt=user_prompt)
        logger.info("Answered using %d retrieved chunk(s)", len(results))
        return RagAnswer(answer, [_to_source(result) for result in results])

    async def _retrieve(self, question: str, history: Sequence[ChatMessage]) -> list[SearchResult]:
        """Search with the question alone and, for follow-ups, with the previous
        question prepended. Results are merged, keeping each chunk's best score."""
        queries = [question]
        previous = _last_user_message(history)
        if previous is not None:
            queries.append(f"{previous} {question}")

        merged: dict[str, SearchResult] = {}
        for query in queries:
            vector = await self._embeddings.embed_query(query)
            hits = await self._vector_store.search(
                vector, top_k=self._top_k, score_threshold=self._score_threshold
            )
            for hit in hits:
                best = merged.get(hit.chunk_id)
                if best is None or hit.score > best.score:
                    merged[hit.chunk_id] = hit
        ranked = sorted(merged.values(), key=lambda hit: hit.score, reverse=True)
        return ranked[: self._top_k]


def _to_source(result: SearchResult) -> SourceInfo:
    snippet = result.text[:_SNIPPET_LENGTH]
    if len(result.text) > _SNIPPET_LENGTH:
        snippet += "..."
    return SourceInfo(
        document_id=result.document_id,
        filename=result.filename,
        page_number=result.page_number,
        chunk_index=result.chunk_index,
        score=round(result.score, 4),
        snippet=snippet,
    )


def _last_user_message(history: Sequence[ChatMessage]) -> str | None:
    for message in reversed(history):
        if message.role == "user":
            return message.content
    return None
