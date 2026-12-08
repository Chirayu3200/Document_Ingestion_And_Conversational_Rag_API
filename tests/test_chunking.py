import string

import pytest

from app.core.exceptions import InvalidRequestError
from app.services.chunking import (
    Chunk,
    ChunkingConfig,
    ChunkingStrategy,
    chunk_document,
    chunk_text,
)
from app.services.extraction import ExtractionResult, PageText

FIXED = ChunkingStrategy.FIXED
RECURSIVE = ChunkingStrategy.RECURSIVE


def config(strategy: ChunkingStrategy, size: int = 100, overlap: int = 20) -> ChunkingConfig:
    return ChunkingConfig(strategy, chunk_size=size, chunk_overlap=overlap)


# ---------- Fixed-size ----------


def test_fixed_chunks_never_exceed_size() -> None:
    chunks = chunk_text("word " * 200, config(FIXED, 100, 20))
    assert len(chunks) >= 10
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_fixed_overlap_is_exact() -> None:
    text = string.ascii_lowercase * 4
    chunks = chunk_text(text, config(FIXED, 20, 5))
    assert len(chunks) > 3
    for current, following in zip(chunks, chunks[1:], strict=False):
        assert current[-5:] == following[:5]


def test_fixed_without_overlap_reconstructs_the_text() -> None:
    text = string.ascii_lowercase * 10
    assert "".join(chunk_text(text, config(FIXED, 30, 0))) == text


def test_fixed_exact_window_example() -> None:
    assert chunk_text("abcdefghij", config(FIXED, 4, 2)) == ["abcd", "cdef", "efgh", "ghij"]


# ---------- Recursive ----------


def test_recursive_prefers_paragraph_boundaries() -> None:
    paragraphs = ["A" * 50, "B" * 50, "C" * 50]
    chunks = chunk_text("\n\n".join(paragraphs), config(RECURSIVE, 60, 0))
    assert chunks == paragraphs


def test_recursive_chunks_never_exceed_size() -> None:
    text = "\n\n".join(" ".join(f"word{i}" for i in range(60)) for _ in range(5))
    chunks = chunk_text(text, config(RECURSIVE, 120, 30))
    assert len(chunks) > 5
    assert all(len(chunk) <= 120 for chunk in chunks)


def test_recursive_overlap_repeats_the_last_sentence() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(20))
    chunks = chunk_text(text, config(RECURSIVE, 100, 40))
    assert len(chunks) > 3
    for current, following in zip(chunks, chunks[1:], strict=False):
        last_sentence = current.rsplit(". ", 1)[-1]
        assert last_sentence in following


def test_recursive_hard_splits_text_without_separators() -> None:
    text = "x" * 250
    chunks = chunk_text(text, config(RECURSIVE, 100, 0))
    assert [len(chunk) for chunk in chunks] == [100, 100, 50]
    assert "".join(chunks) == text


# ---------- Shared behaviour ----------


@pytest.mark.parametrize("strategy", [FIXED, RECURSIVE])
@pytest.mark.parametrize("text", ["", "   ", "\n\n\n"])
def test_empty_input_gives_no_chunks(strategy: ChunkingStrategy, text: str) -> None:
    assert chunk_text(text, config(strategy)) == []


@pytest.mark.parametrize("strategy", [FIXED, RECURSIVE])
def test_short_document_is_one_chunk(strategy: ChunkingStrategy) -> None:
    assert chunk_text("A short note.", config(strategy, 500, 50)) == ["A short note."]


@pytest.mark.parametrize("strategy", [FIXED, RECURSIVE])
def test_no_chunk_is_empty(strategy: ChunkingStrategy) -> None:
    text = "First paragraph.\n\n\n\n   \n\nSecond paragraph.\n\n" * 10
    chunks = chunk_text(text, config(strategy, 40, 10))
    assert chunks
    assert all(chunk.strip() for chunk in chunks)


@pytest.mark.parametrize("strategy", [FIXED, RECURSIVE])
def test_chunks_keep_document_order(strategy: ChunkingStrategy) -> None:
    text = " ".join(f"token{i:03d}" for i in range(100))
    chunks = chunk_text(text, config(strategy, 80, 0))
    numbers = [int(token[5:8]) for chunk in chunks for token in chunk.split() if len(token) == 8]
    assert numbers == sorted(numbers)
    assert numbers[0] == 0
    assert numbers[-1] == 99


# ---------- chunk_document ----------


def test_chunk_document_keeps_pages_and_global_order() -> None:
    extraction = ExtractionResult(
        filename="doc.pdf",
        file_type="pdf",
        pages=[PageText(1, "alpha " * 100), PageText(2, "beta " * 100)],
    )
    chunks: list[Chunk] = chunk_document(extraction, config(RECURSIVE, 200, 20))

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.page_number == 1 for chunk in chunks if "alpha" in chunk.text)
    assert all(chunk.page_number == 2 for chunk in chunks if "beta" in chunk.text)
    assert {chunk.chunking_strategy for chunk in chunks} == {"recursive"}
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2


def test_chunk_document_txt_has_no_page_number() -> None:
    extraction = ExtractionResult("a.txt", "txt", [PageText(None, "Some plain text.")])
    chunks = chunk_document(extraction, config(FIXED, 100, 10))
    assert len(chunks) == 1
    assert chunks[0].page_number is None


# ---------- Config validation ----------


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(0, 0), (-5, 0), (100, -1), (100, 100), (100, 150), (5001, 0)],
)
def test_invalid_config_is_rejected(size: int, overlap: int) -> None:
    with pytest.raises(InvalidRequestError):
        ChunkingConfig(FIXED, chunk_size=size, chunk_overlap=overlap)


def test_strategy_parses_from_client_strings() -> None:
    assert ChunkingStrategy("fixed") is FIXED
    assert ChunkingStrategy("recursive") is RECURSIVE
    with pytest.raises(ValueError, match="semantic"):
        ChunkingStrategy("semantic")
