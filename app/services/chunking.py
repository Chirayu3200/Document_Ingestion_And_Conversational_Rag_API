"""Chunking strategies: fixed-size with overlap, and recursive character-based."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from app.core.exceptions import InvalidRequestError
from app.services.extraction import ExtractionResult

MAX_CHUNK_SIZE = 5000

# Recursive splitting tries the largest natural boundary first.
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


class ChunkingStrategy(StrEnum):
    """Selectable chunking strategies (the values clients send)."""

    FIXED = "fixed"
    RECURSIVE = "recursive"


@dataclass(frozen=True)
class ChunkingConfig:
    """Validated chunking parameters. Sizes are measured in characters."""

    strategy: ChunkingStrategy
    chunk_size: int
    chunk_overlap: int

    def __post_init__(self) -> None:
        if not 1 <= self.chunk_size <= MAX_CHUNK_SIZE:
            raise InvalidRequestError(f"chunk_size must be between 1 and {MAX_CHUNK_SIZE}.")
        if self.chunk_overlap < 0:
            raise InvalidRequestError("chunk_overlap must not be negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise InvalidRequestError("chunk_overlap must be smaller than chunk_size.")


@dataclass(frozen=True)
class Chunk:
    """One piece of a document, with the metadata later stored in Qdrant."""

    chunk_index: int
    text: str
    page_number: int | None
    chunking_strategy: str


def chunk_document(extraction: ExtractionResult, config: ChunkingConfig) -> list[Chunk]:
    """Split every page of an extracted document, keeping order and page numbers."""
    splitter = _SPLITTERS[config.strategy]
    chunks: list[Chunk] = []
    for page in extraction.pages:
        for text in splitter(page.text, config.chunk_size, config.chunk_overlap):
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    text=text,
                    page_number=page.page_number,
                    chunking_strategy=config.strategy.value,
                )
            )
    return chunks


def chunk_text(text: str, config: ChunkingConfig) -> list[str]:
    """Split plain text with the configured strategy (no page metadata)."""
    return _SPLITTERS[config.strategy](text, config.chunk_size, config.chunk_overlap)


def _clean(pieces: list[str]) -> list[str]:
    """Strip whitespace and drop empty chunks."""
    return [stripped for piece in pieces if (stripped := piece.strip())]


# ---------- Strategy 1: fixed-size with overlap ----------


def split_fixed(text: str, size: int, overlap: int) -> list[str]:
    """Cut the text into windows of `size` characters that overlap by `overlap`."""
    step = size - overlap
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        pieces.append(text[start:end])
        if end >= len(text):
            break  # the last window reached the end; another would only repeat the overlap
        start += step
    return _clean(pieces)


# ---------- Strategy 2: recursive character-based ----------


def split_recursive(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraphs, then lines, sentences and words, then merge up to `size`."""
    pieces = _split_to_pieces(text, size, _SEPARATORS)
    return _clean(_merge_pieces(pieces, size, overlap))


def _split_to_pieces(text: str, size: int, separators: tuple[str, ...]) -> list[str]:
    """Break text into pieces no longer than `size`, preferring the earliest separator."""
    if len(text) <= size:
        return [text]
    separator = next((s for s in separators if s in text), "")
    if separator == "":
        # No natural boundary left (e.g. one huge word): hard-cut.
        return [text[i : i + size] for i in range(0, len(text), size)]

    remaining = separators[separators.index(separator) + 1 :]
    pieces: list[str] = []
    for part in _split_keeping_separator(text, separator):
        if len(part) <= size:
            pieces.append(part)
        else:
            pieces.extend(_split_to_pieces(part, size, remaining))
    return pieces


def _split_keeping_separator(text: str, separator: str) -> list[str]:
    """Split on a separator but keep it attached to the end of the preceding part."""
    parts = text.split(separator)
    with_separators = [part + separator for part in parts[:-1]] + [parts[-1]]
    return [part for part in with_separators if part]


def _merge_pieces(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Greedily join pieces into chunks of at most `size`, repeating up to `overlap` characters.

    The overlap is made of whole trailing pieces, so it can be smaller than requested.
    """
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0
    for piece in pieces:
        if current and current_length + len(piece) > size:
            chunks.append("".join(current))
            while current and (current_length > overlap or current_length + len(piece) > size):
                current_length -= len(current.pop(0))
        current.append(piece)
        current_length += len(piece)
    if current:
        chunks.append("".join(current))
    return chunks


_SPLITTERS: dict[ChunkingStrategy, Callable[[str, int, int], list[str]]] = {
    ChunkingStrategy.FIXED: split_fixed,
    ChunkingStrategy.RECURSIVE: split_recursive,
}
