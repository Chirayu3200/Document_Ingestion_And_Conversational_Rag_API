"""Request/response models for the chat endpoint."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

# Session IDs become Redis keys in Phase 8, so only allow safe characters.
SessionId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$"
    ),
]
MessageText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class ChatRequest(BaseModel):
    session_id: SessionId
    message: MessageText


class SourceInfo(BaseModel):
    """A retrieved passage that was given to the model."""

    document_id: str
    filename: str
    page_number: int | None
    chunk_index: int
    score: float
    snippet: str


class ChatResponse(BaseModel):
    session_id: str
    response: str
    intent: Literal["rag", "booking"]
    sources: list[SourceInfo] = Field(default_factory=list)


class ChatMessage(BaseModel):
    """One turn of conversation history (stored in Redis from Phase 8)."""

    role: Literal["user", "assistant"]
    content: str
