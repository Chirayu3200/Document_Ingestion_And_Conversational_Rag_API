"""Chat endpoint. Booking is added in Phase 9."""

from fastapi import APIRouter

from app.api.deps import ChatServiceDep
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse, summary="Chat about the uploaded documents")
async def chat(payload: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    """Answer a message using the session's history and the uploaded documents."""
    return await service.handle(payload.session_id, payload.message)
