"""Health endpoints: liveness (/health) and readiness (/health/ready)."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel

from app.api.deps import EngineDep, RedisDep, SettingsDep, VectorStoreDep
from app.db.session import check_database_connection
from app.infrastructure.redis_memory import check_redis_connection

router = APIRouter(tags=["health"])

ServiceState = Literal["up", "down"]


class HealthResponse(BaseModel):
    status: str
    message: str


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    services: dict[str, ServiceState]


def _state(is_up: bool) -> ServiceState:
    return "up" if is_up else "down"


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: SettingsDep) -> HealthResponse:
    """Liveness: report that the application process is running."""
    return HealthResponse(status="healthy", message=f"{settings.app_name} is running")


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse, "description": "A dependency is down"}},
)
async def readiness_check(
    response: Response,
    engine: EngineDep,
    vector_store: VectorStoreDep,
    redis_client: RedisDep,
) -> ReadinessResponse:
    """Readiness: ping PostgreSQL, Qdrant and Redis. Returns 503 if any is down."""
    postgres_up, qdrant_up, redis_up = await asyncio.gather(
        check_database_connection(engine),
        vector_store.ping(),
        check_redis_connection(redis_client),
    )
    services: dict[str, ServiceState] = {
        "postgres": _state(postgres_up),
        "qdrant": _state(qdrant_up),
        "redis": _state(redis_up),
    }
    all_up = postgres_up and qdrant_up and redis_up
    if not all_up:
        response.status_code = 503
    return ReadinessResponse(status="ready" if all_up else "degraded", services=services)
