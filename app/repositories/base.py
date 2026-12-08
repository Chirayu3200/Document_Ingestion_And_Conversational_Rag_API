"""Shared helpers for repositories."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import DatabaseError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def translate_db_errors(session: AsyncSession, action: str) -> AsyncIterator[None]:
    """Roll back and raise DatabaseError if the wrapped database work fails.

    OSError is included because a refused connection is raised by the driver
    as a plain OSError rather than a SQLAlchemy error.
    """
    try:
        yield
    except (SQLAlchemyError, OSError) as exc:
        await _safe_rollback(session)
        logger.error("Database error while %s: %s", action, exc)
        raise DatabaseError(f"Database error while {action}.") from exc


async def _safe_rollback(session: AsyncSession) -> None:
    """Roll back, ignoring failures (the connection may already be gone)."""
    try:
        await session.rollback()
    except (SQLAlchemyError, OSError):
        logger.warning("Rollback failed; the connection may be unavailable.")
