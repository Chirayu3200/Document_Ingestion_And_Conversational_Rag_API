"""SQLAlchemy ORM models."""

import uuid
from datetime import date, datetime, time
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    Time,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class DocumentStatus(StrEnum):
    """Lifecycle of a document ingestion."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class BookingStatus(StrEnum):
    """Lifecycle of an interview booking."""

    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"


def _in_list(column: str, values: type[StrEnum]) -> str:
    """Build a CHECK expression such as: status IN ('a', 'b')."""
    quoted = ", ".join(f"'{member.value}'" for member in values)
    return f"{column} IN ({quoted})"


class DocumentMeta(Base):
    """Metadata about an ingested document (the vectors live in Qdrant)."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(_in_list("status", DocumentStatus), name="status_valid"),
        CheckConstraint("file_size >= 0", name="file_size_non_negative"),
        CheckConstraint("chunk_count >= 0", name="chunk_count_non_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(String(255))
    file_type: Mapped[str] = mapped_column(String(10))
    file_size: Mapped[int] = mapped_column(BigInteger)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    chunking_strategy: Mapped[str] = mapped_column(String(20))
    embedding_model: Mapped[str] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(
        String(20),
        default=DocumentStatus.PENDING.value,
        server_default=DocumentStatus.PENDING.value,
    )
    error_message: Mapped[str | None] = mapped_column(Text, default=None)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Booking(Base):
    """A confirmed interview booking. Pending bookings live only in Redis."""

    __tablename__ = "bookings"
    __table_args__ = (
        UniqueConstraint("email", "interview_date", "interview_time", name="candidate_slot"),
        CheckConstraint(_in_list("status", BookingStatus), name="status_valid"),
        Index("ix_bookings_interview_slot", "interview_date", "interview_time"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    session_id: Mapped[str] = mapped_column(String(128), index=True)
    candidate_name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str] = mapped_column(String(320))
    interview_date: Mapped[date] = mapped_column(Date)
    interview_time: Mapped[time] = mapped_column(Time)
    status: Mapped[str] = mapped_column(
        String(20),
        default=BookingStatus.CONFIRMED.value,
        server_default=BookingStatus.CONFIRMED.value,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )