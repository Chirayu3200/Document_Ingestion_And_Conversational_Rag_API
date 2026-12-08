from sqlalchemy import UniqueConstraint

from app.db import models
from app.db.base import Base


def test_expected_tables_are_registered() -> None:
    assert {"documents", "bookings"} <= set(Base.metadata.tables)


def test_document_columns_and_status_values() -> None:
    columns = set(Base.metadata.tables["documents"].columns.keys())
    assert {
        "id", "filename", "file_type", "file_size", "chunk_count",
        "chunking_strategy", "embedding_model", "status", "created_at",
    } <= columns  # fmt: skip
    assert {s.value for s in models.DocumentStatus} == {"pending", "completed", "failed"}


def test_booking_has_duplicate_guard() -> None:
    table = Base.metadata.tables["bookings"]
    unique_sets = [
        {column.name for column in constraint.columns}
        for constraint in table.constraints
        if isinstance(constraint, UniqueConstraint)
    ]
    assert {"email", "interview_date", "interview_time"} in unique_sets
