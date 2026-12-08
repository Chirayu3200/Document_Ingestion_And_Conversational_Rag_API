"""Booking models: the in-progress draft (kept in Redis) and the validated details."""

from datetime import date, time
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from app.core.exceptions import InvalidBookingError
from app.services import booking_rules as rules

BookingField = Literal["name", "email", "interview_date", "interview_time"]


class BookingStage(StrEnum):
    COLLECTING = "collecting"
    CONFIRMING = "confirming"


class BookingDetails(BaseModel):
    """A complete booking that has passed every field validator."""

    model_config = ConfigDict(frozen=True)

    name: str
    email: str
    interview_date: date
    interview_time: time

    @field_validator("name")
    @classmethod
    def check_name(cls, value: str) -> str:
        return rules.validate_name(value)

    @field_validator("email")
    @classmethod
    def check_email(cls, value: str) -> str:
        return rules.validate_email(value)

    @field_validator("interview_time")
    @classmethod
    def check_time(cls, value: time) -> time:
        return rules.validate_time(value)


class BookingDraft(BaseModel):
    """A booking in progress. Any field may still be missing."""

    name: str | None = None
    email: str | None = None
    interview_date: date | None = None
    interview_time: time | None = None
    stage: BookingStage = BookingStage.COLLECTING
    awaiting_change: bool = False

    def next_missing(self) -> BookingField | None:
        """The next field to ask for, in order, or None when everything is filled."""
        if self.name is None:
            return "name"
        if self.email is None:
            return "email"
        if self.interview_date is None:
            return "interview_date"
        if self.interview_time is None:
            return "interview_time"
        return None

    def to_details(self) -> BookingDetails:
        """Validated complete details. Raises InvalidBookingError if anything is missing."""
        try:
            return BookingDetails.model_validate(
                {
                    "name": self.name,
                    "email": self.email,
                    "interview_date": self.interview_date,
                    "interview_time": self.interview_time,
                }
            )
        except ValidationError as exc:
            raise InvalidBookingError("The booking is incomplete or invalid.") from exc
