"""LLM-assisted extraction of interview-booking details with deterministic validation."""

import logging
import re
from collections.abc import Callable
from datetime import date, datetime, time
from typing import Protocol

from pydantic import BaseModel, ConfigDict, StrictStr, ValidationError

from app.core.exceptions import InvalidBookingError, LLMError
from app.prompts.booking import (
    BOOKING_EXTRACTION_SYSTEM_PROMPT,
    build_extraction_prompt,
)
from app.schemas.booking import BookingField
from app.services import booking_rules as rules
from app.services.booking_parser import ExtractedDetails
from app.services.llm import LLMClient

logger = logging.getLogger(__name__)


class BookingDetailsExtractor(Protocol):
    """Extract details from one message for the booking state machine."""

    async def extract_details(
        self, message: str, *, now: datetime, expected_field: BookingField | None
    ) -> ExtractedDetails: ...


class _BookingExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: StrictStr | None = None
    email: StrictStr | None = None
    interview_date: StrictStr | None = None
    interview_time: StrictStr | None = None


class BookingExtractor:
    """Use the configured LLM to read booking details, then validate them locally."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    async def extract_details(
        self, message: str, *, now: datetime, expected_field: BookingField | None
    ) -> ExtractedDetails:
        response = await self._llm.generate(
            system_prompt=BOOKING_EXTRACTION_SYSTEM_PROMPT,
            user_prompt=build_extraction_prompt(
                message, today=now.date(), expected_field=expected_field
            ),
        )
        try:
            extracted = _BookingExtraction.model_validate_json(response)
        except ValidationError as exc:
            logger.warning("The LLM returned invalid booking extraction data")
            raise LLMError(
                "The booking details could not be interpreted. Please try again."
            ) from exc

        return _validate_extraction(extracted, today=now.date())


def _validate_extraction(extracted: _BookingExtraction, *, today: date) -> ExtractedDetails:
    errors: list[str] = []
    name = _validate_value(errors, extracted.name, rules.validate_name)
    email = _validate_value(errors, extracted.email, rules.validate_email)
    interview_date = _validate_value(
        errors, extracted.interview_date, lambda value: _parse_date(value, today)
    )
    interview_time = _validate_value(
        errors, extracted.interview_time, _parse_time
    )
    return ExtractedDetails(
        name=name,
        email=email,
        interview_date=interview_date,
        interview_time=interview_time,
        errors=errors,
    )


def _validate_value[T](
    errors: list[str], value: str | None, validate: Callable[[str], T]
) -> T | None:
    if value is None:
        return None
    try:
        return validate(value)
    except InvalidBookingError as exc:
        errors.append(exc.message)
        return None


def _parse_date(value: str, today: date) -> date:
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is None:
        raise InvalidBookingError(rules.INVALID_DATE_MESSAGE)
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise InvalidBookingError(rules.INVALID_DATE_MESSAGE) from exc
    return rules.validate_date(parsed, today)


def _parse_time(value: str) -> time:
    if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value) is None:
        raise InvalidBookingError(rules.INVALID_TIME_MESSAGE)
    return rules.validate_time(time.fromisoformat(value))
