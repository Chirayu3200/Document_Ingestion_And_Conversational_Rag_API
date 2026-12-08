"""Deterministic validation rules for booking details (no LLM involved)."""

from datetime import date, datetime, time, timedelta

import email_validator

from app.core.exceptions import InvalidBookingError

OPENING_TIME = time(9, 0)
CLOSING_TIME = time(17, 0)
MAX_DAYS_AHEAD = 365
MAX_NAME_LENGTH = 100
MAX_EMAIL_LENGTH = 254

INVALID_NAME_MESSAGE = "Please enter your full name (first and last name, letters only)."
INVALID_EMAIL_MESSAGE = "That doesn't look like a valid email address."
INVALID_DATE_MESSAGE = "That is not a real calendar date."
INVALID_TIME_MESSAGE = "That doesn't look like a valid time."

_NAME_PUNCTUATION = {" ", "'", "\u2019", "-", "."}


def format_date(value: date) -> str:
    """December 15, 2026"""
    return f"{value:%B} {value.day}, {value.year}"


def format_time(value: time) -> str:
    """10:00 AM"""
    return value.strftime("%I:%M %p").lstrip("0")


def validate_name(raw: str) -> str:
    """Return the name with tidy spacing. Requires at least two words of letters."""
    name = " ".join(raw.split())
    parts = name.split()
    valid = (
        len(parts) >= 2
        and len(name) <= MAX_NAME_LENGTH
        and all(char.isalpha() or char in _NAME_PUNCTUATION for char in name)
        and all(any(char.isalpha() for char in part) for part in parts)
    )
    if not valid:
        raise InvalidBookingError(INVALID_NAME_MESSAGE)
    return name


def validate_email(raw: str) -> str:
    """Return the normalised (lower-case) address, or raise InvalidBookingError."""
    candidate = raw.strip()
    if len(candidate) > MAX_EMAIL_LENGTH:
        raise InvalidBookingError(INVALID_EMAIL_MESSAGE)
    try:
        result = email_validator.validate_email(candidate, check_deliverability=False)
    except email_validator.EmailNotValidError as exc:
        raise InvalidBookingError(INVALID_EMAIL_MESSAGE) from exc
    return result.normalized.lower()


def validate_date(value: date, today: date) -> date:
    """The date must be today or later, and at most MAX_DAYS_AHEAD days away."""
    if value < today:
        raise InvalidBookingError("That date is in the past. Please choose a future date.")
    if value > today + timedelta(days=MAX_DAYS_AHEAD):
        raise InvalidBookingError(f"Please choose a date within the next {MAX_DAYS_AHEAD} days.")
    return value


def validate_time(value: time) -> time:
    """The time must fall inside interview hours."""
    if not OPENING_TIME <= value <= CLOSING_TIME:
        raise InvalidBookingError(
            f"Interviews take place between {format_time(OPENING_TIME)} and "
            f"{format_time(CLOSING_TIME)}. Please choose a time in that range."
        )
    return value.replace(second=0, microsecond=0)


def validate_slot(interview_date: date, interview_time: time, now: datetime) -> None:
    """A slot on today's date must still be in the future."""
    if interview_date == now.date() and interview_time <= now.time():
        raise InvalidBookingError("That time has already passed today.")
