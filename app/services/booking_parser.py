"""Deterministic intent detection and detail extraction from free text."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from app.core.exceptions import InvalidBookingError
from app.schemas.booking import BookingField
from app.services import booking_rules as rules

_MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}  # fmt: skip
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))  # longest first: 'march' before 'mar'

# ---------- Conversation intents ----------

_BOOKING_INTENT = re.compile(
    r"\b(?:book|schedule|arrange|reserve|set\s+up)\b[^.?!]*\binterview\b"
    r"|\binterview\b[^.?!]*\b(?:book|booking|slot|appointment|schedule)\b"
    r"|\b(?:want|would\s+like|need)\s+(?:to\s+have\s+)?an?\s+interview\b",
    re.I,
)
_CANCEL = re.compile(r"^\s*(?:cancel|stop|never\s*mind|abort|quit|forget\s+it)\b", re.I)
_AFFIRMATIVE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|y|confirm|confirmed|ok|okay|sure|correct|right|absolutely"
    r"|go\s+ahead|looks\s+good|that'?s\s+(?:right|correct)|book\s+it)\b",
    re.I,
)
_NEGATIVE = re.compile(r"^\s*(?:no|nope|nah|n|not|don'?t)\b", re.I)
_CHANGE_WORDS = re.compile(
    r"\b(?:change|edit|update|modify|wrong|incorrect|fix|instead|different|but)\b", re.I
)
_FIELD_WORDS: dict[BookingField, re.Pattern[str]] = {
    "name": re.compile(r"\bname\b", re.I),
    "email": re.compile(r"\be-?mail\b", re.I),
    "interview_date": re.compile(r"\b(?:date|day)\b", re.I),
    "interview_time": re.compile(r"\b(?:time|hour)\b", re.I),
}

# ---------- Detail patterns ----------

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_MONTH_FIRST = re.compile(
    rf"\b({_MONTH})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}})\b)?", re.I
)
_DAY_FIRST = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH})\b\.?(?:,?\s+(\d{{4}})\b)?", re.I
)
_TOMORROW = re.compile(r"\btomorrow\b", re.I)
_TIME_AMPM = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\.?(?![A-Za-z])", re.I)
_TIME_24H = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_NOON = re.compile(r"\bnoon\b", re.I)
_NAME_INTRO = re.compile(
    r"(?:\bmy\s+name\s+is\s+|\bname\s+is\s+|\bname\s+to\s+|\bcall\s+me\s+|\bname\s*:\s*)"
    r"([^,.;!?\d@]+)",
    re.I,
)
_NAME_FILLER = re.compile(r"^\s*(?:it'?s|it\s+is|i'?m|i\s+am|this\s+is)\s+", re.I)
_NAME_STOP_WORDS = {"and", "my", "email", "e-mail", "date", "time", "at", "on", "i", "please"}


@dataclass
class ExtractedDetails:
    """Validated details found in one message, plus a message for each invalid one."""

    name: str | None = None
    email: str | None = None
    interview_date: date | None = None
    interview_time: time | None = None
    errors: list[str] = field(default_factory=list)


def is_booking_request(text: str) -> bool:
    return _BOOKING_INTENT.search(text) is not None


def is_cancel(text: str) -> bool:
    return _CANCEL.search(text) is not None


def is_affirmative(text: str) -> bool:
    return _AFFIRMATIVE.search(text) is not None


def is_negative(text: str) -> bool:
    return _NEGATIVE.search(text) is not None


def wants_change(text: str) -> bool:
    return _CHANGE_WORDS.search(text) is not None


def mentioned_fields(text: str) -> list[BookingField]:
    """Which booking fields the message talks about (e.g. 'the time is wrong')."""
    return [name for name, pattern in _FIELD_WORDS.items() if pattern.search(text)]


def extract_details(message: str, *, now: datetime, expecting_name: bool) -> ExtractedDetails:
    """Find and validate every detail in the message.

    A bare name ("John Smith") is only accepted when `expecting_name` is true and the
    message contained nothing else; otherwise a name needs words like "my name is".
    """
    found = ExtractedDetails()
    errors = found.errors
    found.email = _attempt(errors, lambda: _extract_email(message))
    found.interview_date = _attempt(errors, lambda: _extract_date(message, now.date()))
    found.interview_time = _attempt(errors, lambda: _extract_time(message))
    something_else = bool(errors) or any(
        value is not None for value in (found.email, found.interview_date, found.interview_time)
    )
    found.name = _attempt(
        errors,
        lambda: _extract_name(message, bare_name_allowed=expecting_name and not something_else),
    )
    return found


def _attempt[T](errors: list[str], extract: Callable[[], T | None]) -> T | None:
    try:
        return extract()
    except InvalidBookingError as exc:
        errors.append(exc.message)
        return None


def _extract_email(text: str) -> str | None:
    if match := _EMAIL.search(text):
        return rules.validate_email(match.group(0))
    if "@" in text:
        raise InvalidBookingError(rules.INVALID_EMAIL_MESSAGE)
    return None


def _extract_name(text: str, *, bare_name_allowed: bool) -> str | None:
    if match := _NAME_INTRO.search(text):
        words: list[str] = []
        for word in match.group(1).split():
            if word.lower() in _NAME_STOP_WORDS:
                break
            words.append(word)
        return rules.validate_name(" ".join(words)) if words else None
    if bare_name_allowed:
        candidate = _NAME_FILLER.sub("", text).strip(" \t,.;!")
        return rules.validate_name(candidate) if candidate else None
    return None


def _extract_date(text: str, today: date) -> date | None:
    parsed = _parse_date(text, today)
    return None if parsed is None else rules.validate_date(parsed, today)


def _parse_date(text: str, today: date) -> date | None:
    if match := _ISO_DATE.search(text):
        return _build_date(int(match[1]), int(match[2]), int(match[3]))
    if match := _MONTH_FIRST.search(text):
        return _date_from_month_name(match[1], match[2], match[3], today)
    if match := _DAY_FIRST.search(text):
        return _date_from_month_name(match[2], match[1], match[3], today)
    if _TOMORROW.search(text):
        return today + timedelta(days=1)
    return None


def _date_from_month_name(month_name: str, day: str, year: str | None, today: date) -> date:
    month = _MONTHS[month_name.lower()]
    if year is not None:
        return _build_date(int(year), month, int(day))
    candidate = _build_date(today.year, month, int(day))
    if candidate < today:  # no year given and that date has passed: mean next year
        candidate = _build_date(today.year + 1, month, int(day))
    return candidate


def _build_date(year: int, month: int, day: int) -> date:
    try:
        return date(year, month, day)
    except ValueError as exc:
        raise InvalidBookingError(rules.INVALID_DATE_MESSAGE) from exc


def _extract_time(text: str) -> time | None:
    if match := _TIME_AMPM.search(text):
        hour, minute = int(match[1]), int(match[2] or 0)
        if not 1 <= hour <= 12 or minute > 59:
            raise InvalidBookingError(rules.INVALID_TIME_MESSAGE)
        hour = hour % 12 + (12 if match[3].lower() == "p" else 0)
        return rules.validate_time(time(hour, minute))
    if match := _TIME_24H.search(text):
        return rules.validate_time(time(int(match[1]), int(match[2])))
    if _NOON.search(text):
        return rules.validate_time(time(12, 0))
    return None
