from datetime import date, datetime, time

import pytest

from app.core.exceptions import InvalidBookingError
from app.schemas.booking import BookingDetails, BookingDraft
from app.services.booking_parser import (
    extract_details,
    is_affirmative,
    is_booking_request,
    is_cancel,
    is_negative,
    mentioned_fields,
)

NOW = datetime(2026, 12, 8, 12, 0)


def extract(message: str, *, expecting_name: bool = False):  # type: ignore[no-untyped-def]
    return extract_details(message, now=NOW, expecting_name=expecting_name)


# ---------- Intent ----------


@pytest.mark.parametrize(
    "text",
    [
        "I want to book an interview",
        "Can I schedule an interview for next week?",
        "please set up an interview for me",
        "I'd like to arrange an interview",
        "interview booking please",
        "I need an interview slot",
        "Book interview",
    ],
)
def test_booking_requests_are_detected(text: str) -> None:
    assert is_booking_request(text)


@pytest.mark.parametrize(
    "text",
    [
        "What is chunking used for?",
        "Summarize the uploaded document",
        "Tell me about interview preparation tips",
        "What does the document say about interviews?",
    ],
)
def test_ordinary_questions_are_not_booking_requests(text: str) -> None:
    assert not is_booking_request(text)


@pytest.mark.parametrize("text", ["cancel", "Never mind", "stop", "cancel the booking"])
def test_cancel_words(text: str) -> None:
    assert is_cancel(text)


@pytest.mark.parametrize(
    "text", ["yes", "Yes, confirm it", "yep", "ok", "Confirm", "go ahead", "that's correct"]
)
def test_affirmatives(text: str) -> None:
    assert is_affirmative(text)


@pytest.mark.parametrize("text", ["maybe", "I don't want to confirm", "what time is it", "hmm"])
def test_unclear_answers_are_not_affirmative(text: str) -> None:
    assert not is_affirmative(text)


@pytest.mark.parametrize("text", ["no", "nope", "No, change it", "not yet"])
def test_negatives(text: str) -> None:
    assert is_negative(text)


def test_mentioned_fields() -> None:
    assert mentioned_fields("the time is wrong") == ["interview_time"]
    assert mentioned_fields("change the date and time") == ["interview_date", "interview_time"]
    assert mentioned_fields("yes") == []


# ---------- Email ----------


def test_email_is_extracted_and_normalised() -> None:
    found = extract("my email is John.Smith@Example.COM.")
    assert found.email == "john.smith@example.com"
    assert found.errors == []


@pytest.mark.parametrize("text", ["john@", "john@@example.com", "a..b@example.com"])
def test_invalid_email_gives_an_error_and_no_value(text: str) -> None:
    found = extract(text)
    assert found.email is None
    assert found.errors


# ---------- Name ----------


def test_name_after_my_name_is_stops_at_the_next_field() -> None:
    found = extract("my name is John Smith and my email is john@example.com")
    assert found.name == "John Smith"
    assert found.email == "john@example.com"


def test_name_stops_before_a_date() -> None:
    assert extract("name is John Smith on December 15, 2026").name == "John Smith"


def test_bare_name_only_when_expected() -> None:
    assert extract("Jane Doe", expecting_name=True).name == "Jane Doe"
    assert extract("Jane Doe", expecting_name=False).name is None


def test_filler_words_are_removed_from_a_bare_name() -> None:
    assert extract("It's Jane Doe.", expecting_name=True).name == "Jane Doe"
    assert extract("I'm Jane Doe", expecting_name=True).name == "Jane Doe"


def test_bare_name_is_not_taken_when_other_details_are_present() -> None:
    found = extract("jane@example.com", expecting_name=True)
    assert found.name is None
    assert found.email == "jane@example.com"


def test_name_change_phrase() -> None:
    assert extract("change my name to Mary-Ann O'Neil, thanks").name == "Mary-Ann O'Neil"


@pytest.mark.parametrize("text", ["Madonna", "John123 Smith", "What is chunking?"])
def test_invalid_bare_names_are_rejected(text: str) -> None:
    found = extract(text, expecting_name=True)
    assert found.name is None
    assert found.errors


# ---------- Dates ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("December 15, 2026", date(2026, 12, 15)),
        ("2026-12-15", date(2026, 12, 15)),
        ("15th of December 2026", date(2026, 12, 15)),
        ("15 Dec", date(2026, 12, 15)),
        ("tomorrow", date(2026, 12, 9)),
        ("Jan 5", date(2027, 1, 5)),  # no year and already past this year: next year
        ("december 8 2026", date(2026, 12, 8)),  # today is allowed
    ],
)
def test_date_formats(text: str, expected: date) -> None:
    found = extract(text)
    assert found.interview_date == expected
    assert found.errors == []


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("December 1, 2026", "past"),
        ("February 30, 2027", "calendar"),
        ("December 15, 2028", "365"),
        ("2026-13-01", "calendar"),
    ],
)
def test_invalid_dates(text: str, fragment: str) -> None:
    found = extract(text)
    assert found.interview_date is None
    assert any(fragment in error for error in found.errors)


# ---------- Times ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10:00 AM", time(10, 0)),
        ("10am", time(10, 0)),
        ("2:30 pm", time(14, 30)),
        ("14:30", time(14, 30)),
        ("noon", time(12, 0)),
        ("12 PM", time(12, 0)),
        ("9 a.m.", time(9, 0)),
        ("tomorrow at 2pm", time(14, 0)),
    ],
)
def test_time_formats(text: str, expected: time) -> None:
    found = extract(text)
    assert found.interview_time == expected
    assert found.errors == []


@pytest.mark.parametrize("text", ["8:00 AM", "6:30 PM", "20:00", "12 AM"])
def test_times_outside_interview_hours(text: str) -> None:
    found = extract(text)
    assert found.interview_time is None
    assert any("9:00 AM" in error for error in found.errors)


@pytest.mark.parametrize("text", ["13pm", "0 am", "10:75 am"])
def test_impossible_times(text: str) -> None:
    found = extract(text)
    assert found.interview_time is None
    assert any("valid time" in error for error in found.errors)


# ---------- Models ----------


def test_booking_details_accepts_valid_values() -> None:
    details = BookingDetails(
        name="John Smith",
        email="john@example.com",
        interview_date=date(2026, 12, 15),
        interview_time=time(10, 0),
    )
    assert details.email == "john@example.com"


def test_booking_details_rejects_invalid_email() -> None:
    with pytest.raises(InvalidBookingError):
        BookingDetails(
            name="John Smith",
            email="nope",
            interview_date=date(2026, 12, 15),
            interview_time=time(10, 0),
        )


def test_incomplete_draft_cannot_become_a_booking() -> None:
    draft = BookingDraft(name="John Smith", email="john@example.com")
    with pytest.raises(InvalidBookingError):
        draft.to_details()
