"""Fixed reply templates for the booking conversation (the flow uses no LLM)."""

from app.schemas.booking import BookingDetails, BookingField
from app.services.booking_rules import format_date, format_time

INTRO = "Certainly!"
THANKS = "Thank you."
UPDATED = "I've updated your details."
CANCELLED = (
    "No problem, I've cancelled the booking. Let me know if you'd like to book an interview later."
)
ASK_WHICH_CHANGE = "Sure. Which detail would you like to change: name, email, date or time?"
CONFIRM_REMINDER = (
    'Please reply "yes" to confirm the booking, or tell me what you would like to change.'
)

FIELD_QUESTIONS: dict[BookingField, str] = {
    "name": 'May I have your full name? (You can say "cancel" at any time.)',
    "email": "What is your email address?",
    "interview_date": "What date would you prefer for interview?(for example: December 15, 2026)",
    "interview_time": "What time would you prefer? (for example: 10:00 AM)",
}
FIELD_HINTS: dict[BookingField, str] = {
    "name": "I couldn't read a name in that message.",
    "email": "I couldn't find an email address in that message.",
    "interview_date": (
        "I couldn't understand that date. Try a format like December 15, 2026 or 2026-12-15."
    ),
    "interview_time": "I couldn't understand that time. Try a format like 10:00 AM or 14:30.",
}


def question_for(field: BookingField) -> str:
    return FIELD_QUESTIONS[field]


def hint_for(field: BookingField) -> str:
    return FIELD_HINTS[field]


def _detail_lines(details: BookingDetails) -> str:
    return (
        f"- Name: {details.name}\n"
        f"- Email: {details.email}\n"
        f"- Date: {format_date(details.interview_date)}\n"
        f"- Time: {format_time(details.interview_time)}"
    )


def confirmation_prompt(details: BookingDetails) -> str:
    return (
        f"Please confirm your booking:\n\n{_detail_lines(details)}\n\n"
        "Would you like me to confirm this booking? (yes / no)"
    )


def confirmed_reply(details: BookingDetails, reference: str) -> str:
    return (
        "Your interview booking has been recorded successfully.\n\n"
        f"{_detail_lines(details)}\n\nReference: {reference}"
    )
