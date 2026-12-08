import json
from datetime import datetime

import pytest

from app.core.exceptions import LLMError
from app.services.booking_extractor import BookingExtractor

NOW = datetime(2026, 12, 8, 12, 0)


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[dict[str, str]] = []

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        return self.response


async def test_booking_extractor_uses_llm_and_validates_normalized_fields() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "name": "Jane Doe",
                "email": "Jane@Example.com",
                "interview_date": "2026-12-15",
                "interview_time": "14:30",
            }
        )
    )
    extractor = BookingExtractor(llm)  # type: ignore[arg-type]

    found = await extractor.extract_details(
        "I'd prefer next Tuesday afternoon; my name is Jane Doe and my email is Jane@Example.com",
        now=NOW,
        expected_field="interview_date",
    )

    assert len(llm.calls) == 1
    assert json.loads(llm.calls[0]["user_prompt"]) == {
        "current_date": "2026-12-08",
        "expected_field": "interview_date",
        "message": (
            "I'd prefer next Tuesday afternoon; my name is Jane Doe and my email is "
            "Jane@Example.com"
        ),
    }
    assert found.name == "Jane Doe"
    assert found.email == "jane@example.com"
    assert found.interview_date.isoformat() == "2026-12-15"
    assert found.interview_time.hour == 14
    assert found.interview_time.minute == 30
    assert found.errors == []


async def test_booking_extractor_rejects_invalid_llm_values() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "name": "Madonna",
                "email": "not-an-email",
                "interview_date": "2026-12-01",
                "interview_time": "20:00",
            }
        )
    )
    extractor = BookingExtractor(llm)  # type: ignore[arg-type]

    found = await extractor.extract_details(
        "book an interview", now=NOW, expected_field=None
    )

    assert found.name is None
    assert found.email is None
    assert found.interview_date is None
    assert found.interview_time is None
    assert len(found.errors) == 4


async def test_booking_extractor_surfaces_malformed_llm_output() -> None:
    extractor = BookingExtractor(FakeLLM("not json"))  # type: ignore[arg-type]

    with pytest.raises(LLMError, match="could not be interpreted"):
        await extractor.extract_details(
            "book an interview", now=NOW, expected_field=None
        )
