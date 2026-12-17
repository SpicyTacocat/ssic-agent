import pytest
from pydantic import ValidationError

from ssic_agent.schemas import Classification


def make(**changes):
    fields = {"status": "ok", "seconds": 1.0, "requests_total": 3, "searches": 2}
    return Classification(**(fields | changes))


def test_calls_total_adds_up_both_agents_and_is_saved():
    row = make(calls_finder=2, calls_ranker=1).model_dump()

    assert row["calls_total"] == 3


def test_tokens_full_is_blank_when_not_recorded():
    assert make().tokens_full is None


def test_unknown_status_is_rejected():
    with pytest.raises(ValidationError):
        make(status="maybe")
