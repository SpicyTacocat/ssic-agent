import json

import pytest
from conftest import FakeGemini, search_reply, text_reply
from google.genai import errors

from ssic_agent import llm, pipeline
from ssic_agent.config import Settings
from ssic_agent.pipeline import classify


def found(*codes, tokens=1):
    candidates = [{"code": code, "title": "x"} for code in codes]
    return text_reply(json.dumps({"keywords": ["fair"], "candidates": candidates}), tokens)


def ranked(primary, secondary=None, tokens=1):
    fields = {"primary": primary, "secondary": secondary, "reason": "best fit"}
    return text_reply(json.dumps(fields), tokens)


def run(gemini, index, **settings):
    return classify("trade fairs", client=gemini.client, index=index, settings=Settings(**settings))


def test_both_agents_fill_in_one_row(index):
    gemini = FakeGemini(
        [
            search_reply("fair", tokens=10),
            found("82304", "70201", tokens=20),
            ranked("82304", "70201", tokens=30),
        ]
    )

    row = run(gemini, index)

    assert row.status == "ok"
    assert (row.primary, row.primary_section) == ("82304", "O")
    assert (row.secondary, row.secondary_section) == ("70201", "N")
    assert row.reason == "best fit"
    assert row.candidates == ["82304", "70201"]
    assert (row.finder_retried, row.ranker_retried) == (False, False)
    assert (row.tokens_finder, row.tokens_ranker, row.tokens_full) == (20, 30, 60)
    assert (row.calls_finder, row.calls_ranker, row.calls_total) == (1, 1, 2)
    assert row.requests_total == gemini.requests == 3
    assert row.searches == 1


def test_row_has_the_keywords_the_finder_searched(index):
    gemini = FakeGemini(
        [search_reply("security", "alarms"), found("82304", "70201"), ranked("82304")]
    )

    assert run(gemini, index).keywords == ["security", "alarms"]


def test_no_candidates_row_still_has_its_keywords(index):
    gemini = FakeGemini([search_reply("security"), found(), search_reply("alarms"), found()])

    row = run(gemini, index)

    assert row.status == "no_candidates"
    assert row.keywords == ["security", "alarms"]

def test_only_valid_candidates_reach_the_ranker(index):
    gemini = FakeGemini([found("82304", "99999", "70201"), ranked("82304")])

    row = run(gemini, index)

    assert "99999" not in gemini.sent[1]["contents"][0]["parts"][0]["text"]
    assert row.candidates == ["82304", "70201"]


def test_empty_secondary_has_no_section(index):
    row = run(FakeGemini([found("82304", "70201"), ranked("82304")]), index)

    assert (row.secondary, row.secondary_section) == (None, None)


def test_no_candidates_stops_before_the_ranker(index):
    gemini = FakeGemini([found(tokens=10), found("99999", tokens=20)])

    row = run(gemini, index)

    assert gemini.requests == row.requests_total == 2
    assert row.status == "no_candidates"
    assert (row.primary, row.primary_section, row.candidates) == (None, None, [])
    assert row.reason == "The finder returned no valid candidates"
    assert row.finder_retried is True
    assert row.calls_ranker == 0
    assert row.tokens_full == 30


def test_single_candidate_uses_no_ranker_call(index):
    gemini = FakeGemini([found("82304", tokens=10)])

    row = run(gemini, index)

    assert (row.status, row.primary, row.reason) == ("ok", "82304", "single candidate")
    assert (row.calls_ranker, row.tokens_ranker, row.tokens_full) == (0, 0, 10)
    assert row.requests_total == 1


def test_bad_ranking_after_the_follow_up_is_invalid(index):
    gemini = FakeGemini([found("82304", "70201"), ranked("62011"), ranked("62011")])

    row = run(gemini, index)

    assert row.status == "invalid"
    assert (row.primary, row.primary_section) == (None, None)
    assert row.reason == "Invalid ranking: primary 62011 is not one of the candidates"
    assert row.candidates == ["82304", "70201"]  # kept, so recall can still be measured
    assert row.ranker_retried is True
    assert (row.calls_finder, row.calls_ranker, row.requests_total) == (1, 2, 3)


@pytest.mark.parametrize("agent", ["finder", "ranker"])
def test_a_rate_limit_restarts_only_that_agent(index, monkeypatch, agent):
    # The first attempt of one agent uses tokens, then fails with a 503.
    name = {"finder": "find_candidates", "ranker": "rank"}[agent]
    real = getattr(pipeline, name)
    attempts = []

    def fails_once(*args, **kwargs):
        attempts.append(name)
        outcome = real(*args, **kwargs)
        if len(attempts) == 1:
            raise errors.APIError(503, {"error": {"message": "busy"}})
        return outcome

    monkeypatch.setattr(pipeline, name, fails_once)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    find_reply, rank_reply = found("82304", "70201", tokens=10), ranked("82304", tokens=20)
    gemini = FakeGemini(
        [find_reply, find_reply, rank_reply]
        if agent == "finder"
        else [find_reply, rank_reply, rank_reply]
    )

    row = run(gemini, index)

    assert gemini.requests == 3
    assert row.status == "ok"
    assert row.requests_total == 2  # only the attempts that finished
    assert row.tokens_full == 30
