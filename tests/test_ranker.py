import json

import pytest
from conftest import FakeGemini, text_reply

from ssic_agent.baseline import INSTRUCTION_WITH_RULES
from ssic_agent.config import Settings
from ssic_agent.ranker import RANKER_INSTRUCTION, RANKER_RULES, check_ranking, rank
from ssic_agent.schemas import Candidate, RankerInput, RankerResult

EVENTS = Candidate(code="82304", title="Event organising")
ADVICE = Candidate(code="70201", title="Management consultancy")


def answer(primary, secondary=None, reason="best fit", tokens=5):
    fields = {"primary": primary, "secondary": secondary, "reason": reason}
    return text_reply(json.dumps(fields), tokens=tokens)


def ask(gemini, candidates=(EVENTS, ADVICE), **settings):
    task = RankerInput(description="trade fairs", candidates=list(candidates))
    return rank(task, client=gemini.client, settings=Settings(**settings))


# --- check_ranking ---


@pytest.mark.parametrize(
    ("primary", "secondary", "problems"),
    [
        ("82304", "70201", []),
        ("82304", None, []),
        ("62011", None, ["primary 62011 is not one of the candidates"]),
        ("82304", "62011", ["secondary 62011 is not one of the candidates"]),
        (
            "62011",
            "99999",
            [
                "primary 62011 is not one of the candidates",
                "secondary 99999 is not one of the candidates",
            ],
        ),
    ],
)
def test_check_ranking(primary, secondary, problems):
    result = RankerResult(primary=primary, secondary=secondary, reason="x")

    assert check_ranking(result, [EVENTS, ADVICE]) == problems


# --- rank: first answer is fine ---


def test_good_ranking_needs_no_follow_up():
    gemini = FakeGemini([answer("82304", "70201")])

    result, meta = ask(gemini)

    assert result == RankerResult(primary="82304", secondary="70201", reason="best fit")
    assert (meta.calls, meta.tokens, meta.retried) == (1, 5, False)
    assert meta.problems == []


def test_request_has_the_activity_the_candidates_and_no_tools():
    gemini = FakeGemini([answer("82304")])

    ask(gemini, ranker_model_id="model-b", temperature=0.3)

    body = gemini.sent[0]
    assert gemini.paths[0].endswith("/models/model-b:generateContent")
    assert body["generationConfig"]["temperature"] == 0.3
    assert "secondary" in body["generationConfig"]["responseSchema"]["properties"]
    assert "tools" not in body
    assert body["contents"][0]["parts"][0]["text"] == (
        'Principal activity: "trade fairs"\n'
        "Candidates:\n"
        "82304: Event organising\n"
        "70201: Management consultancy"
    )


@pytest.mark.parametrize(
    ("use_rules", "prompt"),
    [(True, RANKER_INSTRUCTION + RANKER_RULES), (False, RANKER_INSTRUCTION)],
)
def test_prompt_follows_the_rules_setting(use_rules, prompt):
    gemini = FakeGemini([answer("82304")])

    ask(gemini, use_rules=use_rules)

    assert gemini.sent[0]["systemInstruction"]["parts"][0]["text"] == prompt


def test_rules_are_the_same_as_in_the_baseline():
    baseline = [line.strip() for line in INSTRUCTION_WITH_RULES.splitlines()]
    start = baseline.index("Rules for assigning SSIC codes:")

    assert RANKER_RULES.strip().splitlines() == baseline[start : start + 5]


# --- rank: one candidate ---


def test_single_candidate_skips_the_model():
    gemini = FakeGemini([])

    result, meta = ask(gemini, [EVENTS])

    assert gemini.requests == 0
    assert result == RankerResult(primary="82304", secondary=None, reason="single candidate")
    assert (meta.calls, meta.tokens) == (0, 0)


# --- rank: the follow-up ---


@pytest.mark.parametrize(
    ("first", "problem"),
    [
        (answer("62011"), "primary 62011 is not one of the candidates"),
        (answer("82304", "62011"), "secondary 62011 is not one of the candidates"),
        (answer("82304", "82304"), "primary and secondary must be different codes"),
        (text_reply("no idea", tokens=5), "Invalid JSON"),
    ],
    ids=["unknown primary", "unknown secondary", "same code twice", "unreadable answer"],
)
def test_follow_up_names_the_problem_on_the_same_chat(first, problem):
    gemini = FakeGemini([first, answer("82304")])

    result, meta = ask(gemini)

    first_message, model_turn, follow_up = gemini.sent[1]["contents"]
    assert first_message == gemini.sent[0]["contents"][0]
    assert model_turn["role"] == "model"
    assert model_turn["parts"][0]["text"] == first["candidates"][0]["content"]["parts"][0]["text"]
    assert problem in follow_up["parts"][0]["text"]
    assert result.primary == "82304"
    assert (meta.calls, meta.tokens, meta.retried) == (2, 10, True)
    assert meta.problems == []


def test_still_wrong_after_the_follow_up_gives_no_result():
    gemini = FakeGemini([answer("62011"), answer("82304", "99999")])

    result, meta = ask(gemini)

    assert gemini.requests == 2
    assert result is None
    assert meta.problems == ["secondary 99999 is not one of the candidates"]


def test_no_follow_up_when_the_setting_is_off():
    gemini = FakeGemini([answer("62011")])

    result, meta = ask(gemini, use_retry=False)

    assert gemini.requests == 1
    assert result is None
    assert meta.retried is False
