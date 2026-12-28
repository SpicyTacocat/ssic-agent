import pytest
from conftest import FakeGemini, search_reply, text_reply
from test_tools import ORDER_INDEX, WORDS_INDEX

from ssic_agent.config import Settings
from ssic_agent.finder import FINDER_INSTRUCTION, filter_valid, find_candidates
from ssic_agent.schemas import Candidate


def answer(*codes, keywords=("fair",)):
    """A finder reply listing these codes."""
    candidates = ", ".join(f'{{"code": "{code}", "title": "model title"}}' for code in codes)
    keyword_list = ", ".join(f'"{k}"' for k in keywords)
    return text_reply(f'{{"keywords": [{keyword_list}], "candidates": [{candidates}]}}', tokens=5)


def find(gemini, index, **settings):
    return find_candidates(
        "trade fairs", client=gemini.client, index=index, settings=Settings(**settings)
    )


def last_user_turn(body):
    return body["contents"][-1]


def texts(body):
    return [part["text"] for turn in body["contents"] for part in turn["parts"] if "text" in part]


# --- filter_valid ---


def test_filter_valid_drops_unknown_codes(index):
    kept, dropped = filter_valid([Candidate(code="99999", title="x")], index)

    assert (kept, dropped) == ([], ["99999"])


def test_filter_valid_takes_titles_from_the_table(index):
    kept, _ = filter_valid([Candidate(code="82304", title="made up by the model")], index)

    assert kept == [Candidate(code="82304", title="Event organising")]


def test_filter_valid_removes_repeats_and_keeps_the_order(index):
    codes = ["82304", "99999", "01111", "82304", "99999"]

    kept, dropped = filter_valid([Candidate(code=c, title="x") for c in codes], index)

    assert [c.code for c in kept] == ["82304", "01111"]
    assert dropped == ["99999"]


# --- find_candidates: first answer is fine ---


def test_valid_candidates_need_no_retry(index):
    gemini = FakeGemini([search_reply("fair"), answer("82304", "70201")])

    result, meta = find(gemini, index)

    assert [c.code for c in result.candidates] == ["82304", "70201"]
    assert result.candidates[0].title == "Event organising"
    assert result.keywords == ["fair"]
    assert meta.retried is False
    assert (meta.calls, meta.requests, meta.searches) == (1, 2, 1)
    assert meta.tokens == 5
    assert meta.dropped == []
    assert meta.hit_limit is False


def test_meta_records_the_keywords_really_searched(index):
    # The finder's answer names other keywords; the search log is what really ran.
    gemini = FakeGemini([search_reply("security", "alarms"), answer("82304", keywords=["fair"])])

    result, meta = find(gemini, index)

    assert meta.searched == ["security", "alarms"]
    assert result.keywords == ["fair"]


def test_some_unknown_codes_are_dropped_without_a_retry(index):
    gemini = FakeGemini([answer("82304", "99999")])

    result, meta = find(gemini, index)

    assert [c.code for c in result.candidates] == ["82304"]
    assert meta.dropped == ["99999"]
    assert meta.retried is False


def test_request_uses_the_settings_and_the_finder_prompt(index):
    gemini = FakeGemini([answer("82304")])

    find(gemini, index, model_id="model-a", temperature=0.3)

    body = gemini.sent[0]
    assert body["systemInstruction"]["parts"][0]["text"] == FINDER_INSTRUCTION
    assert body["generationConfig"]["temperature"] == 0.3
    assert "candidates" in body["generationConfig"]["responseSchema"]["properties"]
    assert body["tools"][0]["functionDeclarations"][0]["name"] == "search_ssic_code"
    assert texts(body) == ['Find the possible SSIC codes for the principal activity: "trade fairs"']


def test_model_id_is_used(index):
    gemini = FakeGemini([answer("82304")])

    find(gemini, index, model_id="model-a")

    assert gemini.paths[0].endswith("/models/model-a:generateContent")


def test_finder_prompt_has_no_ranking_rules():
    assert "Rules for assigning" not in FINDER_INSTRUCTION


# --- find_candidates: the retry ---


@pytest.mark.parametrize(
    ("first", "feedback"),
    [
        (answer("99999", "88888"), "None of these codes are valid SSIC 2025 codes: 99999, 88888."),
        (answer(), "You returned no usable candidates."),
        (text_reply("no idea", tokens=5), "You returned no usable candidates."),
    ],
    ids=["all codes unknown", "empty list", "unreadable answer"],
)
def test_retry_is_sent_once_on_the_same_chat(index, first, feedback):
    gemini = FakeGemini([first, answer("82304")])

    result, meta = find(gemini, index)

    first_message, model_turn, retry_message = gemini.sent[1]["contents"]
    assert first_message == gemini.sent[0]["contents"][0]
    # The model's own first reply goes back with the retry: that is the chat's
    # history, which a fresh generate_content call would not have.
    assert model_turn["role"] == "model"
    assert model_turn["parts"][0]["text"] == first["candidates"][0]["content"]["parts"][0]["text"]
    assert retry_message["role"] == "user"
    assert retry_message["parts"][0]["text"].startswith(feedback)
    assert [c.code for c in result.candidates] == ["82304"]
    assert meta.retried is True
    assert (meta.calls, meta.requests) == (2, 2)
    assert meta.tokens == 10


def test_still_nothing_after_the_retry_gives_an_empty_result(index):
    gemini = FakeGemini([answer("99999"), answer("88888")])

    result, meta = find(gemini, index)

    assert gemini.requests == 2
    assert result.candidates == []
    assert meta.retried is True
    assert meta.dropped == ["99999", "88888"]


def test_no_retry_when_the_setting_is_off(index):
    gemini = FakeGemini([answer()])

    result, meta = find(gemini, index, use_retry=False)

    assert gemini.requests == 1
    assert result.candidates == []
    assert meta.retried is False


def test_keywords_from_both_answers_are_kept(index):
    gemini = FakeGemini([answer(keywords=["fair"]), answer("82304", keywords=["fair", "trade"])])

    result, _ = find(gemini, index)

    assert result.keywords == ["fair", "trade"]


def test_retry_after_the_search_limit_answers_the_last_search(index):
    # The SDK stops after 10 requests, so the 10th search never gets its result.
    gemini = FakeGemini([search_reply("fair")] * 10 + [answer("82304")])

    result, meta = find(gemini, index)

    retry_turn = last_user_turn(gemini.sent[-1])
    assert retry_turn["parts"][0]["functionResponse"]["name"] == "search_ssic_code"
    assert retry_turn["parts"][1]["text"].startswith("You reached the search limit")
    assert [c.code for c in result.candidates] == ["82304"]
    assert meta.hit_limit is True
    assert meta.searches == 10
    assert meta.requests == gemini.requests == 11


@pytest.mark.parametrize(
    ("title_first", "order"),
    [(False, ["00001", "00002", "00003"]), (True, ["00003", "00002", "00001"])],
)
def test_search_order_follows_the_title_first_setting(title_first, order):
    gemini = FakeGemini([search_reply("sale"), answer("00003")])

    find(gemini, ORDER_INDEX, title_first=title_first)

    result = last_user_turn(gemini.sent[1])["parts"][0]["functionResponse"]["response"]["result"]
    assert [row["SSIC_5D"] for row in result] == order


@pytest.mark.parametrize(("all_words", "code"), [(False, "No matching SSIC"), (True, "00011")])
def test_search_follows_the_all_words_setting(all_words, code):
    gemini = FakeGemini([search_reply("wholesale construction materials"), answer("00011")])

    find(gemini, WORDS_INDEX, all_words=all_words)

    result = last_user_turn(gemini.sent[1])["parts"][0]["functionResponse"]["response"]["result"]
    assert [row["SSIC_5D"] for row in result] == [code]
