import hashlib

import pytest
from conftest import FakeGemini, search_reply, text_reply
from test_tools import ORDER_INDEX, WORDS_INDEX

from ssic_agent.baseline import classify_baseline
from ssic_agent.config import Settings

VALID = '{"code": "82304"}'
UNKNOWN = '{"code": "99999"}'  # right format, but not in the SSIC table


def classify(gemini, index, **settings):
    return classify_baseline(
        "trade fairs", client=gemini.client, index=index, settings=Settings(**settings)
    )


def user_message(body):
    return body["contents"][0]["parts"][0]["text"]


# The baseline prompts are frozen so results stay comparable with the 65% holdout
# run. These are the hashes of the two prompts in the original classify.py.
@pytest.mark.parametrize(
    ("use_rules", "sha256"),
    [
        (True, "5944c31c0e83b67cf56263f5f4856c5c947b4f591970d311dc8ad5cd7a990ce3"),
        (False, "84345bbcbeb50a97807319cb659cf3e53700e0579ca2bec259b1340d68e75875"),
    ],
)
def test_system_prompt_is_unchanged(index, use_rules, sha256):
    gemini = FakeGemini([text_reply(VALID)])

    classify(gemini, index, use_rules=use_rules)

    prompt = gemini.sent[0]["systemInstruction"]["parts"][0]["text"]
    assert hashlib.sha256(prompt.encode()).hexdigest() == sha256


def test_first_message_is_unchanged(index):
    gemini = FakeGemini([text_reply(VALID)])

    classify(gemini, index)

    assert user_message(gemini.sent[0]) == (
        'Provide a possible SSIC code for the given principal activity: "trade fairs"'
    )


def test_valid_code_becomes_the_primary(index):
    gemini = FakeGemini([search_reply("fair"), text_reply(VALID, tokens=40)])

    result = classify(gemini, index)

    assert result.status == "ok"
    assert (result.primary, result.primary_section) == ("82304", "O")
    assert (result.secondary, result.secondary_section) == (None, None)
    assert result.finder_retried is False
    assert result.tokens_finder == 40
    assert result.calls_total == 1
    assert result.requests_total == gemini.requests == 2
    assert result.searches == 1


def test_unknown_code_is_retried_once_with_feedback(index):
    gemini = FakeGemini([text_reply(UNKNOWN, tokens=10), text_reply(VALID, tokens=20)])

    result = classify(gemini, index)

    assert user_message(gemini.sent[1]) == (
        'For principal activity: "trade fairs", your previous answer SSIC 99999 is not a valid '
        "SSIC 2025 code. Use search_ssic_code and return a code that appears in its results."
    )
    assert result.status == "ok"
    assert result.primary == "82304"
    assert result.finder_retried is True
    assert result.tokens_finder == 30
    assert result.calls_total == 2
    assert result.requests_total == 2


def test_keywords_are_the_searches_in_order_retry_included(index):
    gemini = FakeGemini(
        [
            search_reply("fair", "trade"),
            text_reply(UNKNOWN),
            search_reply("exhibition"),
            text_reply(VALID),
        ]
    )

    result = classify(gemini, index)

    assert result.keywords == ["fair", "trade", "exhibition"]
    assert result.searches == 3


def test_keywords_are_empty_without_searches(index):
    assert classify(FakeGemini([text_reply(VALID)]), index).keywords == []


def test_tokens_full_covers_every_request(index):
    gemini = FakeGemini(
        [
            search_reply("fair", tokens=10),
            text_reply(UNKNOWN, tokens=20),
            search_reply("trade", tokens=30),
            text_reply(VALID, tokens=40),
        ]
    )

    result = classify(gemini, index)

    assert result.tokens_finder == 60  # last request of each call, as before
    assert result.tokens_full == 100


def test_still_unknown_after_the_retry_is_invalid(index):
    gemini = FakeGemini([text_reply(UNKNOWN), text_reply(UNKNOWN)])

    result = classify(gemini, index)

    assert gemini.requests == 2
    assert result.status == "invalid"
    assert (result.primary, result.primary_section) == (None, None)
    assert result.reason == "Invalid SSIC, 99999"


def test_answer_that_breaks_the_schema_is_retried(index):
    gemini = FakeGemini([text_reply("no idea"), text_reply(VALID)])

    result = classify(gemini, index)

    assert result.primary == "82304"
    assert result.finder_retried is True


def test_no_retry_when_the_setting_is_off(index):
    gemini = FakeGemini([text_reply(UNKNOWN)])

    result = classify(gemini, index, use_retry=False)

    assert result.status == "invalid"
    assert result.calls_total == 1


@pytest.mark.parametrize(
    ("title_first", "order"),
    [(False, ["00001", "00002", "00003"]), (True, ["00003", "00002", "00001"])],
)
def test_search_order_follows_the_title_first_setting(title_first, order):
    gemini = FakeGemini([search_reply("sale"), text_reply('{"code": "00003"}')])

    classify(gemini, ORDER_INDEX, title_first=title_first)

    result = gemini.sent[1]["contents"][-1]["parts"][0]["functionResponse"]["response"]["result"]
    assert [row["SSIC_5D"] for row in result] == order


@pytest.mark.parametrize(("all_words", "code"), [(False, "No matching SSIC"), (True, "00011")])
def test_search_follows_the_all_words_setting(all_words, code):
    gemini = FakeGemini(
        [search_reply("wholesale construction materials"), text_reply('{"code": "00011"}')]
    )

    classify(gemini, WORDS_INDEX, all_words=all_words)

    result = gemini.sent[1]["contents"][-1]["parts"][0]["functionResponse"]["response"]["result"]
    assert [row["SSIC_5D"] for row in result] == [code]
