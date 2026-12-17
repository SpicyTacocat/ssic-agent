import httpx
import pytest
from conftest import FakeGemini, search_reply, text_reply
from google import genai
from google.genai import errors, types

from ssic_agent import llm
from ssic_agent.config import Settings
from ssic_agent.tools import make_search_tool


def quota_error(delay=None):
    details = []
    if delay is not None:
        details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]
    return errors.ClientError(429, {"error": {"details": details}})


def busy_error():
    return errors.ServerError(503, {"error": {}})


@pytest.fixture
def waits(monkeypatch):
    """Record the waits instead of sleeping."""
    recorded = []
    monkeypatch.setattr(llm.time, "sleep", recorded.append)
    return recorded


def fails_with(*failures):
    """A function that raises each failure in turn, then returns "done"."""
    remaining = list(failures)

    def fn():
        if remaining:
            raise remaining.pop(0)
        return "done"

    return fn


# --- make_client ---


def test_make_client_reads_the_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")

    assert isinstance(llm.make_client(), genai.Client)


# --- get_retry_delay ---


def test_retry_delay_adds_a_second_to_what_gemini_asks_for():
    assert llm.get_retry_delay(quota_error("8s")) == 9.0


def test_retry_delay_uses_the_default_when_gemini_gives_none():
    assert llm.get_retry_delay(quota_error(), default=20.0) == 20.0


# --- with_backoff ---


def test_backoff_returns_the_result_without_waiting(waits):
    assert llm.with_backoff(fails_with(), Settings()) == "done"
    assert waits == []


def test_backoff_waits_as_long_as_gemini_asks_on_429(waits):
    assert llm.with_backoff(fails_with(quota_error("8s")), Settings()) == "done"
    assert waits == [9.0]


def test_backoff_waits_60_seconds_on_503(waits):
    assert llm.with_backoff(fails_with(busy_error()), Settings()) == "done"
    assert waits == [60]


def test_backoff_stops_when_the_wait_is_too_long(waits):
    with pytest.raises(llm.QuotaExhausted, match="Quota exhausted, retry in 1.0 h"):
        llm.with_backoff(fails_with(quota_error("3599s")), Settings(max_wait=120))
    assert waits == []


def test_backoff_gives_up_after_max_attempts(waits):
    always_busy = fails_with(*[busy_error()] * 5)

    with pytest.raises(RuntimeError, match="save progress"):
        llm.with_backoff(always_busy, Settings(max_attempts=3))
    assert waits == [60, 60, 60]


@pytest.mark.parametrize(
    "error", [errors.ClientError(400, {"error": {}}), errors.ServerError(500, {"error": {}})]
)
def test_backoff_does_not_hide_other_errors(waits, error):
    with pytest.raises(type(error)):
        llm.with_backoff(fails_with(error), Settings())
    assert waits == []


def test_callers_can_catch_quota_exhausted_as_a_runtime_error():
    assert issubclass(llm.QuotaExhausted, RuntimeError)


# --- request_count and token_count ---


@pytest.fixture
def tool_config(index):
    return types.GenerateContentConfig(tools=[make_search_tool(index, limit=10)])


def generate(gemini, config):
    return gemini.client.models.generate_content(model="m", contents="hi", config=config)


@pytest.mark.parametrize(
    "replies",
    [
        [text_reply("done")],
        [search_reply("sale"), text_reply("done")],
        # Two searches asked for together are one round.
        [search_reply("sale"), search_reply("farm", "games"), text_reply("done")],
        # The SDK stops after 10 requests, so the last search gets no follow-up.
        [search_reply("sale")] * 11,
    ],
)
def test_request_count_matches_the_requests_sent(tool_config, replies):
    gemini = FakeGemini(replies)

    response = generate(gemini, tool_config)

    assert llm.request_count(response) == gemini.requests


def test_request_count_on_a_chat_counts_only_the_new_message(tool_config):
    gemini = FakeGemini(
        [
            search_reply("sale"),
            search_reply("farm"),
            text_reply("first"),
            text_reply("second"),
            search_reply("games"),
            text_reply("third"),
        ]
    )
    chat = gemini.client.chats.create(model="m", config=tool_config)
    counts = []
    for message in ["one", "two", "three"]:
        turns_before = len(chat.get_history())
        response = chat.send_message(message)
        counts.append(llm.request_count(response, chat.get_history()[turns_before:]))

    assert counts == [3, 1, 2]


def test_request_count_on_a_chat_that_hits_the_sdk_limit(tool_config):
    gemini = FakeGemini([search_reply("sale")] * 11)
    chat = gemini.client.chats.create(model="m", config=tool_config)

    response = chat.send_message("hi")

    assert llm.request_count(response, chat.get_history()) == gemini.requests


def test_token_count_covers_only_the_last_request(tool_config):
    gemini = FakeGemini([search_reply("sale", tokens=10), text_reply("done", tokens=40)])

    assert llm.token_count(generate(gemini, tool_config)) == 40


def test_track_tokens_records_every_request(tool_config):
    gemini = FakeGemini([search_reply("sale", tokens=10), text_reply("done", tokens=40)])

    with llm.track_tokens() as tokens:
        generate(gemini, tool_config)

    assert tokens == [10, 40]


def test_track_tokens_records_only_inside_its_block(tool_config):
    gemini = FakeGemini([text_reply("a", 1), text_reply("b", 2), text_reply("c", 3)])

    generate(gemini, tool_config)
    with llm.track_tokens() as tokens:
        generate(gemini, tool_config)
    generate(gemini, tool_config)

    assert tokens == [2]


def test_track_tokens_works_with_the_real_client(monkeypatch):
    def answer(transport, request):
        return httpx.Response(200, json=text_reply("done", tokens=7), request=request)

    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", answer)

    with llm.make_client() as client, llm.track_tokens() as tokens:
        client.models.generate_content(model="m", contents="hi")

    assert tokens == [7]


def test_track_tokens_ignores_failed_requests(monkeypatch):
    def refuse(transport, request):
        return httpx.Response(503, json={"error": {}}, request=request)

    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)

    with (
        llm.make_client() as client,
        llm.track_tokens() as tokens,
        pytest.raises(errors.ServerError),
    ):
        client.models.generate_content(model="m", contents="hi")

    assert tokens == []


def test_token_count_is_zero_without_usage_data():
    assert llm.token_count(types.GenerateContentResponse()) == 0
