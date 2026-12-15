"""Talking to Gemini: the client, waiting out rate limits, and counting use."""

import time
from collections.abc import Callable
from itertools import pairwise
from typing import TypeVar

from google import genai
from google.genai import errors, types

from ssic_agent.config import Settings

T = TypeVar("T")


class QuotaExhausted(RuntimeError):
    """Gemini asked for a longer wait than Settings.max_wait."""


def make_client() -> genai.Client:
    """Create the client. The SDK reads the API key from the environment."""
    return genai.Client()


def get_retry_delay(e, default=20.0):
    """Return how many seconds a 429 error asks us to wait."""
    items = e.details.get("error", {}).get("details", [])
    for item in items:
        if item.get("@type", "").endswith("RetryInfo"):
            delay = item.get("retryDelay", "")       # e.g. "8s"
            return float(delay.rstrip("s")) + 1      # 9.0
    return default


def with_backoff(fn: Callable[[], T], settings: Settings) -> T:
    """Run fn, waiting and trying again when Gemini answers 429 or 503."""
    for _ in range(settings.max_attempts):
        try:
            return fn()
        except errors.APIError as e:
            if e.code == 429:
                delay = get_retry_delay(e)
                if delay > settings.max_wait:
                    raise QuotaExhausted(f"Quota exhausted, retry in {delay/3600:.1f} h. Save progress and rerun later.")
                print(f"Rate limit exceeded. Retrying in {delay:.1f} seconds...")
                time.sleep(delay)
            elif e.code == 503:
                print("High demand. Retrying in 60 seconds...")
                time.sleep(60)
            else:
                raise
    raise RuntimeError(f"Past {settings.max_attempts}th retry, save progress and rerun later.")


def request_count(
    response: types.GenerateContentResponse, chat_turns: list[types.Content] | None = None
) -> int:
    """Return how many API requests one call really made.

    The SDK sends another request after each round of tool calls.
    For a chat, pass the turns this message added to chat.get_history(),
    because the SDK doesn't put them on the response.
    """
    turns = response.automatic_function_calling_history if chat_turns is None else chat_turns
    turns = turns or []
    reply = response.candidates[0].content if response.candidates else None
    rounds = 0
    reply_is_counted = False
    for turn, next_turn in pairwise(turns):
        if any(part.function_response for part in next_turn.parts or []):
            rounds += 1
            # At its request limit, some SDK versions run the last tool call but
            # never send the result, so that call is also the final reply.
            reply_is_counted = reply_is_counted or turn is reply
    return rounds if reply_is_counted else rounds + 1


def token_count(response: types.GenerateContentResponse) -> int:
    """Return the tokens used by the last request of a call.

    This undercounts calls that use tools: the SDK drops the usage data of
    the earlier requests.
    """
    usage = response.usage_metadata
    return (usage.total_token_count or 0) if usage else 0
