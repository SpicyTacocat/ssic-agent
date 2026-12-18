import json

import httpx
import pandas as pd
import pytest
from google import genai

from ssic_agent.data import SsicIndex
from ssic_agent.llm import http_options

# Made-up wording; only the codes and sections need to look real.
SSIC_ROWS = [
    ("01111", "A", "Growing of leafy vegetables", "Cultivation in soil.", "Spinach farm"),
    ("46900", "G", "Wholesale trade", "Sale of goods to businesses.", "<Blank>"),
    ("47719", "G", "Retail sale of clothing", "Sale of goods to the public.", "Boutique"),
    ("62011", "K", "Software development", "Writing of programs.", "Mobile apps (games)"),
    ("70201", "N", "Management consultancy", "Advice to businesses.", "<Blank>"),
    ("82304", "O", "Event organising", "Running of exhibitions.", "Trade fairs"),
]


@pytest.fixture
def ssic_table():
    return pd.DataFrame(
        SSIC_ROWS, columns=["SSIC_5D", "Section", "Title", "Definition", "Example"]
    )


@pytest.fixture
def index(ssic_table):
    return SsicIndex(ssic_table)


def text_reply(text, tokens=1):
    """A Gemini reply that answers in text."""
    return _reply([{"text": text}], tokens)


def search_reply(*keywords, tokens=1):
    """A Gemini reply that asks for one search per keyword."""
    calls = [
        {"functionCall": {"name": "search_ssic_code", "args": {"keyword": keyword}}}
        for keyword in keywords
    ]
    return _reply(calls, tokens)


def _reply(parts, tokens):
    return {
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {"totalTokenCount": tokens},
    }


class FakeGemini:
    """The real SDK client on a fake network: replies in order, records requests."""

    def __init__(self, replies):
        self.requests = 0
        self.sent = []  # the JSON body of each request
        self.paths = []  # the URL path of each request
        self._replies = iter(replies)
        self.client = genai.Client(
            api_key="fake",
            vertexai=False,
            http_options=http_options(transport=httpx.MockTransport(self._answer)),
        )

    def _answer(self, request):
        self.requests += 1
        self.sent.append(json.loads(request.content))
        self.paths.append(request.url.path)
        return httpx.Response(200, json=next(self._replies))
