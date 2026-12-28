"""Steps 2 and 3: the finder agent looks up every plausible code, then code checks them."""

import time
from dataclasses import dataclass, field

from google import genai
from google.genai import types

from ssic_agent.config import Settings
from ssic_agent.data import SsicIndex
from ssic_agent.llm import request_count, token_count
from ssic_agent.schemas import Candidate, FinderResult
from ssic_agent.tools import make_search_tool

FINDER_INSTRUCTION = """You are an employee of the Singapore Department of Statistics. You are tasked with finding the Singapore Standard Industrial Classification (SSIC) codes that could fit a given principal activity.
Pick crucial keywords from the principal activity and use the search_ssic_code tool to look them up. If several activities are listed, search for each of them.
Return the keywords you searched, and every plausible 5 digit SSIC code (e.g. '82304') from the search results with its title. Do not choose between the codes: another step ranks them.
Only return codes that appeared in the search results."""


@dataclass
class FinderMeta:
    retried: bool = False
    hit_limit: bool = False  # a call ended at the SDK's request limit, still searching
    seconds: float = 0.0
    tokens: int = 0  # last request of each call only: see llm.token_count
    calls: int = 0  # send_message calls
    requests: int = 0  # API requests the SDK really sent
    searches: int = 0
    searched: list[str] = field(default_factory=list)  # keywords, in search order
    dropped: list[str] = field(default_factory=list)  # codes not in the SSIC table


def filter_valid(
    candidates: list[Candidate], index: SsicIndex
) -> tuple[list[Candidate], list[str]]:
    """Split candidates into (kept, dropped codes), without repeats.

    Kept candidates get their title from the SSIC table, not from the model.
    """
    kept, dropped = [], []
    for code in dict.fromkeys(c.code for c in candidates):
        if code in index.valid_codes:
            kept.append(Candidate(code=code, title=index.title(code)))
        else:
            dropped.append(code)
    return kept, dropped


def retry_message(dropped: list[str], hit_limit: bool) -> str:
    """Return the feedback for the one retry."""
    if hit_limit:
        return (
            "You reached the search limit before answering. Using the results of the searches "
            "you have already made, return every plausible candidate."
        )
    if dropped:
        return (
            f"None of these codes are valid SSIC 2025 codes: {', '.join(dropped)}. "
            "Use search_ssic_code and return only codes that appear in its results."
        )
    return (
        "You returned no usable candidates. Search again with broader or different keywords, "
        "and return every plausible candidate from the results."
    )


def find_candidates(
    description: str, *, client: genai.Client, index: SsicIndex, settings: Settings
) -> tuple[FinderResult, FinderMeta]:
    """Return the valid candidates for one description, retrying once if there are none.

    This doesn't wait out rate limits: the caller wraps it in with_backoff.
    """
    searches = []
    chat = client.chats.create(
        model=settings.model_id,
        config=types.GenerateContentConfig(
            temperature=settings.temperature,
            system_instruction=FINDER_INSTRUCTION,
            tools=[
                make_search_tool(
                    index,
                    settings.search_limit,
                    searches,
                    title_first=settings.title_first,
                    all_words=settings.all_words,
                )
            ],
            response_mime_type="application/json",
            response_schema=FinderResult,
        ),
    )
    meta = FinderMeta()
    keywords: list[str] = []

    def ask(message) -> list[Candidate]:
        turns_before = len(chat.get_history())
        start = time.perf_counter()
        response = chat.send_message(message)
        meta.seconds += round(time.perf_counter() - start, 2)
        meta.tokens += token_count(response)
        meta.calls += 1
        meta.requests += request_count(response, chat.get_history()[turns_before:])
        answer = response.parsed
        if not isinstance(answer, FinderResult):  # None if the reply didn't fit the schema
            return []
        keywords.extend(answer.keywords)
        return answer.candidates

    kept, dropped = filter_valid(
        ask(f'Find the possible SSIC codes for the principal activity: "{description}"'), index
    )
    meta.dropped += dropped

    if not kept and settings.use_retry:
        meta.retried = True
        unanswered = _unanswered_searches(chat)
        meta.hit_limit = bool(unanswered)
        feedback = types.Part(text=retry_message(dropped, meta.hit_limit))
        kept, dropped = filter_valid(ask([*unanswered, feedback]), index)
        meta.dropped += dropped

    meta.searches = len(searches)
    meta.searched = [search["keyword"] for search in searches]
    meta.seconds = round(meta.seconds, 2)
    return FinderResult(keywords=list(dict.fromkeys(keywords)), candidates=kept), meta


def _unanswered_searches(chat) -> list[types.Part]:
    """Return a reply for each search left without a result at the SDK's request limit.

    The SDK runs that search but never sends back its result, so the history
    ends on a request for a result. Answering it keeps the history valid.
    """
    history = chat.get_history()
    last = history[-1] if history else None
    if not last or last.role != "model":
        return []
    return [
        types.Part(
            function_response=types.FunctionResponse(
                id=part.function_call.id,
                name=part.function_call.name,
                response={"result": "Not available: the search limit was reached."},
            )
        )
        for part in last.parts or []
        if part.function_call
    ]
