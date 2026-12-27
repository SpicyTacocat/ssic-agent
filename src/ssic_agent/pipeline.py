"""Steps 1 to 5 for one description: the finder, then the ranker, then one result row."""

from collections.abc import Callable
from typing import TypeVar

from google import genai

from ssic_agent.config import Settings
from ssic_agent.data import SsicIndex
from ssic_agent.finder import find_candidates
from ssic_agent.llm import track_tokens, with_backoff
from ssic_agent.ranker import rank
from ssic_agent.schemas import Classification, RankerInput

T = TypeVar("T")


def classify(
    description: str, *, client: genai.Client, index: SsicIndex, settings: Settings
) -> Classification:
    """Classify one description with the two-step agent, waiting out rate limits.

    A rate limit restarts only the agent it stopped, and only the attempts that
    finished are timed and counted.
    """
    (found, finder), finder_tokens = _run_agent(
        lambda: find_candidates(description, client=client, index=index, settings=settings),
        settings,
    )
    use = {
        "candidates": [c.code for c in found.candidates],
        "keywords": finder.searched,
        "finder_retried": finder.retried,
        "tokens_finder": finder.tokens,
        "calls_finder": finder.calls,
        "searches": finder.searches,
    }
    if not found.candidates:
        return Classification(
            status="no_candidates",
            reason="The finder returned no valid candidates",
            seconds=finder.seconds,
            tokens_full=_total(finder_tokens),
            requests_total=finder.requests,
            **use,
        )

    task = RankerInput(description=description, candidates=found.candidates)
    (ranking, ranker), ranker_tokens = _run_agent(
        lambda: rank(task, client=client, settings=settings), settings
    )
    use |= {
        "ranker_retried": ranker.retried,
        "seconds": round(finder.seconds + ranker.seconds, 2),
        "tokens_ranker": ranker.tokens,
        "tokens_full": _total(finder_tokens + ranker_tokens),
        "calls_ranker": ranker.calls,
        "requests_total": finder.requests + ranker.calls,  # the ranker has no tools
    }
    if ranking is None:
        return Classification(
            status="invalid", reason=f"Invalid ranking: {'; '.join(ranker.problems)}", **use
        )
    return Classification(
        status="ok",
        primary=ranking.primary,
        primary_section=index.section(ranking.primary),
        secondary=ranking.secondary,
        secondary_section=index.section(ranking.secondary) if ranking.secondary else None,
        reason=ranking.reason,
        **use,
    )


def _run_agent(agent: Callable[[], T], settings: Settings) -> tuple[T, list[int]]:
    """Run one agent; return its answer and the tokens of each request it made."""

    def attempt() -> tuple[T, list[int]]:
        with track_tokens() as tokens:  # inside the retry, so a failed attempt isn't counted
            return agent(), tokens

    return with_backoff(attempt, settings)


def _total(tokens: list[int]) -> int | None:
    return sum(tokens) if tokens else None  # None = not recorded
