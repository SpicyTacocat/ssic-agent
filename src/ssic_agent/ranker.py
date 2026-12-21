"""Step 4: the ranker agent picks the primary and secondary code from the candidates."""

import time
from dataclasses import dataclass, field

from google import genai
from google.genai import types
from pydantic import ValidationError

from ssic_agent.config import Settings
from ssic_agent.llm import token_count
from ssic_agent.schemas import Candidate, RankerInput, RankerResult

RANKER_INSTRUCTION = """You are an employee of the Singapore Department of Statistics. You are given a principal activity and a list of candidate Singapore Standard Industrial Classification (SSIC) codes with their titles.
Choose only from the candidates. Return:
- primary: the code that best fits the main activity.
- secondary: the code for the next most important activity, or null if there is only one activity. It must differ from the primary.
- reason: one or two sentences on why you chose them."""

# The same 4 rules as the baseline, so the two agents differ only in their steps.
RANKER_RULES = """

Rules for assigning SSIC codes:
1. If several activities are listed, choose the code for the activity that brings the most value.
2. Sales to businesses = wholesale (46xxx). Sales to the public = retail (47xxx). If unclear, assume sales to businesses.
3. If sales are stated with other activities, lean towards the sales activity as it is usually the most significant.
4. Use an "n.e.c." code only when no specific code fits."""


@dataclass
class RankerMeta:
    retried: bool = False
    seconds: float = 0.0
    tokens: int = 0
    calls: int = 0  # send_message calls; without tools, each is one API request
    problems: list[str] = field(default_factory=list)  # what is wrong with the last answer


def check_ranking(result: RankerResult, candidates: list[Candidate]) -> list[str]:
    """Return what is wrong with a ranking; an empty list means it is fine.

    RankerResult itself already rejects primary == secondary.
    """
    codes = {c.code for c in candidates}
    problems = []
    if result.primary not in codes:
        problems.append(f"primary {result.primary} is not one of the candidates")
    if result.secondary is not None and result.secondary not in codes:
        problems.append(f"secondary {result.secondary} is not one of the candidates")
    return problems


def rank(
    task: RankerInput, *, client: genai.Client, settings: Settings
) -> tuple[RankerResult | None, RankerMeta]:
    """Rank the candidates, with one follow-up if the answer is wrong.

    The result is None if it is still wrong; RankerMeta.problems says why.
    This doesn't wait out rate limits: the caller wraps it in with_backoff.
    """
    meta = RankerMeta()
    if len(task.candidates) == 1:
        only = task.candidates[0].code
        return RankerResult(primary=only, secondary=None, reason="single candidate"), meta

    chat = client.chats.create(
        model=settings.ranker_model_id,
        config=types.GenerateContentConfig(
            temperature=settings.temperature,
            system_instruction=RANKER_INSTRUCTION + (RANKER_RULES if settings.use_rules else ""),
            response_mime_type="application/json",
            response_schema=RankerResult,
        ),
    )

    def ask(message: str) -> RankerResult | None:
        start = time.perf_counter()
        response = chat.send_message(message)
        meta.seconds = round(meta.seconds + time.perf_counter() - start, 2)
        meta.tokens += token_count(response)
        meta.calls += 1
        # Read the text here: response.parsed hides why an answer was rejected.
        try:
            result = RankerResult.model_validate_json(response.text or "")
        except ValidationError as e:
            meta.problems = [error["msg"] for error in e.errors()]
            return None
        meta.problems = check_ranking(result, task.candidates)
        return None if meta.problems else result

    result = ask(_first_message(task))
    if result is None and settings.use_retry:
        meta.retried = True
        result = ask(
            f"Your answer can't be used: {'; '.join(meta.problems)}. "
            "Choose again, using only codes from the candidates."
        )
    return result, meta


def _first_message(task: RankerInput) -> str:
    candidates = "\n".join(f"{c.code}: {c.title}" for c in task.candidates)
    return f'Principal activity: "{task.description}"\nCandidates:\n{candidates}'
