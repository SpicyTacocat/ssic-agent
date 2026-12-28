"""Eval run 1: the original one-step classifier, where one call picks one code."""

import time

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from ssic_agent.config import Settings
from ssic_agent.data import SsicIndex
from ssic_agent.llm import request_count, token_count, track_tokens, with_backoff
from ssic_agent.schemas import Classification
from ssic_agent.tools import make_search_tool

# Frozen, down to the spaces: changing a prompt makes new runs impossible to
# compare with the 65% holdout run. test_baseline.py checks them.
INSTRUCTION_WITH_RULES = '''
    You are an employee of the Singapore Department of Statistics. You are tasked with providing the appropriate Singapore Standard Industrial Classification (SSIC) code for a given principal activity.
    You will pick crucial keywords from the principal activities and use search_ssic_code tool to find the most appropriate 5 digit SSIC code (e.g. '82304') for the given principal activity. 

    Rules for assigning SSIC codes:
    1. If several activities are listed, choose the code for the activity that brings the most value.
    2. Sales to businesses = wholesale (46xxx). Sales to the public = retail (47xxx). If unclear, assume sales to businesses.
    3. If sales are stated with other activities, lean towards the sales activity as it is usually the most significant.
    4. Use an "n.e.c." code only when no specific code fits.
    '''

INSTRUCTION_WITHOUT_RULES = '''
    You are an employee of the Singapore Department of Statistics. You are tasked with providing the appropriate Singapore Standard Industrial Classification (SSIC) code for a given principal activity.
    You will pick crucial keywords from the principal activities and use search_ssic_code tool to find the most appropriate 5 digit SSIC code (e.g. '82304') for the given principal activity. 
    '''


class SSICResult(BaseModel):
    code: str = Field(pattern=r"^\d{5}$")  # exactly 5 digits


def classify_baseline(
    description: str, *, client: genai.Client, index: SsicIndex, settings: Settings
) -> Classification:
    """Classify one description, waiting out rate limits.

    A rate limit restarts the attempt, and only the attempt that finished is
    timed and counted.
    """
    return with_backoff(lambda: _classify_once(description, client, index, settings), settings)


def _classify_once(
    description: str, client: genai.Client, index: SsicIndex, settings: Settings
) -> Classification:
    searches = []
    config = types.GenerateContentConfig(
        temperature=settings.temperature,
        system_instruction=(
            INSTRUCTION_WITH_RULES if settings.use_rules else INSTRUCTION_WITHOUT_RULES
        ),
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
        response_schema=SSICResult,
    )
    seconds = 0.0
    tokens = calls = requests = 0

    def ask(message: str) -> str | None:
        nonlocal seconds, tokens, calls, requests
        start = time.perf_counter()
        response = client.models.generate_content(
            model=settings.model_id, config=config, contents=message
        )
        print(response.text)
        seconds += round(time.perf_counter() - start, 2)
        tokens += token_count(response)
        calls += 1
        requests += request_count(response)
        return response.parsed.code if response.parsed else None

    with track_tokens() as all_tokens:
        code = ask(
            f'Provide a possible SSIC code for the given principal activity: "{description}"'
        )
        if code not in index.valid_codes and settings.use_retry:
            code = ask(
                f'For principal activity: "{description}", your previous answer SSIC {code} is '
                "not a valid SSIC 2025 code. Use search_ssic_code and return a code that appears "
                "in its results."
            )

    valid = code in index.valid_codes
    return Classification(
        status="ok" if valid else "invalid",
        primary=code if valid else None,
        primary_section=index.section(code) if valid else None,
        reason="" if valid else f"Invalid SSIC, {code}",
        keywords=[search["keyword"] for search in searches],
        finder_retried=calls > 1,
        seconds=round(seconds, 2),
        tokens_finder=tokens,
        tokens_full=sum(all_tokens) if all_tokens else None,
        calls_finder=calls,
        requests_total=requests,
        searches=len(searches),
    )
