"""The data formats passed between steps."""

from typing import Literal

from pydantic import BaseModel, Field, computed_field, model_validator


class Candidate(BaseModel):
    code: str = Field(pattern=r"^\d{5}$")
    title: str


class FinderResult(BaseModel):
    """What the finder returns: the keywords it searched and every plausible code."""

    keywords: list[str]
    candidates: list[Candidate]  # may be empty; finder.py then retries


class RankerInput(BaseModel):
    """What the ranker is given: the activity and the finder's valid candidates."""

    description: str
    candidates: list[Candidate] = Field(min_length=1)


class RankerResult(BaseModel):
    """What the ranker returns. ranker.py checks that the codes are candidates."""

    primary: str
    secondary: str | None  # None when the business has only one activity
    reason: str

    @model_validator(mode="after")
    def _codes_differ(self):
        if self.primary == self.secondary:
            raise ValueError("primary and secondary must be different codes")
        return self


class Classification(BaseModel):
    """The result for one description, in the same format for every agent.

    An agent with a single step (the baseline) reports its use under the finder.
    """

    status: Literal["ok", "no_candidates", "invalid"]
    primary: str | None = None
    primary_section: str | None = None
    secondary: str | None = None
    secondary_section: str | None = None
    reason: str = ""
    candidates: list[str] = []  # the finder's valid codes; the baseline has none
    keywords: list[str] = []  # every search_ssic_code keyword, in order, retries included
    finder_retried: bool = False
    ranker_retried: bool = False
    seconds: float
    tokens_finder: int = 0  # last request of each call only: see llm.token_count
    tokens_ranker: int = 0
    tokens_full: int | None = None  # every request, both agents; None = not recorded
    calls_finder: int = 0  # calls we made, retries included
    calls_ranker: int = 0
    requests_total: int  # requests the SDK really sent; compare this with the quota
    searches: int  # times search_ssic_code ran

    @computed_field
    @property
    def calls_total(self) -> int:
        return self.calls_finder + self.calls_ranker
