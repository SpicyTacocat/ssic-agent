"""The search tool the model can call."""

import operator
from collections.abc import Callable
from functools import reduce

import pandas as pd

from ssic_agent.data import SsicIndex

NO_MATCH = "No matching SSIC 5-digit codes found, try a broader word"
STOPWORDS = {"of", "and", "the", "for", "in", "&"}


def _terms(keyword: str, all_words: bool) -> list[str]:
    """The parts of the keyword that must each be found in a row.

    Without all_words, the whole keyword is one term. With it, the terms are
    the words minus the stopwords, so a keyword of only stopwords has none and
    matches nothing. A single word that isn't a stopword stays as typed.
    """
    if not all_words:
        return [keyword]
    words = keyword.split()
    kept = [word for word in words if word.lower() not in STOPWORDS]
    return [keyword] if len(words) == len(kept) == 1 else kept


def _match(table: pd.DataFrame, terms: list[str], title_first: bool) -> pd.DataFrame:
    """Rows holding every term, in table order or title-first order."""
    # One list per field: does the field hold each term?
    title, definition, example = (
        [table[column].str.contains(term, case=False, na=False, regex=False) for term in terms]
        for column in ("Title", "Definition", "Example")
    )
    in_title = reduce(operator.and_, title)
    in_definition = reduce(operator.and_, definition)
    in_fields = zip(title, definition, example, strict=True)
    in_any = reduce(operator.and_, (t | d | e for t, d, e in in_fields))
    matches = table.loc[in_any]
    if title_first:
        # 0 = all in the title, 1 = all in the definition, 2 = the rest
        group = (~in_title).astype(int) + (~in_title & ~in_definition).astype(int)
        matches = matches.loc[group[matches.index].sort_values(kind="stable").index]
    return matches


def make_search_tool(
    index: SsicIndex,
    limit: int,
    log: list[dict] | None = None,
    *,
    title_first: bool = False,
    all_words: bool = False,
) -> Callable[[str], list[dict]]:
    """Build search_ssic_code for one SSIC table.

    Pass a list as log to record the keyword and returned codes of each search.
    Use a new list for each description.
    With title_first, title matches come first, then definition, then example
    matches, each in table order, before the limit is applied. Otherwise all
    matches are in table order.
    With all_words, a row matches if each word of the keyword, stopwords left
    out, is in its title, definition or example; the words may be in different
    fields. A keyword of only stopwords matches nothing. For title_first, a row
    counts as a title (or definition) match only if every word is in that field.
    """
    table = index.table

    # The model reads this function's name, type hints and docstring,
    # so changing any of them changes the prompt.
    def search_ssic_code(keyword: str) -> list[dict]:
        '''
        Use this function when requested for the SSIC 5-digit codes based on a keyword search.
        Returns a dictionary of SSIC 5-digit codes that match the provided keyword in their title, definition, or example.
        '''
        terms = _terms(keyword, all_words)
        matches = _match(table, terms, title_first).head(limit) if terms else table.head(0)

        if log is not None:
            log.append({"keyword": keyword, "codes": matches["SSIC_5D"].tolist()})

        if matches.empty:
            return [{"SSIC_5D": "No matching SSIC", "Section": "NA", "Title": NO_MATCH, "Definition": NO_MATCH, "Example": ""}]
        return matches.to_dict(orient="records")

    return search_ssic_code
