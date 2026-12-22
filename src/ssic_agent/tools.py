"""The search tool the model can call."""

from collections.abc import Callable

from ssic_agent.data import SsicIndex

NO_MATCH = "No matching SSIC 5-digit codes found, try a broader word"


def make_search_tool(
    index: SsicIndex, limit: int, log: list[dict] | None = None, *, title_first: bool = False
) -> Callable[[str], list[dict]]:
    """Build search_ssic_code for one SSIC table.

    Pass a list as log to record the keyword and returned codes of each search.
    Use a new list for each description.
    With title_first, title matches come first, then definition, then example
    matches, each in table order, before the limit is applied. Otherwise all
    matches are in table order.
    """
    table = index.table

    # The model reads this function's name, type hints and docstring,
    # so changing any of them changes the prompt.
    def search_ssic_code(keyword: str) -> list[dict]:
        '''
        Use this function when requested for the SSIC 5-digit codes based on a keyword search.
        Returns a dictionary of SSIC 5-digit codes that match the provided keyword in their title, definition, or example.
        '''
        in_title, in_definition, in_example = (
            table[column].str.contains(keyword, case=False, na=False, regex=False)
            for column in ("Title", "Definition", "Example")
        )
        matches = table.loc[in_title | in_definition | in_example]
        if title_first:
            # 0 = in the title, 1 = in the definition only, 2 = in the example only
            group = (~in_title).astype(int) + (~in_title & ~in_definition).astype(int)
            matches = matches.loc[group[matches.index].sort_values(kind="stable").index]
        matches = matches.head(limit)

        if log is not None:
            log.append({"keyword": keyword, "codes": matches["SSIC_5D"].tolist()})

        if matches.empty:
            return [{"SSIC_5D": "No matching SSIC", "Section": "NA", "Title": NO_MATCH, "Definition": NO_MATCH, "Example": ""}]
        return matches.to_dict(orient="records")

    return search_ssic_code
