"""The search tool the model can call."""

from collections.abc import Callable

from ssic_agent.data import SsicIndex

NO_MATCH = "No matching SSIC 5-digit codes found, try a broader word"


def make_search_tool(
    index: SsicIndex, limit: int, log: list[dict] | None = None
) -> Callable[[str], list[dict]]:
    """Build search_ssic_code for one SSIC table.

    Pass a list as log to record the keyword and returned codes of each search.
    Use a new list for each description.
    """
    table = index.table

    # The model reads this function's name, type hints and docstring,
    # so changing any of them changes the prompt.
    def search_ssic_code(keyword: str) -> list[dict]:
        '''
        Use this function when requested for the SSIC 5-digit codes based on a keyword search.
        Returns a dictionary of SSIC 5-digit codes that match the provided keyword in their title, definition, or example.
        '''
        print(keyword)
        matches = table.loc[
            table["Title"].str.contains(keyword, case=False, na=False, regex=False)
            | table["Definition"].str.contains(keyword, case=False, na=False, regex=False)
            | table["Example"].str.contains(keyword, case=False, na=False, regex=False)
        ].head(limit)

        if log is not None:
            log.append({"keyword": keyword, "codes": matches["SSIC_5D"].tolist()})

        if matches.empty:
            return [{"SSIC_5D": "No matching SSIC", "Section": "NA", "Title": NO_MATCH, "Definition": NO_MATCH, "Example": ""}]
        return matches.to_dict(orient="records")

    return search_ssic_code
