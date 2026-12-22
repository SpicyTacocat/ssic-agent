"""Step 1: load the SSIC table and look codes up in it."""

import os

import pandas as pd


def load_ssic(path) -> pd.DataFrame:
    """Read the SSIC table, with codes as text so leading zeros survive."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run from the repo root")
    table = pd.read_excel(path, dtype={"SSIC_5D": str})
    if not table["SSIC_5D"].str.fullmatch(r"[0-9]{5}", na=False).all():
        raise ValueError(f"Some SSIC codes in {path} are not 5 digits; check leading zeros")
    return table


class SsicIndex:
    """Lookups on the SSIC table. Build it once and pass it to whatever needs it."""

    def __init__(self, table: pd.DataFrame):
        self.table = table
        assert table["SSIC_5D"].is_unique, "Duplicate SSIC codes in the table: check the data file"
        self.valid_codes = frozenset(table["SSIC_5D"])
        self._sections = dict(zip(table["SSIC_5D"], table["Section"], strict=True))
        self._titles = dict(zip(table["SSIC_5D"], table["Title"], strict=True))

    def section(self, code: str) -> str:
        """Return the section letter for a code, or "No Matching Section"."""
        if code not in self._sections:
            print(f"No section found for SSIC 5-digit code {code}")
            return "No Matching Section"
        print(f"Section for SSIC 5-digit code {code}: {self._sections[code]}")
        return self._sections[code]

    def title(self, code: str) -> str:
        """Return the title for a code, or "No Matching Title"."""
        return self._titles.get(code, "No Matching Title")
