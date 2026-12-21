"""Try the full two-step agent on the first 3 holdout rows, using the real Gemini API.

Run from the repo root:

    python scripts/try_pipeline.py

Nothing is saved; the results are only printed.
"""

import pandas as pd

from ssic_agent.config import Settings
from ssic_agent.data import SsicIndex, load_ssic
from ssic_agent.llm import make_client
from ssic_agent.pipeline import classify
from ssic_agent.run_eval import DESCRIPTION, load_eval_set

EVAL_PATH = "data/holdout_20_new.xlsx"
ROWS = 3


def same_code(agent: str | None, gold) -> bool:
    """Compare a code with a gold label; a blank gold label matches an empty answer."""
    if pd.isna(gold):
        return agent is None
    return agent == gold


def main() -> None:
    settings = Settings()
    rows = load_eval_set(EVAL_PATH).head(ROWS)
    index = SsicIndex(load_ssic(settings.ssic_path))
    primary_right = secondary_right = 0

    with make_client() as client:
        for _, row in rows.iterrows():
            print(f"\n=== {row['ID']}: {row[DESCRIPTION]}")
            try:
                result = classify(row[DESCRIPTION], client=client, index=index, settings=settings)
            except RuntimeError as e:  # quota exhausted or too many retries
                print(f"{e}\nStopped early.")
                return
            gold_primary, gold_secondary = row["Gold primary"], row["Gold secondary"]
            primary_ok = same_code(result.primary, gold_primary)
            secondary_ok = same_code(result.secondary, gold_secondary)
            primary_right += primary_ok
            secondary_right += secondary_ok
            print(f"Status: {result.status}")
            print(f"Primary:   agent {result.primary}, gold {gold_primary}, correct {primary_ok}")
            print(
                f"Secondary: agent {result.secondary}, "
                f"gold {'blank' if pd.isna(gold_secondary) else gold_secondary}, "
                f"correct {secondary_ok}"
            )
            print(f"Reason: {result.reason}")
            print(f"Candidates: {len(result.candidates)}")
            print(
                f"Calls: {result.calls_total} (finder {result.calls_finder}, "
                f"ranker {result.calls_ranker}), requests: {result.requests_total}"
            )

    print(f"\nPrimary correct: {primary_right}/{len(rows)}")
    print(f"Secondary correct: {secondary_right}/{len(rows)}")


if __name__ == "__main__":
    main()
