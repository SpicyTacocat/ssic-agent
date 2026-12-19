"""Check the finder's recall on the first holdout rows, using the real Gemini API.

Run from the repo root, with a new label for each change you want to compare:

    python scripts/try_finder.py --label before_fixes --rows 20

Rows go to results/finder_recall/<label>.csv as they finish, so running the same
command again continues a stopped run. A finished run adds one line to
results/finder_recall/summary.csv.
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from ssic_agent.config import Settings
from ssic_agent.data import SsicIndex, load_ssic
from ssic_agent.finder import find_candidates
from ssic_agent.llm import make_client, with_backoff
from ssic_agent.run_eval import DESCRIPTION, GOLD, load_eval_set

EVAL_PATH = "data/holdout_20_new.xlsx"
OUT_DIR = Path("results/finder_recall")


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def read_rows(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["ID", "label"])
    return pd.read_csv(path, dtype={"ID": str, "label": str})


def check_row(row, client, index, settings) -> dict:
    """Run the finder on one row, print the result and return it for saving."""
    print(f"\n=== {row['ID']}: {row[DESCRIPTION]}")
    result, meta = with_backoff(
        lambda: find_candidates(
            row[DESCRIPTION], client=client, index=index, settings=settings
        ),
        settings,
    )
    codes = [candidate.code for candidate in result.candidates]
    found = row["Gold primary"] in codes
    print(f"Gold primary: {row['Gold primary']}")
    print(f"Candidates ({len(codes)}): {', '.join(codes) or 'none'}")
    print(f"Gold primary in candidates: {found}")
    print(
        f"Meta: calls={meta.calls}, requests={meta.requests}, searches={meta.searches}, "
        f"retried={meta.retried}, dropped={meta.dropped}"
    )
    return {
        "ID": row["ID"],
        DESCRIPTION: row[DESCRIPTION],
        **{column: row[column] for column in GOLD},
        "gold_found": found,
        "n_candidates": len(codes),
        "candidates": ";".join(codes),
        "keywords": ";".join(result.keywords),
        "calls": meta.calls,
        "requests": meta.requests,
        "searches": meta.searches,
        "retried": meta.retried,
        "hit_limit": meta.hit_limit,
        "dropped": ";".join(meta.dropped),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check the finder's recall on the holdout.")
    parser.add_argument("--label", required=True, help="name of this run, e.g. before_fixes")
    parser.add_argument("--rows", type=int, default=3, help="rows to use (default: 3)")
    args = parser.parse_args(argv)

    rows_path, summary_path = OUT_DIR / f"{args.label}.csv", OUT_DIR / "summary.csv"
    if args.label in set(read_rows(summary_path)["label"]):
        raise SystemExit(f"'{args.label}' already finished; use another --label")

    settings = Settings()
    rows = load_eval_set(EVAL_PATH).head(args.rows)
    index = SsicIndex(load_ssic(settings.ssic_path))
    todo = rows[~rows["ID"].isin(read_rows(rows_path)["ID"])]

    with make_client() as client:
        for _, row in todo.iterrows():
            try:
                saved = check_row(row, client, index, settings)
            except RuntimeError as e:  # quota exhausted or too many retries
                print(f"{e}\nStopped early. Run the same command again to continue.")
                return
            append_row(rows_path, saved)

    done = read_rows(rows_path)
    found = done["gold_found"].sum()
    mean, most = round(done["n_candidates"].mean(), 2), done["n_candidates"].max()
    append_row(
        summary_path,
        {
            "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
            "label": args.label,
            "model_id": settings.model_id,
            "found": found,
            "rows": len(done),
            "recall": round(found / len(done), 3),
            "mean_candidates": mean,
            "max_candidates": most,
            "mean_requests": round(done["requests"].mean(), 2),
            "hit_limit": done["hit_limit"].sum(),
        },
    )
    print(f"\nRecall: {found}/{len(done)}, candidates per row: mean {mean}, max {most}")


if __name__ == "__main__":
    main()
