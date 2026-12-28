"""Replay logged finder keywords through the search tool, all_words off and on.

No API calls: the keywords come from Thursday's finder recall CSVs, and each one
is searched on the real SSIC table with the run's own title_first setting and
the agent's limit of 10. Run from the repo root:

    python scripts/try_all_words.py
    python scripts/try_all_words.py --ids 103 119

Prints the gold primary code's rank (1-10, or - if not in the top 10) for every
keyword, and saves the same rows to results/finder_recall/all_words_replay.csv.
The keywords are the ones the finder reported, which can differ a little from
the ones it really searched.
"""

import argparse
from pathlib import Path

import pandas as pd

from ssic_agent.config import Settings
from ssic_agent.data import SsicIndex, load_ssic
from ssic_agent.tools import make_search_tool

OUT_DIR = Path("results/finder_recall")
FILES = [
    OUT_DIR / f"finder_recall_title_first_{mode}_run{n}.csv"
    for mode, n in [("off", 1), ("off", 2), ("on", 1), ("on", 2)]
]
IDS = ["103", "107", "114", "119"]


def rank(codes: list[str], gold: str) -> int | None:
    return codes.index(gold) + 1 if gold in codes else None


def replay(files: list[Path], index: SsicIndex, ids: list[str]) -> pd.DataFrame:
    """One row per run, ID and keyword, with the gold code's rank off and on."""
    limit = Settings().search_limit
    records = []
    for path in files:
        rows = pd.read_csv(path, dtype=str)
        for _, row in rows[rows["ID"].isin(ids)].iterrows():
            title_first = str(row["title_first"]).strip().lower() == "true"
            off, on = (
                make_search_tool(index, limit, title_first=title_first, all_words=all_words)
                for all_words in (False, True)
            )
            for keyword in str(row["keywords"]).split(";"):
                records.append(
                    {
                        "run": path.stem,
                        "ID": row["ID"],
                        "gold": row["Gold primary"],
                        "title_first": title_first,
                        "keyword": keyword,
                        "rank_off": rank([r["SSIC_5D"] for r in off(keyword)], row["Gold primary"]),
                        "rank_on": rank([r["SSIC_5D"] for r in on(keyword)], row["Gold primary"]),
                    }
                )
    return pd.DataFrame(records, dtype=object)


def report(rows: pd.DataFrame) -> None:
    def show(value):
        return "-" if value is None else str(value)

    for (run, row_id), group in rows.groupby(["run", "ID"], sort=False):
        print(f"\n=== {run}, ID {row_id}, gold {group['gold'].iloc[0]}")
        print(f"{'off':>4} {'on':>4}  keyword")
        for _, row in group.iterrows():
            print(f"{show(row['rank_off']):>4} {show(row['rank_on']):>4}  {row['keyword']}")

    found = rows.groupby(["run", "ID"], sort=False).agg(
        off=("rank_off", lambda ranks: ranks.notna().any()),
        on=("rank_on", lambda ranks: ranks.notna().any()),
    )
    print(
        f"\ngold in top 10 by any keyword: off {found['off'].sum()}/{len(found)}, "
        f"on {found['on'].sum()}/{len(found)}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay finder keywords, all_words off and on.")
    parser.add_argument("--ids", nargs="+", default=IDS, help="rows to replay")
    parser.add_argument("--files", nargs="+", type=Path, default=FILES, help="finder CSVs")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "all_words_replay.csv")
    args = parser.parse_args(argv)

    index = SsicIndex(load_ssic(Settings().ssic_path))
    files = [path for path in args.files if path.exists()]
    rows = replay(files, index, args.ids)
    if rows.empty:
        raise SystemExit("None of those IDs are in the files")
    report(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
