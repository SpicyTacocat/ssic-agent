"""Check the finder's recall on the holdout rows, using the real Gemini API.

Run from the repo root, once per title_first setting:

    python scripts/try_finder.py --title-first off
    python scripts/try_finder.py --title-first on

Each command starts the next run for that setting, numbered from 1. Its rows go
to results/finder_recall/finder_recall_title_first_<on|off>_run<N>.csv as they
finish, and its settings to the .json file of the same name. If a run stops
early, the same command continues it. A finished run adds one line to
results/finder_recall/summary_title_first.csv.
"""

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd
from google.genai import errors

from ssic_agent.config import Settings
from ssic_agent.data import SsicIndex, load_ssic
from ssic_agent.finder import find_candidates
from ssic_agent.llm import make_client, with_backoff
from ssic_agent.run_eval import DESCRIPTION, GOLD, load_eval_set

EVAL_PATH = "data/holdout_20_new.xlsx"
OUT_DIR = Path("results/finder_recall")
SUMMARY = "summary_title_first.csv"


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def add_all_words_column(path: Path) -> None:
    """Give a summary written before all_words existed the column, as False."""
    if not path.exists():
        return
    summary = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "all_words" not in summary.columns:
        summary.insert(summary.columns.get_loc("title_first") + 1, "all_words", "False")
        summary.to_csv(path, index=False)


def read_rows(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["ID"])
    return pd.read_csv(path, dtype={"ID": str})


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git_commit() -> str:
    """Return the commit the code ran from, or "" if git isn't available."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
    except OSError:
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def run_prefix(title_first: str, all_words: str) -> str:
    """Start of the run's file names. all_words off adds nothing, as before it existed."""
    words = "_all_words_on" if all_words == "on" else ""
    return f"finder_recall_title_first_{title_first}{words}_run"


def pick_run(prefix: str, log: dict) -> tuple[str, dict]:
    """Return the name and log of the run to work on.

    The latest run for these settings continues if it didn't finish and wasn't
    marked "abandoned" in its .json; otherwise a new run starts with the next
    number.
    """
    numbers = [
        int(match[1])
        for path in OUT_DIR.glob(f"{prefix}*.json")
        if (match := re.fullmatch(rf"{prefix}(\d+)", path.stem))
    ]
    latest = max(numbers, default=0)
    if latest:
        saved = json.loads((OUT_DIR / f"{prefix}{latest}.json").read_text(encoding="utf-8"))
        if "finished" not in saved and "abandoned" not in saved:
            if any(saved.get(key) != log[key] for key in ("settings", "eval_path", "rows")):
                raise SystemExit(
                    f"{prefix}{latest} stopped early with different settings; "
                    "finish it with the same options first"
                )
            return f"{prefix}{latest}", saved
    return f"{prefix}{latest + 1}", log | {"git_commit": git_commit(), "started": now()}


def check_row(row, client, index, settings) -> dict:
    """Run the finder on one row, print the result and return it for saving."""
    print(f"\n=== {row['ID']}: {row[DESCRIPTION]}")
    tries = {"attempts": 0, "waits_429": 0, "waits_503": 0}

    def attempt():
        tries["attempts"] += 1
        try:
            return find_candidates(row[DESCRIPTION], client=client, index=index, settings=settings)
        except errors.APIError as e:
            if e.code in (429, 503):
                tries[f"waits_{e.code}"] += 1
            raise

    result, meta = with_backoff(attempt, settings)
    codes = [candidate.code for candidate in result.candidates]
    found = row["Gold primary"] in codes
    print(f"Gold primary: {row['Gold primary']}")
    print(f"Candidates ({len(codes)}): {', '.join(codes) or 'none'}")
    print(f"Gold primary in candidates: {found}")
    print(
        f"Meta: calls={meta.calls}, requests={meta.requests}, searches={meta.searches}, "
        f"retried={meta.retried}, dropped={meta.dropped}, attempts={tries['attempts']}"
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
        "title_first": settings.title_first,
        "all_words": settings.all_words,
        **tries,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check the finder's recall on the holdout.")
    parser.add_argument("--title-first", choices=["on", "off"], required=True)
    parser.add_argument("--all-words", choices=["on", "off"], default="off")
    parser.add_argument("--rows", type=int, default=20, help="rows to use (default: 20)")
    args = parser.parse_args(argv)

    settings = Settings(title_first=args.title_first == "on", all_words=args.all_words == "on")
    log = {"settings": settings.as_dict(), "eval_path": str(EVAL_PATH), "rows": args.rows}
    name, log = pick_run(run_prefix(args.title_first, args.all_words), log)
    log_path, rows_path = OUT_DIR / f"{name}.json", OUT_DIR / f"{name}.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"Run: {name}")

    rows = load_eval_set(EVAL_PATH).head(args.rows)
    index = SsicIndex(load_ssic(settings.ssic_path))
    todo = rows[~rows["ID"].isin(read_rows(rows_path)["ID"])]

    with make_client() as client:
        for _, row in todo.iterrows():
            try:
                saved = check_row(row, client, index, settings)
            except RuntimeError as e:  # quota exhausted or too many retries
                print(f"{e}\nStopped early. Run the same command again to continue {name}.")
                return
            append_row(rows_path, saved)

    log["finished"] = now()
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    done = read_rows(rows_path)
    found = done["gold_found"].sum()
    mean, most = round(done["n_candidates"].mean(), 2), done["n_candidates"].max()
    add_all_words_column(OUT_DIR / SUMMARY)
    append_row(
        OUT_DIR / SUMMARY,
        {
            "finished": log["finished"],
            "run": name,
            "title_first": settings.title_first,
            "all_words": settings.all_words,
            "run_number": int(name.rsplit("run", 1)[1]),
            "model_id": settings.model_id,
            "found": found,
            "rows": len(done),
            "recall": round(found / len(done), 3),
            "mean_candidates": mean,
            "max_candidates": most,
            "mean_requests": round(done["requests"].mean(), 2),
            "mean_attempts": round(done["attempts"].mean(), 2),
            "hit_limit": done["hit_limit"].sum(),
        },
    )
    print(f"\nRecall: {found}/{len(done)}, candidates per row: mean {mean}, max {most}")
    summary = pd.read_csv(OUT_DIR / SUMMARY)
    for (title_first, all_words), runs in summary.groupby(["title_first", "all_words"]):
        print(
            f"title_first {'on' if title_first else 'off'}, "
            f"all_words {'on' if all_words else 'off'}: mean recall "
            f"{runs['recall'].mean():.3f} over {len(runs)} run{'s' if len(runs) > 1 else ''}"
        )


if __name__ == "__main__":
    main()
