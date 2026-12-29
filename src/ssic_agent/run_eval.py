"""The eval command: run an agent on a labelled set, or compare two runs.

ssic-eval --set data/holdout_20_new.xlsx --agent baseline
ssic-eval --set data/holdout_20_new.xlsx --agent two_step
ssic-eval --set data/holdout_20_new.xlsx --agent two_step --all-words on --out results/my_run
ssic-eval --compare results/run_a results/run_b
"""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd
from google import genai

from ssic_agent import metrics
from ssic_agent.baseline import classify_baseline
from ssic_agent.config import Settings
from ssic_agent.data import SsicIndex, load_ssic
from ssic_agent.llm import make_client
from ssic_agent.pipeline import classify
from ssic_agent.schemas import Classification

AGENTS = {"baseline": classify_baseline, "two_step": classify}

DESCRIPTION = "Business Activity Description"
GOLD = ["Gold primary", "Gold secondary"]
RESULTS_FILE = "results.csv"
LOG_FILE = "run.json"
TEXT_COLUMNS = ["ID", "primary", "secondary", "candidates", "keywords", "reason"]


def load_eval_set(path) -> pd.DataFrame:
    """Read a labelled set, with codes as text, and check that it is usable."""
    eval_set = pd.read_excel(path, dtype=str)
    missing = [c for c in ["ID", DESCRIPTION, *GOLD] if c not in eval_set.columns]
    if missing:
        raise ValueError(f"{path} is missing these columns: {', '.join(missing)}")
    if eval_set["ID"].isna().any() or eval_set["ID"].duplicated().any():
        raise ValueError(f"{path} has blank or repeated values in ID")
    if eval_set[DESCRIPTION].isna().any():
        raise ValueError(f"{path} has blank values in {DESCRIPTION}")
    for column in GOLD:
        eval_set[column] = eval_set[column].str.strip()
        is_code = eval_set[column].str.fullmatch(r"[0-9]{5}", na=False)
        if column == "Gold secondary":
            is_code |= eval_set[column].isna()
        if not is_code.all():
            raise ValueError(f"{path} has values in {column} that are not 5 digits")
    return eval_set


def run(
    eval_path, agent: str, settings: Settings, out_dir, *, client: genai.Client, index: SsicIndex
) -> None:
    """Classify every row not done yet, saving each one as it finishes."""
    eval_set = load_eval_set(eval_path)
    out_dir = Path(out_dir)
    _start_or_resume(out_dir, eval_path, agent, settings)

    done = set(_read_results(out_dir)["ID"])
    todo = eval_set[~eval_set["ID"].isin(done)]
    print(f"{agent}: {len(done)} done, {len(todo)} to go")
    if not todo.empty:
        _check_columns(out_dir)

    for _, row in todo.iterrows():
        try:
            result = AGENTS[agent](
                row[DESCRIPTION], client=client, index=index, settings=settings
            )
        except RuntimeError as e:  # quota exhausted or too many retries
            print(e)
            break  # finished rows are already saved
        _save_row(out_dir, row["ID"], result)


def _start_or_resume(out_dir: Path, eval_path, agent: str, settings: Settings) -> None:
    """Log what this run is, or check that the run being resumed is the same one."""
    log = {
        "agent": agent,
        "eval_path": Path(eval_path).as_posix(),
        "settings": settings.as_dict(),
    }
    log_path = out_dir / LOG_FILE
    if log_path.exists():
        saved = _read_log(out_dir)
        changed = [key for key in log if saved[key] != log[key]]
        if changed:
            raise ValueError(
                f"{out_dir} holds a run with a different {' and '.join(changed)}; "
                "use another --out folder"
            )
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    log["started"] = datetime.now().astimezone().isoformat(timespec="seconds")
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")


def _check_columns(out_dir: Path) -> None:
    """Refuse to add rows to a results file saved in an older format."""
    path = out_dir / RESULTS_FILE
    if not path.exists():
        return
    expected = ["ID", *Classification.model_fields, *Classification.model_computed_fields]
    if list(pd.read_csv(path, nrows=0).columns) != expected:
        raise ValueError(f"{path} has different columns from new rows; use another --out folder")


def _save_row(out_dir: Path, row_id: str, result: Classification) -> None:
    fields = result.model_dump()
    fields["candidates"] = ";".join(result.candidates)
    fields["keywords"] = ";".join(result.keywords)
    path = out_dir / RESULTS_FILE
    pd.DataFrame([{"ID": row_id, **fields}]).to_csv(
        path, mode="a", header=not path.exists(), index=False, encoding="utf-8"
    )


def _read_log(out_dir) -> dict:
    return json.loads((Path(out_dir) / LOG_FILE).read_text(encoding="utf-8"))


def _read_results(out_dir) -> pd.DataFrame:
    path = Path(out_dir) / RESULTS_FILE
    if not path.exists():
        return pd.DataFrame(columns=["ID"])
    return pd.read_csv(path, dtype=dict.fromkeys(TEXT_COLUMNS, str))


def load_results(out_dir) -> pd.DataFrame:
    """Return the finished rows of a run, with their gold labels."""
    eval_set = load_eval_set(_read_log(out_dir)["eval_path"])
    return eval_set[["ID", *GOLD]].merge(_read_results(out_dir), on="ID", validate="1:1")


def report(out_dir) -> None:
    """Print the metrics for one run."""
    total = len(load_eval_set(_read_log(out_dir)["eval_path"]))
    results = load_results(out_dir)
    note = "" if len(results) == total else " (INCOMPLETE: run the same command again to continue)"
    print(f"\n=== {out_dir} ===")
    print(f"Rows: {len(results)} of {total}{note}")
    if results.empty:
        return

    s = metrics.summarise(results)
    print(
        f"Primary accuracy: {s['primary_accuracy']:.1%} "
        f"(95% CI {s['ci_low']:.1%} to {s['ci_high']:.1%})"
    )
    print(f"Primary or secondary: {s['either_match']:.1%}")
    print(f"Valid rate: {s['valid_rate']:.1%}")
    if math.isnan(s["recall_primary"]):
        print("Candidate recall: not applicable (no candidate lists)")
    else:
        print(
            f"Candidate recall: primary {s['recall_primary']:.1%}, "
            f"secondary {s['recall_secondary']:.1%}, both {s['recall_both']:.1%}"
        )
    print(f"Seconds per row: {s['mean_seconds']:.2f}")
    full = s["mean_tokens_full"]
    print(f"Tokens per row, every request: {'not recorded' if math.isnan(full) else f'{full:.0f}'}")
    print(f"Tokens per row, last request of each call: {s['mean_tokens']:.0f}")
    print(f"Calls per row: mean {s['mean_calls']:.2f}, max {s['max_calls']}")
    print(f"API requests per row: mean {s['mean_requests']:.2f}, max {s['max_requests']}")


def compare(run_a, run_b) -> None:
    """Print a McNemar test on the rows that both runs finished."""
    if _read_log(run_a)["eval_path"] != _read_log(run_b)["eval_path"]:
        raise ValueError(f"{run_a} and {run_b} used different eval sets")
    a = load_results(run_a).set_index("ID")
    b = load_results(run_b).set_index("ID")
    shared = a.index.intersection(b.index)
    print(f"\nA = {run_a}\nB = {run_b}")
    print(f"Rows in both runs: {len(shared)}")
    if shared.empty:
        return

    a, b = a.loc[shared], b.loc[shared]
    test = metrics.mcnemar(metrics.primary_correct(a), metrics.primary_correct(b))
    print(
        f"Primary accuracy: A {metrics.primary_accuracy(a):.1%}, "
        f"B {metrics.primary_accuracy(b):.1%}"
    )
    print(f"Only A right: {test['only_a']}, only B right: {test['only_b']}")
    print(f"McNemar exact test: p = {test['p_value']:.3f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ssic-eval", description="Evaluate an SSIC agent.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--set", metavar="XLSX", help="labelled set to run the agent on")
    action.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), help="two run folders")
    parser.add_argument("--agent", choices=sorted(AGENTS), help="needed with --set")
    parser.add_argument("--no-retry", action="store_true", help="don't retry invalid answers")
    parser.add_argument(
        "--all-words", choices=["on", "off"], default="off", help="search setting (default: off)"
    )
    parser.add_argument(
        "--title-first", choices=["on", "off"], default="off", help="search setting (default: off)"
    )
    parser.add_argument("--out", help="run folder (default: results/<set>_<agent>)")
    args = parser.parse_args(argv)

    if args.compare:
        compare(*args.compare)
        return
    if not args.agent:
        parser.error("--set needs --agent")

    settings = Settings(
        use_retry=not args.no_retry,
        all_words=args.all_words == "on",
        title_first=args.title_first == "on",
    )
    out_dir = args.out or Path("results") / f"{Path(args.set).stem}_{args.agent}"
    index = SsicIndex(load_ssic(settings.ssic_path))
    with make_client() as client:
        run(args.set, args.agent, settings, out_dir, client=client, index=index)
    report(out_dir)


if __name__ == "__main__":
    main()
