import contextlib

import pandas as pd
import pytest
import try_finder

from ssic_agent.finder import FinderMeta
from ssic_agent.llm import QuotaExhausted
from ssic_agent.schemas import Candidate, FinderResult

ROWS = [
    ("1", "trade fairs", "82304", None),
    ("2", "spinach farm", "01111", "46900"),
    ("3", "clothes shop", "47719", None),
]
FOUND = {"trade fairs": ["82304"], "spinach farm": ["46900", "47719", "62011"], "clothes shop": []}


@pytest.fixture
def run(monkeypatch, tmp_path, ssic_table):
    """Run the script with a fake finder; returns the descriptions it was given."""
    columns = ["ID", "Business Activity Description", "Gold primary", "Gold secondary"]
    pd.DataFrame(ROWS, columns=columns).to_excel(tmp_path / "set.xlsx", index=False)
    monkeypatch.setattr(try_finder, "EVAL_PATH", tmp_path / "set.xlsx")
    monkeypatch.setattr(try_finder, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(try_finder, "load_ssic", lambda path: ssic_table)
    monkeypatch.setattr(try_finder, "make_client", contextlib.nullcontext)

    def _run(*args, answers=FOUND):
        seen = []

        def fake_finder(description, **kwargs):
            seen.append(description)
            if isinstance(answers[description], Exception):
                raise answers[description]
            candidates = [Candidate(code=c, title="x") for c in answers[description]]
            return FinderResult(keywords=["k"], candidates=candidates), FinderMeta(requests=4)

        monkeypatch.setattr(try_finder, "find_candidates", fake_finder)
        try_finder.main(list(args))
        return seen

    return _run


def read(tmp_path, name):
    return pd.read_csv(tmp_path / "out" / name, dtype=str, keep_default_na=False)


def test_rows_are_saved_with_their_candidates(run, tmp_path):
    run("--label", "a")

    rows = read(tmp_path, "a.csv")
    assert rows["ID"].tolist() == ["1", "2", "3"]
    assert rows["Gold primary"].tolist() == ["82304", "01111", "47719"]
    assert rows["candidates"].tolist() == ["82304", "46900;47719;62011", ""]
    assert rows["n_candidates"].tolist() == ["1", "3", "0"]
    assert rows["gold_found"].tolist() == ["True", "False", "False"]


def test_summary_tracks_recall_next_to_candidates_per_row(run, tmp_path, capsys):
    run("--label", "a")
    run("--label", "b", "--rows", "2")

    summary = read(tmp_path, "summary.csv")
    assert summary["label"].tolist() == ["a", "b"]
    assert summary["found"].tolist() == ["1", "1"]
    assert summary["rows"].tolist() == ["3", "2"]
    assert summary["recall"].tolist() == ["0.333", "0.5"]
    assert summary["mean_candidates"].tolist() == ["1.33", "2.0"]
    assert summary["max_candidates"].tolist() == ["3", "3"]
    assert summary["mean_requests"].tolist() == ["4.0", "4.0"]
    assert "Recall: 1/2, candidates per row: mean 2.0, max 3" in capsys.readouterr().out


def test_stopped_run_continues_where_it_left_off(run, tmp_path):
    run("--label", "a", answers=FOUND | {"spinach farm": QuotaExhausted("later")})
    assert not (tmp_path / "out" / "summary.csv").exists()

    seen = run("--label", "a")

    assert seen == ["spinach farm", "clothes shop"]
    assert read(tmp_path, "summary.csv")["rows"].tolist() == ["3"]


def test_finished_label_is_not_reused(run):
    run("--label", "a")

    with pytest.raises(SystemExit, match="already finished"):
        run("--label", "a")
