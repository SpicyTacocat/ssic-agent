import pandas as pd
import pytest
import try_all_words
from test_tools import WORDS_INDEX


@pytest.fixture
def run_csv(tmp_path):
    """A made-up finder CSV: row 1 misses with all_words off, row 2 is skipped."""
    path = tmp_path / "finder_recall_title_first_off_run1.csv"
    pd.DataFrame(
        {
            "ID": ["1", "2"],
            "Gold primary": ["00011", "00012"],
            "keywords": ["wholesale construction materials;bricks;of", "alarm"],
            "title_first": [False, False],
        }
    ).to_csv(path, index=False)
    return path


def test_replay_ranks_the_gold_code_with_all_words_off_and_on(run_csv):
    rows = try_all_words.replay([run_csv], WORDS_INDEX, ids=["1"])

    assert rows["keyword"].tolist() == ["wholesale construction materials", "bricks", "of"]
    assert rows["rank_off"].tolist() == [None, 1, 1]
    assert rows["rank_on"].tolist() == [1, 1, None]  # "of" alone is never searched when on
    assert set(rows["run"]) == {"finder_recall_title_first_off_run1"}


def test_main_reports_and_saves(monkeypatch, tmp_path, run_csv, capsys):
    monkeypatch.setattr(try_all_words, "load_ssic", lambda path: WORDS_INDEX.table)
    out = tmp_path / "replay.csv"

    try_all_words.main(["--ids", "1", "--files", str(run_csv), "--out", str(out)])

    printed = capsys.readouterr().out
    assert "wholesale construction materials" in printed
    assert "gold in top 10 by any keyword: off 1/1, on 1/1" in printed
    assert pd.read_csv(out, dtype={"ID": str})["ID"].tolist() == ["1"] * 3
