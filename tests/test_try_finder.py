import contextlib
import json

import pandas as pd
import pytest
import try_finder
from google.genai import errors

from ssic_agent import llm
from ssic_agent.finder import FinderMeta
from ssic_agent.llm import QuotaExhausted
from ssic_agent.schemas import Candidate, FinderResult

ROWS = [
    ("1", "trade fairs", "82304", None),
    ("2", "spinach farm", "01111", "46900"),
    ("3", "clothes shop", "47719", None),
]
FOUND = {"trade fairs": ["82304"], "spinach farm": ["46900", "47719", "62011"], "clothes shop": []}
BUSY = errors.APIError(503, {"error": {"message": "busy"}})


@pytest.fixture
def run(monkeypatch, tmp_path, ssic_table):
    """Run the script with a fake finder; returns the settings it was given, per row."""
    columns = ["ID", "Business Activity Description", "Gold primary", "Gold secondary"]
    pd.DataFrame(ROWS, columns=columns).to_excel(tmp_path / "set.xlsx", index=False)
    monkeypatch.setattr(try_finder, "EVAL_PATH", tmp_path / "set.xlsx")
    monkeypatch.setattr(try_finder, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(try_finder, "load_ssic", lambda path: ssic_table)
    monkeypatch.setattr(try_finder, "make_client", contextlib.nullcontext)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)

    def _run(*args, answers=FOUND):
        seen = {}
        failures = {k: list(v) for k, v in answers.items() if isinstance(v, tuple)}

        def fake_finder(description, *, settings, **kwargs):
            seen[description] = settings
            if failures.get(description):
                raise failures[description].pop(0)
            if isinstance(answers[description], Exception):
                raise answers[description]
            codes = answers[description] if description not in failures else ["82304"]
            candidates = [Candidate(code=c, title="x") for c in codes]
            return FinderResult(keywords=["k"], candidates=candidates), FinderMeta(requests=4)

        monkeypatch.setattr(try_finder, "find_candidates", fake_finder)
        try_finder.main(["--rows", "3", *args])
        return seen

    return _run


def out(tmp_path, name):
    return tmp_path / "out" / name


def read(tmp_path, name):
    return pd.read_csv(out(tmp_path, name), dtype=str, keep_default_na=False)


def log(tmp_path, name):
    return json.loads(out(tmp_path, name).read_text(encoding="utf-8"))


def test_rows_are_saved_with_their_candidates(run, tmp_path):
    run("--title-first", "off")

    rows = read(tmp_path, "finder_recall_title_first_off_run1.csv")
    assert rows["ID"].tolist() == ["1", "2", "3"]
    assert rows["Gold primary"].tolist() == ["82304", "01111", "47719"]
    assert rows["candidates"].tolist() == ["82304", "46900;47719;62011", ""]
    assert rows["n_candidates"].tolist() == ["1", "3", "0"]
    assert rows["gold_found"].tolist() == ["True", "False", "False"]
    assert rows["title_first"].tolist() == ["False"] * 3
    assert rows["all_words"].tolist() == ["False"] * 3
    assert rows["attempts"].tolist() == ["1"] * 3


@pytest.mark.parametrize(("flag", "value"), [("on", True), ("off", False)])
def test_title_first_reaches_the_finder_and_the_run_log(run, tmp_path, flag, value):
    seen = run("--title-first", flag)

    assert {settings.title_first for settings in seen.values()} == {value}
    saved = log(tmp_path, f"finder_recall_title_first_{flag}_run1.json")
    assert saved["settings"]["title_first"] is value
    assert saved["rows"] == 3
    assert saved["started"] and saved["finished"]


@pytest.mark.parametrize(
    ("flag", "value", "name"),
    [
        ("on", True, "finder_recall_title_first_off_all_words_on_run1"),
        ("off", False, "finder_recall_title_first_off_run1"),
    ],
)
def test_all_words_reaches_the_finder_the_file_name_and_the_run_log(
    run, tmp_path, flag, value, name
):
    seen = run("--title-first", "off", "--all-words", flag)

    assert {settings.all_words for settings in seen.values()} == {value}
    assert log(tmp_path, f"{name}.json")["settings"]["all_words"] is value
    assert read(tmp_path, f"{name}.csv")["all_words"].tolist() == [str(value)] * 3


def test_each_finished_run_gets_the_next_number_per_setting(run, tmp_path):
    run("--title-first", "off")
    run("--title-first", "off")
    run("--title-first", "on")
    run("--title-first", "off", "--all-words", "on")

    names = sorted(path.name for path in (tmp_path / "out").glob("*.json"))
    assert names == [
        "finder_recall_title_first_off_all_words_on_run1.json",
        "finder_recall_title_first_off_run1.json",
        "finder_recall_title_first_off_run2.json",
        "finder_recall_title_first_on_run1.json",
    ]


def test_abandoned_run_is_skipped_for_the_next_number(run, tmp_path):
    run("--title-first", "on", answers=FOUND | {"spinach farm": QuotaExhausted("later")})
    path = out(tmp_path, "finder_recall_title_first_on_run1.json")
    path.write_text(json.dumps(log(tmp_path, path.name) | {"abandoned": "2026-12-29"}))

    seen = run("--title-first", "on")

    assert list(seen) == ["trade fairs", "spinach farm", "clothes shop"]
    assert read(tmp_path, "finder_recall_title_first_on_run2.csv")["ID"].tolist() == ["1", "2", "3"]
    assert read(tmp_path, "finder_recall_title_first_on_run1.csv")["ID"].tolist() == ["1"]
    assert "finished" not in log(tmp_path, path.name)


def test_stopped_run_continues_under_the_same_number(run, tmp_path):
    run("--title-first", "on", answers=FOUND | {"spinach farm": QuotaExhausted("later")})
    assert "finished" not in log(tmp_path, "finder_recall_title_first_on_run1.json")

    seen = run("--title-first", "on")

    assert list(seen) == ["spinach farm", "clothes shop"]
    assert read(tmp_path, "finder_recall_title_first_on_run1.csv")["ID"].tolist() == ["1", "2", "3"]
    assert not out(tmp_path, "finder_recall_title_first_on_run2.json").exists()


def test_attempts_count_the_restarts_after_a_503(run, tmp_path):
    run("--title-first", "off", answers=FOUND | {"trade fairs": (BUSY,)})

    rows = read(tmp_path, "finder_recall_title_first_off_run1.csv")
    assert rows[["attempts", "waits_429", "waits_503"]].values.tolist()[0] == ["2", "0", "1"]
    assert rows["attempts"].tolist()[1:] == ["1", "1"]


def test_summary_has_one_line_per_finished_run(run, tmp_path, capsys):
    run("--title-first", "off")
    run("--title-first", "on", answers=FOUND | {"spinach farm": ["01111"]})

    summary = read(tmp_path, "summary_title_first.csv")
    assert summary["run"].tolist() == [
        "finder_recall_title_first_off_run1",
        "finder_recall_title_first_on_run1",
    ]
    assert summary["title_first"].tolist() == ["False", "True"]
    assert summary["all_words"].tolist() == ["False", "False"]
    assert summary["run_number"].tolist() == ["1", "1"]
    assert summary["found"].tolist() == ["1", "2"]
    assert summary["recall"].tolist() == ["0.333", "0.667"]
    assert summary["mean_candidates"].tolist() == ["1.33", "0.67"]
    assert summary["mean_attempts"].tolist() == ["1.0", "1.0"]
    printed = capsys.readouterr().out
    assert "Recall: 2/3, candidates per row: mean 0.67, max 1" in printed
    assert "title_first off, all_words off: mean recall 0.333 over 1 run" in printed
    assert "title_first on, all_words off: mean recall 0.667 over 1 run" in printed


def test_old_summary_gets_all_words_false(run, tmp_path, capsys):
    header = (
        "finished,run,title_first,run_number,model_id,found,rows,recall,"
        "mean_candidates,max_candidates,mean_requests,mean_attempts,hit_limit"
    )
    old = f"{header}\nx,finder_recall_title_first_off_run1,False,1,m,2,3,0.667,1,1,4,1,0\n"
    (tmp_path / "out").mkdir()
    out(tmp_path, "summary_title_first.csv").write_text(old)

    run("--title-first", "off", "--all-words", "on")

    summary = read(tmp_path, "summary_title_first.csv")
    assert summary.columns.tolist()[:4] == ["finished", "run", "title_first", "all_words"]
    assert summary["all_words"].tolist() == ["False", "True"]
    assert summary["run"].tolist()[1] == "finder_recall_title_first_off_all_words_on_run1"
    assert "title_first off, all_words on: mean recall" in capsys.readouterr().out


def test_unfinished_run_with_other_settings_is_refused(run, tmp_path):
    run("--title-first", "off", answers=FOUND | {"spinach farm": QuotaExhausted("later")})

    with pytest.raises(SystemExit, match="different settings"):
        try_finder.main(["--title-first", "off", "--rows", "2"])
