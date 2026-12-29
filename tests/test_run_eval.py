import json

import pandas as pd
import pytest
from conftest import FakeGemini, text_reply

from ssic_agent import run_eval
from ssic_agent.config import Settings
from ssic_agent.llm import QuotaExhausted
from ssic_agent.schemas import Classification

ROWS = [
    ("1", "trade fairs", "82304", None),
    ("2", "spinach farm", "01111", "46900"),
    ("3", "clothes shop", "47719", None),
]


def save_eval_set(path, rows=ROWS, columns=None):
    columns = columns or ["ID", "Business Activity Description", "Gold primary", "Gold secondary"]
    pd.DataFrame(rows, columns=columns).to_excel(path, index=False)
    return path


@pytest.fixture
def eval_path(tmp_path):
    return save_eval_set(tmp_path / "set.xlsx")


class FakeAgent:
    """Answers from a dict, raising any answer that is an exception."""

    def __init__(self, answers):
        self.answers = answers
        self.seen = []

    def __call__(self, description, *, client, index, settings):
        self.seen.append(description)
        answer = self.answers[description]
        if isinstance(answer, Exception):
            raise answer
        return Classification(
            status="ok" if answer else "invalid",
            primary=answer,
            seconds=1.0,
            tokens_finder=10,
            tokens_full=50,
            calls_finder=1,
            requests_total=2,
            searches=2,
            keywords=["fair", "trade"],
        )


ALL_RIGHT = {"trade fairs": "82304", "spinach farm": "01111", "clothes shop": "47719"}


@pytest.fixture
def run(monkeypatch, eval_path, tmp_path):
    """Run the eval with a fake agent; returns the agent."""

    def _run(answers, out="out", settings=None, path=eval_path):
        agent = FakeAgent(answers)
        monkeypatch.setitem(run_eval.AGENTS, "baseline", agent)
        run_eval.run(
            path, "baseline", settings or Settings(), tmp_path / out, client=None, index=None
        )
        return agent

    return _run


# --- load_eval_set ---


def test_load_eval_set_keeps_leading_zeros_and_blank_secondaries(eval_path):
    eval_set = run_eval.load_eval_set(eval_path)

    assert eval_set["Gold primary"].tolist() == ["82304", "01111", "47719"]
    assert eval_set["Gold secondary"].isna().tolist() == [True, False, True]


def test_load_eval_set_names_the_missing_columns(tmp_path):
    path = save_eval_set(
        tmp_path / "x.xlsx", [("1", "farm")], ["ID", "Business Activity Description"]
    )

    with pytest.raises(ValueError, match="Gold primary, Gold secondary"):
        run_eval.load_eval_set(path)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("1", "a", "82304", None), ("1", "b", "82304", None)], "ID"),
        ([("1", "a", "1111", None)], "Gold primary"),
        ([("1", "a", None, None)], "Gold primary"),
        ([("1", "a", "82304", "1111")], "Gold secondary"),
        ([("1", None, "82304", None)], "Description"),
    ],
)
def test_load_eval_set_rejects_bad_rows(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        run_eval.load_eval_set(save_eval_set(tmp_path / "x.xlsx", rows))


# --- run ---


def test_run_saves_every_row_with_its_gold_labels(run, tmp_path):
    run(ALL_RIGHT)

    results = run_eval.load_results(tmp_path / "out")
    assert results["ID"].tolist() == ["1", "2", "3"]
    assert results["primary"].tolist() == ["82304", "01111", "47719"]
    assert results["Gold primary"].tolist() == ["82304", "01111", "47719"]
    assert results["calls_total"].tolist() == [1, 1, 1]


def test_run_saves_the_keywords_as_text(run, tmp_path):
    run(ALL_RIGHT)

    results = run_eval.load_results(tmp_path / "out")
    assert results["keywords"].tolist() == ["fair;trade"] * 3


def test_run_resumes_without_repeating_rows(run, tmp_path):
    run(ALL_RIGHT | {"spinach farm": QuotaExhausted("come back later")})
    assert run_eval.load_results(tmp_path / "out")["ID"].tolist() == ["1"]

    agent = run(ALL_RIGHT)

    assert agent.seen == ["spinach farm", "clothes shop"]
    assert run_eval.load_results(tmp_path / "out")["ID"].tolist() == ["1", "2", "3"]


def test_run_does_not_hide_other_errors(run):
    with pytest.raises(KeyError):
        run({"trade fairs": "82304"})


def test_run_logs_its_settings(run, eval_path, tmp_path):
    run(ALL_RIGHT, settings=Settings(model_id="model-a"))

    log = json.loads((tmp_path / "out" / "run.json").read_text())
    assert log["agent"] == "baseline"
    assert log["eval_path"] == eval_path.as_posix()
    assert log["settings"]["model_id"] == "model-a"
    assert log["started"]


def test_run_refuses_to_resume_with_other_settings(run):
    run(ALL_RIGHT, settings=Settings(temperature=0.0))

    with pytest.raises(ValueError, match="settings"):
        run(ALL_RIGHT, settings=Settings(temperature=0.5))


# --- report ---


def test_report_prints_the_metrics(run, tmp_path, capsys):
    run(ALL_RIGHT | {"spinach farm": "46900", "clothes shop": None})
    capsys.readouterr()

    run_eval.report(tmp_path / "out")

    printed = capsys.readouterr().out
    assert "Rows: 3 of 3" in printed
    assert "INCOMPLETE" not in printed
    assert "Primary accuracy: 33.3% (95% CI 6.1% to 79.2%)" in printed
    assert "Primary or secondary: 66.7%" in printed
    assert "Valid rate: 66.7%" in printed
    assert "Candidate recall: not applicable" in printed
    assert "Tokens per row, every request: 50" in printed


def drop_tokens_full(out_dir):
    """Make a run look like one saved before tokens_full existed."""
    path = out_dir / "results.csv"
    pd.read_csv(path, dtype=str).drop(columns="tokens_full").to_csv(path, index=False)


def test_report_still_reads_runs_without_tokens_full(run, tmp_path, capsys):
    run(ALL_RIGHT)
    drop_tokens_full(tmp_path / "out")

    run_eval.report(tmp_path / "out")

    assert "Tokens per row, every request: not recorded" in capsys.readouterr().out


def test_run_refuses_to_resume_a_file_with_other_columns(run, tmp_path):
    run(ALL_RIGHT | {"clothes shop": QuotaExhausted("later")})
    drop_tokens_full(tmp_path / "out")

    with pytest.raises(ValueError, match="different columns"):
        run(ALL_RIGHT)


def test_report_says_when_a_run_is_incomplete(run, tmp_path, capsys):
    run(ALL_RIGHT | {"clothes shop": QuotaExhausted("later")})

    run_eval.report(tmp_path / "out")

    assert "Rows: 2 of 3 (INCOMPLETE" in capsys.readouterr().out


def test_report_without_any_finished_rows(run, tmp_path, capsys):
    run(ALL_RIGHT | {"trade fairs": QuotaExhausted("later")})

    run_eval.report(tmp_path / "out")

    assert "Rows: 0 of 3 (INCOMPLETE" in capsys.readouterr().out


# --- compare ---


def test_compare_pairs_the_rows_by_id(run, tmp_path, capsys):
    run(ALL_RIGHT | {"trade fairs": "46900"}, out="a")
    run(ALL_RIGHT | {"clothes shop": QuotaExhausted("later")}, out="b")
    capsys.readouterr()

    run_eval.compare(tmp_path / "a", tmp_path / "b")

    printed = capsys.readouterr().out
    assert "Rows in both runs: 2" in printed
    assert "Only A right: 0, only B right: 1" in printed
    assert "p = 1.000" in printed


def test_compare_rejects_runs_on_different_eval_sets(run, tmp_path):
    run(ALL_RIGHT, out="a")
    run(ALL_RIGHT, out="b", path=save_eval_set(tmp_path / "other.xlsx"))

    with pytest.raises(ValueError, match="different eval sets"):
        run_eval.compare(tmp_path / "a", tmp_path / "b")


# --- main ---


def test_main_compares_two_runs(run, tmp_path, capsys):
    run(ALL_RIGHT, out="a")
    run(ALL_RIGHT, out="b")

    run_eval.main(["--compare", str(tmp_path / "a"), str(tmp_path / "b")])

    assert "Rows in both runs: 3" in capsys.readouterr().out


def test_main_needs_an_agent_with_a_set(eval_path):
    with pytest.raises(SystemExit):
        run_eval.main(["--set", str(eval_path)])


def test_main_runs_the_real_baseline_and_reports(
    monkeypatch, tmp_path, ssic_table, eval_path, capsys
):
    gemini = FakeGemini([text_reply(f'{{"code": "{code}"}}') for code in ALL_RIGHT.values()])
    monkeypatch.setattr(run_eval, "make_client", lambda: gemini.client)
    monkeypatch.setattr(run_eval, "load_ssic", lambda path: ssic_table)

    run_eval.main(
        ["--set", str(eval_path), "--agent", "baseline", "--out", str(tmp_path / "out")]
    )

    assert "Primary accuracy: 100.0%" in capsys.readouterr().out


def test_main_can_turn_the_retry_off(monkeypatch, tmp_path, ssic_table, eval_path):
    gemini = FakeGemini([text_reply('{"code": "99999"}')] * 3)  # never a valid code
    monkeypatch.setattr(run_eval, "make_client", lambda: gemini.client)
    monkeypatch.setattr(run_eval, "load_ssic", lambda path: ssic_table)
    out = tmp_path / "out"

    run_eval.main(
        ["--set", str(eval_path), "--agent", "baseline", "--no-retry", "--out", str(out)]
    )

    assert gemini.requests == 3  # one per row
    settings = json.loads((out / "run.json").read_text())["settings"]
    assert settings["use_retry"] is False
    assert settings["use_rules"] is True
    assert settings["title_first"] is False
    assert settings["all_words"] is False
    assert settings["temperature"] == 0.0


def found(*codes):
    """A finder reply listing these codes as candidates."""
    candidates = [{"code": code, "title": "x"} for code in codes]
    return text_reply(json.dumps({"keywords": ["x"], "candidates": candidates}))


def ranked(primary):
    """A ranker reply choosing this primary code, with no secondary."""
    return text_reply(json.dumps({"primary": primary, "secondary": None, "reason": "best fit"}))


def test_main_runs_the_real_two_step_agent_and_reports(
    monkeypatch, tmp_path, ssic_table, eval_path, capsys
):
    replies = []
    for code in ALL_RIGHT.values():  # one finder reply, then one ranker reply, per row
        replies += [found(code, "70201"), ranked(code)]
    gemini = FakeGemini(replies)
    monkeypatch.setattr(run_eval, "make_client", lambda: gemini.client)
    monkeypatch.setattr(run_eval, "load_ssic", lambda path: ssic_table)
    out = tmp_path / "out"

    run_eval.main(["--set", str(eval_path), "--agent", "two_step", "--out", str(out)])

    assert "Primary accuracy: 100.0%" in capsys.readouterr().out
    assert gemini.requests == 6
    assert json.loads((out / "run.json").read_text())["agent"] == "two_step"


@pytest.mark.parametrize(
    ("flags", "all_words", "title_first"),
    [
        ([], False, False),
        (["--all-words", "off", "--title-first", "off"], False, False),
        (["--all-words", "on"], True, False),
        (["--title-first", "on"], False, True),
        (["--all-words", "on", "--title-first", "on"], True, True),
    ],
)
def test_search_flags_reach_the_agent_and_run_json(
    monkeypatch, tmp_path, ssic_table, eval_path, flags, all_words, title_first
):
    monkeypatch.setattr(run_eval, "make_client", lambda: FakeGemini([]).client)
    monkeypatch.setattr(run_eval, "load_ssic", lambda path: ssic_table)
    seen = []
    agent = FakeAgent(ALL_RIGHT)

    def recording_agent(description, *, settings, **kwargs):
        seen.append(settings)
        return agent(description, settings=settings, **kwargs)

    monkeypatch.setitem(run_eval.AGENTS, "two_step", recording_agent)
    out = tmp_path / "out"

    run_eval.main(["--set", str(eval_path), "--agent", "two_step", *flags, "--out", str(out)])

    settings = json.loads((out / "run.json").read_text())["settings"]
    assert settings["all_words"] is all_words
    assert settings["title_first"] is title_first
    assert {(s.all_words, s.title_first) for s in seen} == {(all_words, title_first)}


@pytest.mark.parametrize(
    "flags", [[], ["--no-retry"], ["--all-words", "on", "--title-first", "on"]]
)
def test_both_agents_log_the_same_settings(monkeypatch, tmp_path, ssic_table, eval_path, flags):
    monkeypatch.setattr(run_eval, "make_client", lambda: FakeGemini([]).client)
    monkeypatch.setattr(run_eval, "load_ssic", lambda path: ssic_table)
    logs = {}
    for agent in ["baseline", "two_step"]:
        monkeypatch.setitem(run_eval.AGENTS, agent, FakeAgent(ALL_RIGHT))
        out = tmp_path / agent
        run_eval.main(["--set", str(eval_path), "--agent", agent, *flags, "--out", str(out)])
        logs[agent] = json.loads((out / "run.json").read_text())

    assert logs["baseline"]["settings"] == logs["two_step"]["settings"]
    assert logs["baseline"]["agent"] == "baseline"
    assert logs["two_step"]["agent"] == "two_step"
