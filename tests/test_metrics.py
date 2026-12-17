import math

import pandas as pd
import pytest

from ssic_agent import metrics


@pytest.fixture
def results():
    """Four rows: primary right, secondary picked, plain wrong, invalid."""
    return pd.DataFrame(
        {
            "Gold primary": ["11111", "22222", "33333", "44444"],
            "Gold secondary": [None, "22229", "33339", None],
            "primary": ["11111", "22229", "99999", None],
            "status": ["ok", "ok", "ok", "invalid"],
            "candidates": ["11111;55555", "22222;22229", "33339", None],
            "seconds": [1.0, 2.0, 3.0, 6.0],
            "tokens_finder": [10, 20, 30, 40],
            "tokens_ranker": [0, 4, 4, 0],
            "tokens_full": [100, 200, 300, 400],
            "calls_total": [1, 2, 2, 3],  # e.g. ranker skipped, both agents, a retry
            "requests_total": [2, 4, 5, 9],
        }
    )


def test_primary_accuracy_counts_invalid_rows_as_wrong(results):
    assert metrics.primary_accuracy(results) == 0.25


def test_either_match_accepts_the_gold_secondary(results):
    assert metrics.either_match(results) == 0.5


def test_a_missing_answer_never_matches_a_missing_secondary(results):
    assert metrics.either_match(results.tail(1)) == 0


def test_valid_rate(results):
    assert metrics.valid_rate(results) == 0.75


def test_candidate_recall(results):
    recall = metrics.candidate_recall(results)

    assert recall["primary"] == 0.5  # rows 1 and 2; no candidates is a miss
    assert recall["secondary"] == 1.0  # only rows 2 and 3 have a gold secondary
    assert recall["both"] == 0.5


def test_candidate_recall_does_not_apply_without_candidate_lists(results):
    recall = metrics.candidate_recall(results.assign(candidates=None))

    assert all(math.isnan(value) for value in recall.values())


def test_means_per_row(results):
    assert metrics.mean_seconds(results) == 3.0
    assert metrics.mean_tokens(results) == 27.0
    assert metrics.mean_tokens_full(results) == 250.0


def test_mean_tokens_full_is_nan_for_runs_without_it(results):
    old_run = results.drop(columns="tokens_full")

    assert math.isnan(metrics.mean_tokens_full(old_run))


def test_mean_tokens_full_is_nan_if_any_row_is_blank(results):
    partly = results.assign(tokens_full=[100, None, 300, 400])

    assert math.isnan(metrics.mean_tokens_full(partly))


def test_mean_calls(results):
    assert metrics.mean_calls(results) == {
        "mean_calls": 2.0,
        "max_calls": 3,
        "mean_requests": 5.0,
        "max_requests": 9,
    }


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        (12, 21, 0.3655, 0.7553),  # README, step 1
        (13, 20, 0.4329, 0.8188),  # the holdout
        (0, 10, 0.0, 0.2775),
        (10, 10, 0.7225, 1.0),
    ],
)
def test_wilson_ci_matches_known_values(k, n, low, high):
    assert metrics.wilson_ci(k, n) == pytest.approx((low, high), abs=0.0001)

def test_wilson_matches_my_holdout_result():
    low, high = metrics.wilson_ci(13, 20)
    assert low == pytest.approx(0.433, abs=0.001)
    assert high == pytest.approx(0.819, abs=0.001)

def test_mcnemar_uses_only_the_rows_where_the_runs_differ():
    a = [True, True, True, True, False]
    b = [False, False, False, True, False]

    # 3 vs 0 gives p = 0.25, as in README step 5.
    assert metrics.mcnemar(a, b) == {"only_a": 3, "only_b": 0, "p_value": pytest.approx(0.25)}


def test_mcnemar_is_1_when_the_runs_agree():
    assert metrics.mcnemar([True, False], [True, False])["p_value"] == 1.0


def test_mcnemar_rejects_runs_of_different_length():
    with pytest.raises(ValueError):
        metrics.mcnemar([True], [True, False])


def test_summarise_brings_the_metrics_together(results):
    summary = metrics.summarise(results)

    assert summary["n"] == 4
    assert summary["primary_accuracy"] == 0.25
    assert (summary["ci_low"], summary["ci_high"]) == metrics.wilson_ci(1, 4)
    assert summary["either_match"] == 0.5
    assert summary["valid_rate"] == 0.75
    assert summary["recall_primary"] == 0.5
    assert summary["mean_tokens"] == 27.0
    assert summary["mean_tokens_full"] == 250.0
    assert summary["max_requests"] == 9
