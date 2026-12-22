"""Eval metrics.

Each df has one row per description: the saved result plus the columns
"Gold primary" and "Gold secondary". Missing and invalid answers count as wrong.
"""

import math
from collections.abc import Sequence

import pandas as pd
from scipy.stats import binomtest


def primary_correct(df: pd.DataFrame) -> pd.Series:
    """Return True for each row whose primary is the gold primary."""
    return df["primary"].notna() & (df["primary"] == df["Gold primary"])


def primary_accuracy(df: pd.DataFrame) -> float:
    return float(primary_correct(df).mean())


def either_match(df: pd.DataFrame) -> float:
    """Return the share of rows whose primary is the gold primary or secondary."""
    is_secondary = df["primary"].notna() & (df["primary"] == df["Gold secondary"])
    return float((primary_correct(df) | is_secondary).mean())


def valid_rate(df: pd.DataFrame) -> float:
    return float((df["status"] == "ok").mean())


def candidate_recall(df: pd.DataFrame) -> dict[str, float]:
    """Return how often the finder's candidates include the gold codes.

    "primary" is the upper limit on primary accuracy. "secondary" and "both"
    cover only the rows with a gold secondary. If no row has candidates, as in
    the baseline, every value is nan.
    """
    if df["candidates"].isna().all():
        return {"primary": math.nan, "secondary": math.nan, "both": math.nan}
    found = df["candidates"].fillna("").str.split(";")
    has_primary = pd.Series(
        [gold in codes for gold, codes in zip(df["Gold primary"], found, strict=True)], index=df.index
    )
    has_secondary = pd.Series(
        [gold in codes for gold, codes in zip(df["Gold secondary"], found, strict=True)], index=df.index
    )
    with_secondary = df["Gold secondary"].notna()
    return {
        "primary": float(has_primary.mean()),
        "secondary": float(has_secondary[with_secondary].mean()),
        "both": float((has_primary & has_secondary)[with_secondary].mean()),
    }


def mean_seconds(df: pd.DataFrame) -> float:
    return float(df["seconds"].mean())


def mean_tokens(df: pd.DataFrame) -> float:
    """Return the mean tokens per row. Too low for tool calls: see llm.token_count."""
    return float((df["tokens_finder"] + df["tokens_ranker"]).mean())


def mean_tokens_full(df: pd.DataFrame) -> float:
    """Return the mean tokens per row over every request, or nan if any row lacks it."""
    if "tokens_full" not in df.columns:
        return math.nan  # a run saved before this was recorded
    return float(df["tokens_full"].mean(skipna=False))


def mean_calls(df: pd.DataFrame) -> dict[str, float]:
    """Return the mean and max per row, for our calls and for real API requests."""
    return {
        "mean_calls": float(df["calls_total"].mean()),
        "max_calls": int(df["calls_total"].max()),
        "mean_requests": float(df["requests_total"].mean()),
        "max_requests": int(df["requests_total"].max()),
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson confidence interval for k right out of n (95% by default)."""
    p = k / n
    centre = p + z**2 / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    scale = 1 + z**2 / n
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, float]:
    """Compare two runs on the same rows, in the same order (exact McNemar test)."""
    pairs = list(zip(correct_a, correct_b, strict=True))
    only_a = sum(bool(a and not b) for a, b in pairs)
    only_b = sum(bool(b and not a) for a, b in pairs)
    differ = only_a + only_b
    p_value = float(binomtest(only_a, differ, 0.5).pvalue) if differ else 1.0
    return {"only_a": only_a, "only_b": only_b, "p_value": p_value}


def summarise(df: pd.DataFrame) -> dict[str, float]:
    """Return every metric for one run."""
    low, high = wilson_ci(int(primary_correct(df).sum()), len(df))
    recall = candidate_recall(df)
    return {
        "n": len(df),
        "primary_accuracy": primary_accuracy(df),
        "ci_low": low,
        "ci_high": high,
        "either_match": either_match(df),
        "valid_rate": valid_rate(df),
        "recall_primary": recall["primary"],
        "recall_secondary": recall["secondary"],
        "recall_both": recall["both"],
        "mean_seconds": mean_seconds(df),
        "mean_tokens": mean_tokens(df),
        "mean_tokens_full": mean_tokens_full(df),
        **mean_calls(df),
    }
