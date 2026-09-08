import numpy as np
import pandas as pd
import pytest

from src.analytics.rankings import (
    rank_history, rebalance_dates, cohort_at, cohort_rank_table, rank_change,
    top_n_at,
)


def _scores() -> pd.DataFrame:
    idx = pd.date_range("2024-01-31", periods=4, freq="ME")
    return pd.DataFrame(
        {
            "A": [3.0, 1.0, 1.0, 0.5],
            "B": [2.0, 2.0, 3.0, 0.1],
            "C": [1.0, 3.0, 2.0, np.nan],
        },
        index=idx,
    )


# ── rank_history ───────────────────────────────────────────────────────────

def test_rank_history_orders_highest_score_first():
    ranks = rank_history(_scores())
    first = ranks.iloc[0]
    assert first["A"] == 1 and first["B"] == 2 and first["C"] == 3


def test_rank_history_preserves_nan():
    ranks = rank_history(_scores())
    assert pd.isna(ranks.iloc[-1]["C"]), "a filtered ticker must have no rank"
    # The remaining two still rank 1 and 2 against each other
    assert ranks.iloc[-1]["A"] == 1 and ranks.iloc[-1]["B"] == 2


def test_rank_history_ties_share_lower_rank():
    idx = pd.date_range("2024-01-31", periods=1, freq="ME")
    scores = pd.DataFrame({"A": [1.0], "B": [1.0], "C": [0.0]}, index=idx)
    ranks = rank_history(scores)
    assert ranks.iloc[0]["A"] == 1 and ranks.iloc[0]["B"] == 1
    assert ranks.iloc[0]["C"] == 3


# ── rebalance_dates ────────────────────────────────────────────────────────

def _weights() -> pd.DataFrame:
    idx = pd.date_range("2024-01-31", periods=5, freq="ME")
    return pd.DataFrame(
        {
            "A": [0.5, 0.5, 0.0, 0.0, 0.0],
            "B": [0.5, 0.5, 0.5, 0.5, 0.5],
            "C": [0.0, 0.0, 0.5, 0.5, 0.5],
        },
        index=idx,
    )


def test_rebalance_dates_includes_first_invested_date():
    dates = rebalance_dates(_weights())
    assert dates[0] == pd.Timestamp("2024-01-31")


def test_rebalance_dates_finds_changes_only():
    dates = rebalance_dates(_weights())
    # Initial buy-in, then the switch from A to C in March. Feb/Apr/May unchanged.
    assert list(dates) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-03-31")]


def test_rebalance_dates_empty_when_never_invested():
    idx = pd.date_range("2024-01-31", periods=3, freq="ME")
    flat = pd.DataFrame({"A": [0.0, 0.0, 0.0]}, index=idx)
    assert len(rebalance_dates(flat)) == 0


# ── cohort_at ──────────────────────────────────────────────────────────────

def test_cohort_at_returns_held_tickers():
    assert cohort_at(_weights(), "2024-01-31") == ["A", "B"]
    assert cohort_at(_weights(), "2024-03-31") == ["B", "C"]


def test_cohort_at_falls_back_to_prior_date():
    # A date between rows resolves to the most recent prior row
    assert cohort_at(_weights(), "2024-03-15") == ["A", "B"]


def test_cohort_at_before_history_returns_empty():
    assert cohort_at(_weights(), "2020-01-01") == []


# ── top_n_at ───────────────────────────────────────────────────────────────

def test_top_n_at_returns_best_first():
    scores = _scores()
    assert top_n_at(scores, "2024-01-31", 3) == ["A", "B", "C"]
    assert top_n_at(scores, "2024-02-29", 3) == ["C", "B", "A"]


def test_top_n_at_truncates():
    assert top_n_at(_scores(), "2024-01-31", 2) == ["A", "B"]


def test_top_n_at_excludes_unscored():
    scores = _scores()
    # C has no score on the final date, so it must not appear at all
    assert top_n_at(scores, scores.index[-1], 5) == ["A", "B"]


def test_top_n_at_beyond_universe_returns_all_available():
    assert len(top_n_at(_scores(), "2024-01-31", 500)) == 3


def test_top_n_at_falls_back_to_prior_date():
    scores = _scores()
    assert top_n_at(scores, "2024-02-15", 3) == top_n_at(scores, "2024-01-31", 3)


def test_top_n_at_before_history_returns_empty():
    assert top_n_at(_scores(), "2020-01-01", 5) == []


def test_top_n_at_superset_of_portfolio():
    """Widening must preserve the top names, not reshuffle them."""
    scores = _scores()
    narrow = top_n_at(scores, "2024-01-31", 2)
    wide = top_n_at(scores, "2024-01-31", 3)
    assert wide[: len(narrow)] == narrow


# ── cohort_rank_table ──────────────────────────────────────────────────────

def test_cohort_rank_table_shape_and_order():
    scores = _scores()
    periods = list(scores.index[:2])
    table = cohort_rank_table(scores, ["C", "A"], periods)
    assert list(table.index) == ["C", "A"], "cohort order should be preserved"
    assert list(table.columns) == periods


def test_cohort_rank_table_values_are_ranks():
    scores = _scores()
    table = cohort_rank_table(scores, ["A", "B", "C"], [scores.index[0]])
    col = table.iloc[:, 0]
    assert col["A"] == 1 and col["B"] == 2 and col["C"] == 3


def test_cohort_rank_table_score_mode():
    scores = _scores()
    table = cohort_rank_table(scores, ["A"], [scores.index[0]], values="score")
    assert table.iloc[0, 0] == 3.0


def test_cohort_rank_table_missing_ticker_is_nan():
    scores = _scores()
    table = cohort_rank_table(scores, ["ZZZ"], [scores.index[0]])
    assert pd.isna(table.iloc[0, 0])


def test_cohort_rank_table_rejects_bad_values_arg():
    with pytest.raises(ValueError):
        cohort_rank_table(_scores(), ["A"], [_scores().index[0]], values="nonsense")


def test_cohort_rank_table_resolves_off_index_dates():
    scores = _scores()
    # 15 Feb resolves back to the 31 Jan observation, not forward to 29 Feb
    table = cohort_rank_table(scores, ["A"], [pd.Timestamp("2024-02-15")])
    assert table.iloc[0, 0] == rank_history(scores).iloc[0]["A"]


# ── rank_change ────────────────────────────────────────────────────────────

def test_rank_change_positive_when_improving():
    scores = _scores()
    # C goes from rank 3 (Jan) to rank 1 (Feb) — an improvement of 2
    table = cohort_rank_table(scores, ["C"], list(scores.index[:2]))
    assert rank_change(table)["C"] == 2


def test_rank_change_negative_when_deteriorating():
    scores = _scores()
    # A falls from rank 1 (Jan) to rank 3 (Feb)
    table = cohort_rank_table(scores, ["A"], list(scores.index[:2]))
    assert rank_change(table)["A"] == -2


def test_rank_change_nan_with_single_period():
    scores = _scores()
    table = cohort_rank_table(scores, ["A"], [scores.index[0]])
    assert pd.isna(rank_change(table)["A"])


def test_rank_change_nan_when_period_has_no_rank():
    scores = _scores()
    table = cohort_rank_table(scores, ["C"], list(scores.index[-2:]))
    assert pd.isna(rank_change(table)["C"]), "no rank in latest period → no measurable move"
