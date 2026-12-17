import numpy as np
import pandas as pd
import pytest

from src.analytics.holding_review import (
    REVIEW_COLUMNS, estimate_beta, holding_period_review, review_summary,
)

START = pd.Timestamp("2026-06-01")
END = pd.Timestamp("2026-08-31")   # a UK bank holiday, and a weekday in the index below


def _bench_returns(idx: pd.DatetimeIndex) -> pd.Series:
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(0.0005, 0.01, len(idx)), index=idx)


def _level(returns: pd.Series, base: float = 100.0) -> pd.Series:
    return base * (1 + returns).cumprod()


def _market() -> tuple[pd.DataFrame, pd.Series]:
    """
    Benchmark plus five stocks with known behaviour:
    HI  - daily returns exactly 1.5x the benchmark (beta 1.5)
    LO  - daily returns exactly 0.5x the benchmark (beta 0.5)
    P1, P2 - same sector as HI, flat before the period, +10% / +30% over it
    X   - another sector, flat
    """
    idx = pd.bdate_range("2025-06-02", "2026-09-30")
    rb = _bench_returns(idx)
    bench = _level(rb)

    in_period = (idx > START) & (idx <= END)
    n_in = in_period.sum()

    def ramp_in_period(total: float) -> pd.Series:
        r = pd.Series(0.0, index=idx)
        r[in_period] = (1 + total) ** (1 / n_in) - 1
        return _level(r)

    prices = pd.DataFrame({
        "HI.L": _level(1.5 * rb),
        "LO.L": _level(0.5 * rb),
        "P1.L": ramp_in_period(0.10),
        "P2.L": ramp_in_period(0.30),
        "X.L": pd.Series(100.0, index=idx),
    })
    return prices, bench


SECTORS = {"HI.L": "Tech", "LO.L": "Utilities", "P1.L": "Tech", "P2.L": "Tech", "X.L": "Utilities"}


def _review(**kw) -> pd.DataFrame:
    prices, bench = _market()
    args = dict(
        weights=pd.Series({"HI.L": 0.5, "LO.L": 0.5}),
        prices=prices, benchmark=bench, start=START, end=END, sectors=SECTORS,
    )
    args.update(kw)
    return holding_period_review(**args)


# ── estimate_beta ────────────────────────────────────────────────────────────

def test_beta_recovers_known_multiple():
    prices, bench = _market()
    assert estimate_beta(prices["HI.L"], bench, START) == pytest.approx(1.5, rel=1e-6)
    assert estimate_beta(prices["LO.L"], bench, START) == pytest.approx(0.5, rel=1e-6)


def test_beta_uses_no_data_after_start():
    """Rewriting everything after the start date must not change beta."""
    prices, bench = _market()
    altered = prices["HI.L"].copy()
    altered[altered.index > START] *= np.linspace(0.5, 3.0, (altered.index > START).sum())
    assert estimate_beta(altered, bench, START) == estimate_beta(prices["HI.L"], bench, START)


def test_beta_none_with_too_little_history():
    prices, bench = _market()
    short = prices["HI.L"].loc["2026-05-01":]
    assert estimate_beta(short, bench, START, min_obs=60) is None


def test_beta_aligns_on_common_dates():
    """A missing day in the stock must not pair returns from different days."""
    prices, bench = _market()
    gappy = prices["HI.L"].drop(prices.index[100:110])
    # The return spanning the gap is a compounded multi-day return, so the
    # 1.5x relationship holds only approximately for that one observation.
    assert estimate_beta(gappy, bench, START) == pytest.approx(1.5, rel=0.02)


# ── holding_period_review ────────────────────────────────────────────────────

def test_columns_and_one_row_per_holding():
    review = _review()
    assert list(review.columns) == REVIEW_COLUMNS
    assert sorted(review["ticker"]) == ["HI.L", "LO.L"]


def test_components_sum_to_return():
    review = _review()
    total = review["market_component"] + review["sector_component"] + review["specific_component"]
    np.testing.assert_allclose(total, review["return"])


def test_sector_peers_exclude_self():
    review = _review().set_index("ticker")
    # HI's Tech peers are P1 (+10%) and P2 (+30%): mean +20%.
    hi = review.loc["HI.L"]
    assert hi["sector_peers"] == 2
    assert hi["sector_component"] == pytest.approx(0.20 - hi["benchmark_return"])


def test_no_sector_leaves_sector_nan_and_specific_absorbs_it():
    review = _review(sectors={}).set_index("ticker")
    hi = review.loc["HI.L"]
    assert np.isnan(hi["sector_component"])
    assert hi["sector_peers"] == 0
    assert hi["specific_component"] == pytest.approx(hi["return"] - hi["market_component"])


def test_contributions_sum_to_portfolio_return():
    prices, _ = _market()
    review = _review(weights=pd.Series({"HI.L": 0.6, "P2.L": 0.4}))
    r_hi = prices.loc[END, "HI.L"] / prices.loc[START, "HI.L"] - 1
    expected = 0.6 * r_hi + 0.4 * 0.30
    assert review_summary(review)["portfolio_return"] == pytest.approx(expected)


def test_non_trading_start_resolves_to_prior_price():
    prices, _ = _market()
    saturday = pd.Timestamp("2026-05-30")
    review = _review(start=saturday).set_index("ticker")
    friday = pd.Timestamp("2026-05-29")
    expected = prices.loc[END, "HI.L"] / prices.loc[friday, "HI.L"] - 1
    assert review.loc["HI.L", "return"] == pytest.approx(expected)


def test_missing_prices_are_nan_not_zero():
    review = _review(weights=pd.Series({"HI.L": 0.5, "GONE.L": 0.5})).set_index("ticker")
    assert np.isnan(review.loc["GONE.L", "return"])
    assert np.isnan(review.loc["GONE.L", "contribution"])
    assert review_summary(review.reset_index())["n_missing"] == 1


def test_beta_falls_back_to_one_when_unestimable():
    prices, bench = _market()
    prices["NEW.L"] = np.nan
    prices.loc["2026-05-15":, "NEW.L"] = 100.0
    review = _review(prices=prices, weights=pd.Series({"NEW.L": 1.0})).iloc[0]
    assert review["beta"] == 1.0
    assert not review["beta_estimated"]


def test_max_drawdown_counts_a_fall_from_entry():
    """A stock that falls on day one must show that fall, not start its peak after it."""
    prices, _ = _market()
    path = prices["X.L"].copy()
    first_day = path.index[path.index > START][0]
    path[path.index >= first_day] = 80.0
    path[path.index > END - pd.Timedelta(days=10)] = 100.0
    prices["X.L"] = path
    review = _review(prices=prices, weights=pd.Series({"X.L": 1.0})).iloc[0]
    assert review["max_drawdown"] == pytest.approx(-0.20)
    assert review["return"] == pytest.approx(0.0)


def test_excess_vs_universe_uses_whole_universe():
    prices, bench = _market()
    review = _review(universe=["P1.L", "P2.L"]).set_index("ticker")
    assert review.loc["HI.L", "excess_vs_universe"] == pytest.approx(
        review.loc["HI.L", "return"] - 0.20
    )


def test_ranks_and_still_held():
    review = _review(
        entry_ranks=pd.Series({"HI.L": 3, "LO.L": 8}),
        exit_ranks=pd.Series({"HI.L": 1}),
        next_weights=pd.Series({"HI.L": 0.1, "LO.L": 0.0}),
    ).set_index("ticker")
    assert review.loc["HI.L", "rank_change"] == -2
    assert np.isnan(review.loc["LO.L", "exit_rank"])      # unranked, not ranked last
    assert bool(review.loc["HI.L", "still_held"]) is True
    assert bool(review.loc["LO.L", "still_held"]) is False


def test_zero_weights_ignored_and_sorted_by_contribution():
    review = _review(weights=pd.Series({"HI.L": 0.3, "P2.L": 0.7, "X.L": 0.0}))
    assert "X.L" not in review["ticker"].values
    assert review["contribution"].is_monotonic_decreasing


def test_rejects_bad_inputs():
    with pytest.raises(ValueError, match="after start"):
        _review(start=END, end=START)
    with pytest.raises(ValueError, match="Duplicate"):
        _review(weights=pd.Series([0.5, 0.5], index=["HI.L", "HI.L"]))


def test_empty_weights():
    review = _review(weights=pd.Series(dtype=float))
    assert review.empty and list(review.columns) == REVIEW_COLUMNS
    assert review_summary(review) == {"n_holdings": 0}


# ── review_summary ───────────────────────────────────────────────────────────

def test_summary_components_add_up_and_cash_drags_excess():
    review = _review(weights=pd.Series({"HI.L": 0.4, "LO.L": 0.4}))  # 20% cash
    s = review_summary(review)
    assert s["invested_weight"] == pytest.approx(0.8)
    assert s["market_contribution"] + s["sector_contribution"] + s["specific_contribution"] == pytest.approx(
        s["portfolio_return"]
    )
    assert s["excess_vs_benchmark"] == pytest.approx(s["portfolio_return"] - s["benchmark_return"])
    assert s["best"] in ("HI.L", "LO.L") and s["best"] != s["worst"]
