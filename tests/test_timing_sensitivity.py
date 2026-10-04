import numpy as np
import pandas as pd
import pytest

from src.data.pricing import sample_on_day, resample_prices
from src.experiments.timing_sensitivity import timing_dispersion


def _daily(start="2026-01-01", periods=180) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=periods)
    return pd.DataFrame({"A": np.arange(len(idx), dtype=float)}, index=idx)


# ── sample_on_day ──────────────────────────────────────────────────────────

def test_samples_once_per_month():
    prices = _daily(periods=180)   # ~8.5 months of business days
    out = sample_on_day(prices, 15)
    assert out.index.is_monotonic_increasing
    assert len(out) == len(set(zip(out.index.year, out.index.month)))


def test_sampled_dates_land_on_the_requested_day():
    out = sample_on_day(_daily(periods=180), 15)
    assert set(out.index.day) == {15}


def test_weekend_target_resolves_backwards_to_a_real_price():
    """A target day falling on a weekend must take the prior session's price."""
    idx = pd.bdate_range("2026-02-02", "2026-04-30")
    prices = pd.DataFrame({"A": np.arange(len(idx), dtype=float)}, index=idx)
    out = sample_on_day(prices, 15)
    # 15 March 2026 is a Sunday; the value must equal Friday 13 March's
    friday = prices.loc[pd.Timestamp("2026-03-13"), "A"]
    assert out.loc[pd.Timestamp("2026-03-15"), "A"] == friday


def test_day_31_is_clamped_to_month_length():
    prices = _daily(start="2026-02-02", periods=60)
    out = sample_on_day(prices, 31)
    feb = [d for d in out.index if d.month == 2]
    assert feb and feb[0].day == 28, "February must clamp to the 28th in 2026"


def test_target_day_before_data_starts_is_omitted():
    """Data begins 20 March, so March's 1st cannot be sampled."""
    prices = _daily(start="2026-03-20", periods=10)
    out = sample_on_day(prices, 1)
    assert not any(d.month == 3 for d in out.index)


def test_no_months_fully_covered_returns_empty():
    prices = _daily(start="2026-03-20", periods=3)   # 20-24 March only
    assert sample_on_day(prices, 1).empty


def test_incomplete_trailing_month_is_omitted():
    """A month whose target day has not arrived must not be sampled."""
    idx = pd.bdate_range("2026-01-01", "2026-03-10")
    prices = pd.DataFrame({"A": np.arange(len(idx), dtype=float)}, index=idx)
    out = sample_on_day(prices, 25)
    assert out.index[-1].month == 2, "March's 25th has not happened yet"


def test_empty_input_returns_empty():
    assert sample_on_day(pd.DataFrame(), 15).empty


def test_different_days_give_different_grids():
    prices = _daily(periods=180)
    a = sample_on_day(prices, 7)
    b = sample_on_day(prices, 22)
    assert not a.index.equals(b.index)
    assert not np.allclose(a["A"].values[:3], b["A"].values[:3])


# ── resample_prices integration ────────────────────────────────────────────

def test_resample_prices_sample_day_routes_to_sample_on_day():
    prices = _daily(periods=180)
    direct = sample_on_day(prices, 15)
    via = resample_prices(prices, frequency="M", sample_day=15)
    pd.testing.assert_frame_equal(direct, via)


def test_resample_prices_without_sample_day_is_month_end():
    prices = _daily(periods=180)
    out = resample_prices(prices, frequency="M")
    assert out.index[0].is_month_end


# ── rebalancing on a non-month-end grid ────────────────────────────────────

def _mid_month_weights() -> pd.DataFrame:
    """Weights on a 15th-of-month grid, changing every month."""
    idx = pd.DatetimeIndex([pd.Timestamp(f"2026-{m:02d}-15") for m in range(1, 13)])
    return pd.DataFrame({"A": np.linspace(0, 1, len(idx)),
                         "B": np.linspace(1, 0, len(idx))}, index=idx)


def test_rebalance_weights_works_on_a_mid_month_grid():
    """
    Quarterly resampling returns month-end labels, which never appear in a
    mid-month signal index. Selecting positions keeps this correct.
    """
    from src.portfolio.construction import rebalance_weights
    out = rebalance_weights(_mid_month_weights(), rebalance="QE-AUG")
    assert not out.isna().all().all(), "a mid-month grid must not produce all-NaN weights"
    assert out.index.equals(_mid_month_weights().index)


def test_rebalance_weights_holds_constant_between_rebalances():
    from src.portfolio.construction import rebalance_weights
    out = rebalance_weights(_mid_month_weights(), rebalance="QE-AUG")
    changes = (out.diff().abs().sum(axis=1) > 1e-9).sum()
    assert 1 <= changes <= 5, f"quarterly cadence should change a few times, saw {changes}"


def test_rebalance_weights_month_end_behaviour_unchanged():
    """The fix must not alter results on the month-end grid used in production."""
    from src.portfolio.construction import rebalance_weights
    idx = pd.date_range("2026-01-31", periods=12, freq="ME")
    w = pd.DataFrame({"A": np.linspace(0, 1, 12), "B": np.linspace(1, 0, 12)}, index=idx)
    out = rebalance_weights(w, rebalance="QE-AUG")
    expected = w.resample("QE-AUG").last().reindex(idx).ffill()
    pd.testing.assert_frame_equal(out, expected)


def test_staggered_tranches_work_on_a_mid_month_grid():
    from src.portfolio.construction import staggered_rebalance_weights
    out = staggered_rebalance_weights(_mid_month_weights(), rebalance="QE-AUG", n_tranches=3)
    assert not out.isna().all().all()
    assert out.index.equals(_mid_month_weights().index)


# ── dispersion ─────────────────────────────────────────────────────────────

def test_dispersion_reports_spread():
    results = pd.DataFrame({
        "sample_day": [7, 15, 22],
        "anchor": ["QE-AUG"] * 3,
        "CAGR": [0.10, 0.14, 0.18],
        "Sharpe": [0.8, 1.0, 1.2],
    })
    disp = timing_dispersion(results, metrics=["CAGR", "Sharpe"]).set_index("metric")
    assert disp.loc["CAGR", "spread"] == pytest.approx(0.08)
    assert disp.loc["CAGR", "mean"] == pytest.approx(0.14)
    assert disp.loc["Sharpe", "spread"] == pytest.approx(0.4)


def test_dispersion_ignores_missing_metrics():
    results = pd.DataFrame({"CAGR": [0.1, np.nan, 0.2]})
    disp = timing_dispersion(results, metrics=["CAGR"]).set_index("metric")
    assert disp.loc["CAGR", "n"] == 2


def test_dispersion_handles_empty():
    assert timing_dispersion(pd.DataFrame()).empty
