import pandas as pd
import numpy as np
import pytest

from src.backtest.engine import backtest_long_only, compute_drifted_weights


def _make_inputs(n_periods: int = 12, tickers=("A", "B")):
    idx = pd.date_range("2020-01-31", periods=n_periods, freq="ME")
    prices = pd.DataFrame(
        {t: np.linspace(100, 120, n_periods) for t in tickers},
        index=idx,
    )
    weights = pd.DataFrame(
        {t: 1.0 / len(tickers) for t in tickers},
        index=idx,
    )
    return prices, weights


def test_output_columns():
    prices, weights = _make_inputs()
    result = backtest_long_only(prices, weights)
    expected = {"portfolio_returns", "costs", "portfolio_returns_net", "cumulative_net", "turnover"}
    assert set(result.columns) == expected


def test_output_length():
    prices, weights = _make_inputs(n_periods=12)
    result = backtest_long_only(prices, weights)
    assert len(result) == 12


def test_lagged_weights_no_lookahead():
    """
    Core research integrity test: portfolio returns must use weights lagged by
    one period (weights.shift(1)), not contemporaneous weights.

    We verify this by constructing a case where contemporaneous and lagged weights
    produce different results, then asserting the output matches the lagged version.
    """
    idx = pd.date_range("2020-01-31", periods=4, freq="ME")
    prices = pd.DataFrame({"A": [100.0, 110.0, 100.0, 110.0]}, index=idx)
    # Weight flips each period — so contemporaneous vs lagged will differ
    weights = pd.DataFrame({"A": [1.0, 0.0, 1.0, 0.0]}, index=idx)

    result = backtest_long_only(prices, weights, commission_bps=0, slippage_bps=0)

    asset_returns = prices.pct_change()
    # Lagged: position set at end of T earns return at T+1
    expected_gross = (asset_returns * weights.shift(1)).sum(axis=1)

    assert np.allclose(result["portfolio_returns"], expected_gross, equal_nan=True)


def test_net_returns_lte_gross():
    prices, weights = _make_inputs()
    result = backtest_long_only(prices, weights, commission_bps=5, slippage_bps=5)
    # Net must be <= gross everywhere (costs are non-negative for positive turnover)
    assert (result["portfolio_returns_net"] <= result["portfolio_returns"] + 1e-12).all()


def test_zero_costs_gross_equals_net():
    prices, weights = _make_inputs()
    result = backtest_long_only(prices, weights, commission_bps=0, slippage_bps=0)
    assert np.allclose(result["portfolio_returns"], result["portfolio_returns_net"])


def test_cumulative_starts_near_one():
    prices, weights = _make_inputs()
    result = backtest_long_only(prices, weights)
    # First non-NaN cumulative value should be close to 1 + first net return
    first_valid = result["cumulative_net"].dropna().iloc[0]
    assert 0.5 < first_valid < 2.0


# ---------------------------------------------------------------------------
# Drift-aware weights
# ---------------------------------------------------------------------------

class TestDriftedWeights:

    def _daily_setup(self, n=20):
        dates = pd.bdate_range("2020-01-01", periods=n)
        prices = pd.DataFrame(
            {"A": [100.0] * n, "B": [100.0] * n},
            index=dates,
        )
        weights_ffilled = pd.DataFrame(
            {"A": [0.5] * n, "B": [0.5] * n},
            index=dates,
        )
        rebalance_mask = pd.Series(False, index=dates)
        rebalance_mask.iloc[0] = True
        return dates, prices, weights_ffilled, rebalance_mask

    def test_winner_drifts_larger(self):
        """A rising stock should grow to a larger portfolio weight between rebalances."""
        dates, prices, weights_ffilled, rebalance_mask = self._daily_setup(10)
        # A rises 10% over 9 days; B is flat
        prices["A"] = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 110.0]

        result = compute_drifted_weights(prices, weights_ffilled, rebalance_mask)

        assert result["A"].iloc[0] == pytest.approx(0.5)    # starts at target
        assert result["A"].iloc[-1] > 0.5                   # grown above target
        assert result["B"].iloc[-1] < 0.5                   # shrunk below target
        assert result.iloc[-1].sum() == pytest.approx(1.0, abs=1e-6)

    def test_rebalance_resets_to_target(self):
        """After drift, a rebalance date must reset weights back to target."""
        dates = pd.bdate_range("2020-01-01", periods=20)
        # A rises for 10 days, then rebalance on day 10 (target stays 0.5)
        prices_a = [100.0 + i for i in range(20)]
        prices = pd.DataFrame({"A": prices_a, "B": [100.0] * 20}, index=dates)
        weights_ffilled = pd.DataFrame({"A": [0.5] * 20, "B": [0.5] * 20}, index=dates)
        rebalance_mask = pd.Series(False, index=dates)
        rebalance_mask.iloc[0] = True
        rebalance_mask.iloc[10] = True

        result = compute_drifted_weights(prices, weights_ffilled, rebalance_mask)

        assert result["A"].iloc[9] > 0.5                          # drifted up before rebalance
        assert result["A"].iloc[10] == pytest.approx(0.5)         # reset to target at rebalance

    def test_flat_prices_no_drift(self):
        """With flat prices, drifted weights equal target weights."""
        dates, prices, weights_ffilled, rebalance_mask = self._daily_setup(10)

        result = compute_drifted_weights(prices, weights_ffilled, rebalance_mask)

        for t in range(len(dates)):
            assert result["A"].iloc[t] == pytest.approx(0.5, abs=1e-8)
            assert result["B"].iloc[t] == pytest.approx(0.5, abs=1e-8)

    def test_trade_dates_mask_zeroes_cost_between_rebalances(self):
        """With trade_dates_mask, turnover is zero on non-rebalance dates."""
        dates = pd.bdate_range("2020-01-01", periods=10)
        prices = pd.DataFrame(
            {"A": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
             "B": [100.0] * 10},
            index=dates,
        )
        # Weights change at day 5 (rebalance)
        weights = pd.DataFrame(
            {"A": [0.5] * 5 + [0.6] * 5, "B": [0.5] * 5 + [0.4] * 5},
            index=dates,
        )
        trade_mask = pd.Series(False, index=dates)
        trade_mask.iloc[0] = True
        trade_mask.iloc[5] = True

        result = backtest_long_only(prices, weights, commission_bps=10, slippage_bps=10,
                                    trade_dates_mask=trade_mask)

        # Between rebalances (days 1-4 and 6-9), turnover should be zero
        assert result["turnover"].iloc[1:5].sum() == pytest.approx(0.0)
        assert result["turnover"].iloc[6:].sum() == pytest.approx(0.0)
        # On rebalance day 5, turnover should be non-zero
        assert result["turnover"].iloc[5] > 0
