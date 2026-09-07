import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from src.portfolio.risk_overlay import (
    apply_stop_loss_overlay,
    apply_ma_crossover_overlay,
    apply_entry_filter_overlay,
    apply_risk_overlay,
    resample_daily_results,
    _monthly_to_daily,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _weights(dates, tickers, val=0.5):
    return pd.DataFrame(val, index=dates, columns=tickers)


def _prices(dates, values_by_ticker):
    return pd.DataFrame(values_by_ticker, index=dates)


BDAYS_20 = pd.bdate_range("2020-01-01", periods=20)
BDAYS_300 = pd.bdate_range("2020-01-01", periods=300)


# ---------------------------------------------------------------------------
# Stop-loss overlay
# ---------------------------------------------------------------------------

class TestStopLossOverlay:

    def test_stop_fires_on_threshold_breach(self):
        dates = BDAYS_20
        weights = _weights(dates, ["A", "B"], val=0.5)
        # A drops 16% on day 10; B is flat
        prices = _prices(dates, {
            "A": [100.0] * 10 + [84.0] * 10,
            "B": [100.0] * 20,
        })

        result = apply_stop_loss_overlay(weights, prices, threshold_pct=0.10, exit_pct=1.0)

        assert result["A"].iloc[9] == pytest.approx(0.5)   # day 9: still held
        assert result["A"].iloc[10] == pytest.approx(0.0)  # day 10: stopped
        assert result["A"].iloc[19] == pytest.approx(0.0)  # stays stopped
        assert result["B"].eq(0.5).all()                   # B unaffected

    def test_no_trigger_below_threshold(self):
        dates = BDAYS_20
        weights = _weights(dates, ["A"], val=1.0)
        prices = _prices(dates, {"A": [100.0] * 10 + [95.0] * 10})  # only 5% drop

        result = apply_stop_loss_overlay(weights, prices, threshold_pct=0.10, exit_pct=1.0)

        assert result["A"].eq(1.0).all()

    def test_partial_exit(self):
        dates = BDAYS_20
        weights = _weights(dates, ["A"], val=0.5)
        prices = _prices(dates, {"A": [100.0] * 10 + [84.0] * 10})

        result = apply_stop_loss_overlay(weights, prices, threshold_pct=0.10, exit_pct=0.5)

        assert result["A"].iloc[9] == pytest.approx(0.5)
        assert result["A"].iloc[10] == pytest.approx(0.25)   # half exit
        assert result["A"].iloc[19] == pytest.approx(0.25)   # stays at reduced size

    def test_rebalance_resets_stop(self):
        """Weight change (rebalance) clears the stopped flag and resets entry price."""
        dates = BDAYS_20
        # Weight changes at day 10 (simulates a rebalance)
        weights = pd.DataFrame(
            {"A": [0.5] * 10 + [0.6] * 10},
            index=dates,
        )
        # A drops 16% before day 10, then trades flat after the rebalance
        prices = _prices(dates, {
            "A": [100, 100, 100, 100, 100, 84, 84, 84, 84, 84,
                  90, 90, 90, 90, 90, 90, 90, 90, 90, 90],
        })

        result = apply_stop_loss_overlay(weights, prices, threshold_pct=0.10, exit_pct=1.0)

        assert result["A"].iloc[5] == pytest.approx(0.0)   # stop fired
        # After rebalance on day 10, entry price resets → no stop, full weight restored
        assert result["A"].iloc[10] == pytest.approx(0.6)
        assert result["A"].iloc[19] == pytest.approx(0.6)

    def test_capital_goes_to_cash_not_redistributed(self):
        """Total portfolio weight drops when a position is stopped — not renormalised."""
        dates = BDAYS_20
        weights = pd.DataFrame(
            {"A": [0.5] * 20, "B": [0.5] * 20},
            index=dates,
        )
        prices = _prices(dates, {
            "A": [100.0] * 10 + [84.0] * 10,  # A drops 16%
            "B": [100.0] * 20,
        })

        result = apply_stop_loss_overlay(weights, prices, threshold_pct=0.10, exit_pct=1.0)

        assert result["A"].iloc[10] == pytest.approx(0.0)
        assert result["B"].iloc[10] == pytest.approx(0.5)   # B unchanged
        assert result.iloc[10].sum() == pytest.approx(0.5)  # total < 1.0 (cash gap)

    def test_stop_not_held_position(self):
        """Positions with zero weight should not accumulate state."""
        dates = BDAYS_20
        weights = pd.DataFrame(
            {"A": [0.0] * 20, "B": [0.5] * 20},
            index=dates,
        )
        prices = _prices(dates, {
            "A": [100.0] * 10 + [60.0] * 10,
            "B": [100.0] * 20,
        })

        result = apply_stop_loss_overlay(weights, prices, threshold_pct=0.10, exit_pct=1.0)

        assert result["A"].eq(0.0).all()
        assert result["B"].eq(0.5).all()


# ---------------------------------------------------------------------------
# MA crossover overlay
# ---------------------------------------------------------------------------

class TestMACrossoverOverlay:

    def _make_trend_reversal_prices(self, n=300, ticker="A"):
        """Rising then falling price that guarantees a death cross with short=20, long=50."""
        rise = np.linspace(100, 150, n // 2)
        fall = np.linspace(150, 70, n - n // 2)
        return np.concatenate([rise, fall])

    def test_per_stock_death_cross_zeros_position(self):
        dates = BDAYS_300
        prices_a = self._make_trend_reversal_prices(300)
        weights = pd.DataFrame({"A": [0.5] * 300, "B": [0.5] * 300}, index=dates)
        prices = _prices(dates, {"A": prices_a, "B": np.full(300, 100.0)})

        result = apply_ma_crossover_overlay(
            weights, prices, short_window=20, long_window=50, exit_pct=1.0
        )

        # Find the first death cross day
        short_ma = prices["A"].rolling(20).mean()
        long_ma = prices["A"].rolling(50).mean()
        cross_mask = (short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))
        first_cross = cross_mask[cross_mask].index[0]
        cross_pos = dates.get_loc(first_cross)

        assert result["A"].iloc[cross_pos - 1] == pytest.approx(0.5)  # before cross
        assert result["A"].iloc[cross_pos] == pytest.approx(0.0)       # on cross day
        assert result["A"].iloc[cross_pos + 1] == pytest.approx(0.0)  # stays zero
        assert result["B"].eq(0.5).all()                               # B unaffected

    def test_index_death_cross_zeros_all_positions(self):
        dates = BDAYS_300
        # Stock prices are flat; only the index has a death cross
        weights = pd.DataFrame({"A": [0.5] * 300, "B": [0.5] * 300}, index=dates)
        prices = _prices(dates, {"A": np.full(300, 100.0), "B": np.full(300, 100.0)})
        index_prices = pd.Series(self._make_trend_reversal_prices(300), index=dates)

        result = apply_ma_crossover_overlay(
            weights, prices,
            short_window=20, long_window=50, exit_pct=1.0,
            use_index=True, index_prices=index_prices,
        )

        short_ma = index_prices.rolling(20).mean()
        long_ma = index_prices.rolling(50).mean()
        cross_mask = (short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))
        first_cross = cross_mask[cross_mask].index[0]
        cross_pos = dates.get_loc(first_cross)

        # Both positions zeroed from cross day onward
        assert result["A"].iloc[cross_pos] == pytest.approx(0.0)
        assert result["B"].iloc[cross_pos] == pytest.approx(0.0)
        assert result.iloc[cross_pos].sum() == pytest.approx(0.0)

    def test_no_cross_no_change(self):
        """Monotonically rising price never triggers a death cross."""
        dates = BDAYS_300
        rising = np.linspace(100, 200, 300)
        weights = pd.DataFrame({"A": [1.0] * 300}, index=dates)
        prices = _prices(dates, {"A": rising})

        result = apply_ma_crossover_overlay(
            weights, prices, short_window=20, long_window=50, exit_pct=1.0
        )

        assert result["A"].eq(1.0).all()

    def test_ma_partial_exit(self):
        dates = BDAYS_300
        prices_a = self._make_trend_reversal_prices(300)
        weights = pd.DataFrame({"A": [0.8] * 300}, index=dates)
        prices = _prices(dates, {"A": prices_a})

        result = apply_ma_crossover_overlay(
            weights, prices, short_window=20, long_window=50, exit_pct=0.5
        )

        short_ma = prices["A"].rolling(20).mean()
        long_ma = prices["A"].rolling(50).mean()
        cross_mask = (short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))
        cross_pos = dates.get_loc(cross_mask[cross_mask].index[0])

        assert result["A"].iloc[cross_pos] == pytest.approx(0.4)  # 0.8 * 0.5

    def test_rebalance_resets_ma_stop(self):
        dates = BDAYS_300
        prices_a = self._make_trend_reversal_prices(300)
        short_ma = pd.Series(prices_a).rolling(20).mean()
        long_ma = pd.Series(prices_a).rolling(50).mean()
        cross_mask = (short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))
        cross_pos = int(cross_mask[cross_mask].index[0])

        # Weights change (rebalance) 5 days after the cross
        rebalance_pos = cross_pos + 5
        weights_arr = np.full(300, 0.5)
        weights_arr[rebalance_pos:] = 0.6  # weight change signals rebalance
        weights = pd.DataFrame({"A": weights_arr}, index=dates)
        prices = _prices(dates, {"A": prices_a})

        result = apply_ma_crossover_overlay(
            weights, prices, short_window=20, long_window=50, exit_pct=1.0
        )

        assert result["A"].iloc[cross_pos] == pytest.approx(0.0)       # stopped
        assert result["A"].iloc[rebalance_pos] == pytest.approx(0.6)   # reset by rebalance

    def test_use_index_requires_index_prices(self):
        dates = BDAYS_300
        weights = pd.DataFrame({"A": [0.5] * 300}, index=dates)
        prices = _prices(dates, {"A": np.full(300, 100.0)})

        with pytest.raises(ValueError, match="index_prices"):
            apply_ma_crossover_overlay(
                weights, prices, short_window=20, long_window=50,
                exit_pct=1.0, use_index=True, index_prices=None,
            )


# ---------------------------------------------------------------------------
# Entry filter overlay
# ---------------------------------------------------------------------------

class TestEntryFilterOverlay:
    """
    MA condition checked at rebalance dates only.  No mid-period selling.
    short_window=5, long_window=10 keeps data requirements small.
    """

    SHORT = 5
    LONG = 10

    def _make_prices_bullish_then_bearish(self, n=300):
        """Rising then falling — bullish MA at start, bearish after the peak."""
        rise = np.linspace(100, 200, n // 2)
        fall = np.linspace(200, 50, n - n // 2)
        return np.concatenate([rise, fall])

    def _first_bearish_day(self, prices_arr):
        s = pd.Series(prices_arr)
        short_ma = s.rolling(self.SHORT).mean()
        long_ma = s.rolling(self.LONG).mean()
        bearish = short_ma < long_ma
        return int(bearish[bearish].index[0])

    def test_filter_excludes_stock_at_bearish_rebalance(self):
        dates = BDAYS_300
        prices_arr = self._make_prices_bullish_then_bearish(300)
        bearish_day = self._first_bearish_day(prices_arr)

        # Two rebalances: day 0 (bullish) and bearish_day (bearish)
        rebalance_mask = pd.Series(False, index=dates)
        rebalance_mask.iloc[0] = True
        rebalance_mask.iloc[bearish_day] = True

        weights = pd.DataFrame({"A": [0.5] * 300, "B": [0.5] * 300}, index=dates)
        prices = pd.DataFrame(
            {"A": prices_arr, "B": np.full(300, 100.0)},
            index=dates,
        )

        result = apply_entry_filter_overlay(
            weights, prices,
            short_window=self.SHORT, long_window=self.LONG,
            rebalance_mask=rebalance_mask,
        )

        # Before bearish rebalance: A is included
        assert result["A"].iloc[bearish_day - 1] == pytest.approx(0.5)
        # On and after bearish rebalance: A is excluded
        assert result["A"].iloc[bearish_day] == pytest.approx(0.0)
        assert result["A"].iloc[bearish_day + 5] == pytest.approx(0.0)
        # B (flat, always bullish) is unaffected
        assert result["B"].eq(0.5).all()

    def test_filter_persists_until_next_rebalance(self):
        """MA recovery between rebalances does not re-open the filtered position."""
        dates = BDAYS_300
        prices_arr = self._make_prices_bullish_then_bearish(300)
        bearish_day = self._first_bearish_day(prices_arr)

        rebalance_mask = pd.Series(False, index=dates)
        rebalance_mask.iloc[0] = True
        rebalance_mask.iloc[bearish_day] = True

        weights = pd.DataFrame({"A": [0.5] * 300}, index=dates)
        prices = pd.DataFrame({"A": prices_arr}, index=dates)

        result = apply_entry_filter_overlay(
            weights, prices,
            short_window=self.SHORT, long_window=self.LONG,
            rebalance_mask=rebalance_mask,
        )

        # No third rebalance, so A stays at 0 for rest of series
        assert result["A"].iloc[bearish_day:].eq(0.0).all()

    def test_filter_resets_at_bullish_rebalance(self):
        """Stock re-enters portfolio when MA is bullish at next rebalance."""
        dates = BDAYS_300
        prices_arr = self._make_prices_bullish_then_bearish(300)
        bearish_day = self._first_bearish_day(prices_arr)

        # Third rebalance well after the trough, where MA is still bearish.
        # Instead use prices that recover: force bullish at a third rebalance
        # by using a simple rising series for the whole period and picking
        # rebalances manually.
        rising = np.linspace(100, 200, 300)
        rebalance_mask = pd.Series(False, index=dates)
        rebalance_mask.iloc[0] = True      # day 0: MA not computable → bullish
        # To get a bearish rebalance, inject a drop before one rebalance date.
        # Simpler: construct prices so day 50 rebalance is bearish, day 100 is bullish.
        bear_prices = np.concatenate([
            np.linspace(100, 200, 50),   # rising to day 50
            np.linspace(200, 80, 50),    # falling to day 100
            np.linspace(80, 200, 200),   # rising again
        ])
        rebalance_mask = pd.Series(False, index=dates)
        rebalance_mask.iloc[0] = True
        rebalance_mask.iloc[50] = True   # MA condition TBD
        rebalance_mask.iloc[100] = True  # MA condition TBD

        weights = pd.DataFrame({"A": [0.5] * 300}, index=dates)
        prices = pd.DataFrame({"A": bear_prices}, index=dates)

        s = pd.Series(bear_prices)
        sma = s.rolling(self.SHORT).mean()
        lma = s.rolling(self.LONG).mean()

        result = apply_entry_filter_overlay(
            weights, prices,
            short_window=self.SHORT, long_window=self.LONG,
            rebalance_mask=rebalance_mask,
        )

        # Verify the overlay agrees with manual MA checks at each rebalance
        for rb_idx in [50, 100]:
            expected_filtered = (
                not np.isnan(sma.iloc[rb_idx])
                and not np.isnan(lma.iloc[rb_idx])
                and sma.iloc[rb_idx] < lma.iloc[rb_idx]
            )
            after = rb_idx + 1
            if expected_filtered:
                assert result["A"].iloc[after] == pytest.approx(0.0)
            else:
                assert result["A"].iloc[after] == pytest.approx(0.5)

    def test_nan_ma_allows_entry(self):
        """If there isn't enough history to compute the MA, the filter does not block entry."""
        dates = BDAYS_300
        rising = np.linspace(100, 200, 300)

        # First rebalance at day 3 — not enough history for long_window=10
        rebalance_mask = pd.Series(False, index=dates)
        rebalance_mask.iloc[0] = True
        rebalance_mask.iloc[3] = True

        weights = pd.DataFrame({"A": [0.5] * 300}, index=dates)
        prices = pd.DataFrame({"A": rising}, index=dates)

        result = apply_entry_filter_overlay(
            weights, prices,
            short_window=self.SHORT, long_window=self.LONG,
            rebalance_mask=rebalance_mask,
        )

        # Position should not be blocked when MAs are NaN
        assert result["A"].iloc[3] == pytest.approx(0.5)

    def test_index_mode_filters_all_stocks(self):
        dates = BDAYS_300
        index_prices_arr = self._make_prices_bullish_then_bearish(300)
        bearish_day = self._first_bearish_day(index_prices_arr)

        rebalance_mask = pd.Series(False, index=dates)
        rebalance_mask.iloc[0] = True
        rebalance_mask.iloc[bearish_day] = True

        weights = pd.DataFrame({"A": [0.5] * 300, "B": [0.5] * 300}, index=dates)
        prices = pd.DataFrame(
            {"A": np.full(300, 100.0), "B": np.full(300, 100.0)},
            index=dates,
        )
        index_prices = pd.Series(index_prices_arr, index=dates)

        result = apply_entry_filter_overlay(
            weights, prices,
            short_window=self.SHORT, long_window=self.LONG,
            use_index=True, index_prices=index_prices,
            rebalance_mask=rebalance_mask,
        )

        assert result["A"].iloc[bearish_day] == pytest.approx(0.0)
        assert result["B"].iloc[bearish_day] == pytest.approx(0.0)
        assert result.iloc[bearish_day].sum() == pytest.approx(0.0)

    def test_index_mode_requires_index_prices(self):
        dates = BDAYS_300
        weights = pd.DataFrame({"A": [0.5] * 300}, index=dates)
        prices = pd.DataFrame({"A": np.full(300, 100.0)}, index=dates)

        with pytest.raises(ValueError, match="index_prices"):
            apply_entry_filter_overlay(
                weights, prices,
                short_window=self.SHORT, long_window=self.LONG,
                use_index=True, index_prices=None,
            )

    def test_capital_goes_to_cash(self):
        """Filtered weight goes to cash — other positions are not renormalised."""
        dates = BDAYS_300
        prices_arr = self._make_prices_bullish_then_bearish(300)
        bearish_day = self._first_bearish_day(prices_arr)

        rebalance_mask = pd.Series(False, index=dates)
        rebalance_mask.iloc[0] = True
        rebalance_mask.iloc[bearish_day] = True

        weights = pd.DataFrame({"A": [0.5] * 300, "B": [0.5] * 300}, index=dates)
        prices = pd.DataFrame(
            {"A": prices_arr, "B": np.full(300, 100.0)},
            index=dates,
        )

        result = apply_entry_filter_overlay(
            weights, prices,
            short_window=self.SHORT, long_window=self.LONG,
            rebalance_mask=rebalance_mask,
        )

        # A is filtered; B unchanged; total weight < 1
        assert result["A"].iloc[bearish_day] == pytest.approx(0.0)
        assert result["B"].iloc[bearish_day] == pytest.approx(0.5)
        assert result.iloc[bearish_day].sum() == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class TestApplyRiskOverlay:

    def test_no_triggers_returns_input_weights(self):
        """When no overlay fires, apply_risk_overlay returns the input weights unchanged."""
        daily_dates = pd.bdate_range("2020-01-01", "2020-06-30")
        weights_daily = pd.DataFrame(
            {"A": [0.5] * len(daily_dates), "B": [0.5] * len(daily_dates)},
            index=daily_dates,
        )
        prices_daily = pd.DataFrame(
            {"A": [100.0] * len(daily_dates), "B": [100.0] * len(daily_dates)},
            index=daily_dates,
        )

        # 50% threshold — flat prices never trigger stop
        overlay_cfg = {"stop_loss": {"enabled": True, "threshold_pct": 0.50, "exit_pct": 1.0}}
        result = apply_risk_overlay(weights_daily, prices_daily, overlay_cfg)

        pd.testing.assert_frame_equal(result, weights_daily)

    def test_disabled_overlay_is_a_no_op(self):
        daily_dates = pd.bdate_range("2020-01-01", "2020-03-31")
        weights_daily = pd.DataFrame({"A": [1.0] * len(daily_dates)}, index=daily_dates)
        prices_daily = pd.DataFrame({"A": [100.0] * len(daily_dates)}, index=daily_dates)

        overlay_cfg = {
            "stop_loss": {"enabled": False, "threshold_pct": 0.05, "exit_pct": 1.0},
            "ma_crossover": {"enabled": False, "short_window": 5, "long_window": 20, "exit_pct": 1.0},
        }
        result = apply_risk_overlay(weights_daily, prices_daily, overlay_cfg)
        pd.testing.assert_frame_equal(result, weights_daily)


# ---------------------------------------------------------------------------
# Resampler
# ---------------------------------------------------------------------------

class TestResampleDailyResults:

    def test_monthly_compound_is_correct(self):
        dates = pd.date_range("2020-01-02", periods=22, freq="B")
        daily_ret = pd.Series(0.001, index=dates)  # 0.1% per day
        daily_ret_net = daily_ret * 0.99            # slightly less after costs
        costs = daily_ret_net - daily_ret

        results_daily = pd.DataFrame({
            "portfolio_returns": daily_ret,
            "portfolio_returns_net": daily_ret_net,
            "costs": costs,
            "cumulative_net": (1 + daily_ret_net).cumprod(),
            "turnover": pd.Series(0.01, index=dates),
        })

        resampled = resample_daily_results(results_daily, freq="M")

        # Only January is complete; the partial February bucket is dropped
        assert len(resampled) == 1
        assert resampled.index[-1] == pd.Timestamp("2020-01-31")
        # Monthly net return > 0
        assert (resampled["portfolio_returns_net"] > 0).all()
        # Gross > net (costs are negative drag)
        assert (resampled["portfolio_returns"] >= resampled["portfolio_returns_net"]).all()

    def test_drops_in_progress_final_month(self):
        # Two full months plus four days of March
        dates = pd.bdate_range("2020-01-01", "2020-03-04")
        daily_ret = pd.Series(0.001, index=dates)
        results_daily = pd.DataFrame({
            "portfolio_returns": daily_ret,
            "portfolio_returns_net": daily_ret,
            "costs": pd.Series(0.0, index=dates),
            "cumulative_net": (1 + daily_ret).cumprod(),
            "turnover": pd.Series(0.0, index=dates),
        })

        resampled = resample_daily_results(results_daily, freq="M")

        assert resampled.index[-1] == pd.Timestamp("2020-02-29"), (
            "a four-day March must not be reported as a full month"
        )

    def test_keeps_final_month_when_complete(self):
        dates = pd.bdate_range("2020-01-01", "2020-02-28")
        daily_ret = pd.Series(0.001, index=dates)
        results_daily = pd.DataFrame({
            "portfolio_returns": daily_ret,
            "portfolio_returns_net": daily_ret,
            "costs": pd.Series(0.0, index=dates),
            "cumulative_net": (1 + daily_ret).cumprod(),
            "turnover": pd.Series(0.0, index=dates),
        })

        resampled = resample_daily_results(results_daily, freq="M")

        assert resampled.index[-1] == pd.Timestamp("2020-02-29")
