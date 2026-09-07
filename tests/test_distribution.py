import numpy as np
import pandas as pd
import pytest

from src.analytics.distribution import (
    percentile_rank,
    rolling_window_returns,
    rolling_window_stat,
)


def _monthly_series(values):
    idx = pd.date_range("2020-01-31", periods=len(values), freq="ME")
    return pd.Series(values, index=idx, name="r")


class TestRollingWindowReturns:
    def test_constant_series_matches_closed_form(self):
        r = _monthly_series([0.01] * 24)
        out = rolling_window_returns(r, n_periods=3)
        expected = (1.01 ** 3) - 1
        assert np.allclose(out.values, expected)

    def test_length_equals_input_minus_window_plus_one(self):
        r = _monthly_series([0.01] * 10)
        out = rolling_window_returns(r, n_periods=4)
        assert len(out) == 10 - 4 + 1

    def test_returns_empty_when_series_too_short(self):
        r = _monthly_series([0.01] * 3)
        out = rolling_window_returns(r, n_periods=5)
        assert out.empty

    def test_invalid_n_raises(self):
        with pytest.raises(ValueError):
            rolling_window_returns(_monthly_series([0.01]), n_periods=0)


class TestRollingWindowStat:
    def test_vol_zero_on_constant_series(self):
        r = _monthly_series([0.01] * 24)
        out = rolling_window_stat(r, n_periods=6, stat="vol", freq="M")
        assert np.allclose(out.values, 0.0)

    def test_vol_annualised(self):
        # Alternating +1% / -1%: monthly std = 0.01, annualised = 0.01 * sqrt(12)
        r = _monthly_series([0.01, -0.01] * 12)
        out = rolling_window_stat(r, n_periods=12, stat="vol", freq="M")
        # Use ddof=1 like pandas .std default
        expected = pd.Series([0.01, -0.01] * 6).std() * np.sqrt(12)
        assert np.allclose(out.values, expected)

    def test_sharpe_zero_when_mean_zero(self):
        r = _monthly_series([0.01, -0.01] * 12)
        out = rolling_window_stat(r, n_periods=12, stat="sharpe", freq="M")
        assert np.allclose(out.values, 0.0, atol=1e-12)

    def test_unknown_stat_raises(self):
        r = _monthly_series([0.01] * 12)
        with pytest.raises(ValueError):
            rolling_window_stat(r, n_periods=6, stat="skew", freq="M")


class TestPercentileRank:
    def test_ascending_series(self):
        d = pd.Series(list(range(100)))  # 0..99
        # 50 <= {0..50} → 51 values
        assert percentile_rank(d, 50) == pytest.approx(0.51)

    def test_value_below_all(self):
        d = pd.Series([1.0, 2.0, 3.0])
        assert percentile_rank(d, 0.0) == 0.0

    def test_value_above_all(self):
        d = pd.Series([1.0, 2.0, 3.0])
        assert percentile_rank(d, 5.0) == 1.0

    def test_empty_distribution_returns_nan(self):
        assert np.isnan(percentile_rank(pd.Series(dtype=float), 0.5))

    def test_nan_value_returns_nan(self):
        assert np.isnan(percentile_rank(pd.Series([1.0, 2.0]), float("nan")))

    def test_ignores_nans_in_distribution(self):
        d = pd.Series([1.0, float("nan"), 2.0, 3.0])
        assert percentile_rank(d, 2.0) == pytest.approx(2 / 3)
