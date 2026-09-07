import pandas as pd
import numpy as np

from src.data.pricing import (
    resample_prices, clip_extreme_returns, missing_tickers, drop_incomplete_period,
)


def _daily_prices(n_days: int = 60, tickers=("A", "B")) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n_days, freq="D")
    data = {t: np.linspace(100, 110, n_days) for t in tickers}
    return pd.DataFrame(data, index=idx)


def test_resample_to_month_end():
    prices = _daily_prices(n_days=90)
    monthly = resample_prices(prices, frequency="M")
    # Each row should be the last trading day of the month
    assert len(monthly) < len(prices)
    assert monthly.index.freqstr in ("ME", "M")


def test_resample_preserves_tickers():
    prices = _daily_prices(tickers=("X", "Y", "Z"))
    monthly = resample_prices(prices, frequency="M")
    assert list(monthly.columns) == ["X", "Y", "Z"]


def test_resample_last_value():
    # Last day of Jan 2020 is 2020-01-31
    idx = pd.date_range("2020-01-01", "2020-01-31", freq="D")
    prices = pd.DataFrame({"A": range(len(idx))}, index=idx)
    monthly = resample_prices(prices, frequency="M")
    assert monthly["A"].iloc[0] == len(idx) - 1


def test_resample_quarterly():
    prices = _daily_prices(n_days=365)
    quarterly = resample_prices(prices, frequency="Q")
    assert len(quarterly) <= 4


def test_resample_drops_incomplete_trailing_period():
    # Data stops on 3 March: the in-progress month must not surface as a month-end
    idx = pd.date_range("2020-01-01", "2020-03-03", freq="D")
    prices = pd.DataFrame({"A": range(len(idx))}, index=idx)
    monthly = resample_prices(prices, frequency="M")
    assert monthly.index[-1] == pd.Timestamp("2020-02-29")


def test_resample_keeps_period_ending_on_weekend():
    # 31 May 2020 was a Sunday; the last trading day was Friday the 29th
    idx = pd.bdate_range("2020-04-01", "2020-05-29")
    prices = pd.DataFrame({"A": range(len(idx))}, index=idx)
    monthly = resample_prices(prices, frequency="M")
    assert monthly.index[-1] == pd.Timestamp("2020-05-31")


def test_drop_incomplete_period_removes_stub():
    resampled = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=pd.date_range("2020-01-31", periods=3, freq="ME"))
    # Data stops on 3 March, well before 31 March
    out = drop_incomplete_period(resampled, pd.Timestamp("2020-03-03"))
    assert out.index[-1] == pd.Timestamp("2020-02-29")


def test_drop_incomplete_period_keeps_complete_period():
    resampled = pd.DataFrame({"A": [1.0, 2.0]}, index=pd.date_range("2020-01-31", periods=2, freq="ME"))
    out = drop_incomplete_period(resampled, pd.Timestamp("2020-02-28"))
    assert len(out) == 2


def test_drop_incomplete_period_accepts_series():
    s = pd.Series([1.0, 2.0], index=pd.date_range("2020-01-31", periods=2, freq="ME"))
    out = drop_incomplete_period(s, pd.Timestamp("2020-02-03"))
    assert isinstance(out, pd.Series) and len(out) == 1


def test_drop_incomplete_period_handles_empty():
    empty = pd.DataFrame()
    assert len(drop_incomplete_period(empty, pd.Timestamp("2020-01-01"))) == 0


def test_missing_tickers_flags_absent_column():
    prices = _daily_prices(tickers=("A", "B"))
    assert missing_tickers(prices, ["A", "B", "C"]) == ["C"]


def test_missing_tickers_flags_all_nan_column():
    prices = _daily_prices(tickers=("A", "B"))
    prices["B"] = np.nan
    assert missing_tickers(prices, ["A", "B"]) == ["B"]


def test_missing_tickers_empty_when_all_present():
    prices = _daily_prices(tickers=("A", "B"))
    assert missing_tickers(prices, ["A", "B"]) == []


def test_missing_tickers_partial_data_counts_as_present():
    # A ticker with a few observations has not "failed to download"
    prices = _daily_prices(tickers=("A", "B"))
    prices.iloc[5:, prices.columns.get_loc("B")] = np.nan
    assert missing_tickers(prices, ["A", "B"]) == []


def test_clip_extreme_returns_removes_spike():
    idx = pd.date_range("2020-01-31", periods=6, freq="ME")
    # Simulate HOME.L-style alternating price error: 100 → 1 → 100 → 1
    prices = pd.DataFrame({"A": [100.0, 100.0, 1.0, 1.0, 100.0, 1.0]}, index=idx)
    cleaned = clip_extreme_returns(prices, threshold=5.0)
    returns = cleaned["A"].pct_change().dropna()
    assert (returns.abs() <= 5.0).all(), f"Extreme return not clipped: {returns.tolist()}"


def test_clip_extreme_returns_preserves_normal_moves():
    idx = pd.date_range("2020-01-31", periods=6, freq="ME")
    prices = pd.DataFrame({"A": [100.0, 105.0, 98.0, 110.0, 107.0, 115.0]}, index=idx)
    cleaned = clip_extreme_returns(prices, threshold=5.0)
    pd.testing.assert_frame_equal(cleaned, prices)


def test_clip_extreme_returns_no_change_when_clean():
    prices = _daily_prices(n_days=90)
    monthly = resample_prices(prices)
    assert clip_extreme_returns(monthly, threshold=5.0).equals(monthly)
