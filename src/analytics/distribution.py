"""
Distributional analytics for comparing a realised value against the empirical
distribution of the same statistic taken over rolling windows of a backtest.

Kept as pure functions on pandas Series so the callers (dashboard, notebooks)
can compose freely and results are easy to test with synthetic inputs.
"""
import numpy as np
import pandas as pd

from src.analytics.performance import _PERIODS_PER_YEAR


def rolling_window_returns(returns: pd.Series, n_periods: int) -> pd.Series:
    """
    Rolling cumulative return over consecutive windows of `n_periods` observations.

    Each output value at index i corresponds to the cumulative return of the
    window ending at i (inclusive), i.e. prod(1 + returns[i-n+1 : i+1]) - 1.
    The first n_periods - 1 values are NaN.
    """
    if n_periods <= 0:
        raise ValueError("n_periods must be positive")
    r = returns.dropna()
    if len(r) < n_periods:
        return pd.Series(dtype=float, name=returns.name)
    return (1 + r).rolling(n_periods).apply(np.prod, raw=True).dropna() - 1


def rolling_window_stat(
    returns: pd.Series,
    n_periods: int,
    stat: str,
    freq: str = "M",
) -> pd.Series:
    """
    Rolling annualised statistic over windows of `n_periods` observations.

    Parameters
    ----------
    stat : {"vol", "sharpe"}
        - "vol"    : annualised standard deviation of returns in the window
        - "sharpe" : annualised mean/std (zero risk-free rate)
    freq : pandas frequency alias for annualisation (matches performance.py).
    """
    if n_periods <= 1:
        raise ValueError("n_periods must be > 1 for a dispersion statistic")
    periods_per_year = _PERIODS_PER_YEAR.get(freq, 252)
    r = returns.dropna()
    if len(r) < n_periods:
        return pd.Series(dtype=float, name=returns.name)

    if stat == "vol":
        out = r.rolling(n_periods).std() * np.sqrt(periods_per_year)
    elif stat == "sharpe":
        mean = r.rolling(n_periods).mean()
        std = r.rolling(n_periods).std()
        out = (mean / std * np.sqrt(periods_per_year)).where(std != 0, other=0.0)
    else:
        raise ValueError(f"Unknown stat '{stat}'; expected 'vol' or 'sharpe'")

    return out.dropna()


def percentile_rank(distribution: pd.Series, value: float) -> float:
    """
    Empirical left-tail percentile of `value` within `distribution`.

    Returns the fraction of observations less than or equal to `value` — i.e.
    the empirical CDF evaluated at `value`. Range [0, 1]. NaN inputs are
    dropped from the distribution; if the distribution is empty or `value`
    is NaN, returns NaN.
    """
    d = distribution.dropna()
    if d.empty or pd.isna(value):
        return float("nan")
    return float((d <= value).mean())
