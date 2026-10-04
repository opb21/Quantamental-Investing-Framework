import pandas as pd
import yfinance as yf

# pandas 3.x renamed period-end aliases: 'M' -> 'ME', 'Q' -> 'QE', etc.
# Exported so portfolio construction can reuse the same map.
FREQ_MAP = {"M": "ME", "Q": "QE", "SA": "6ME", "A": "YE", "Y": "YE"}


def missing_tickers(data: pd.DataFrame, tickers: list[str]) -> list[str]:
    """
    Tickers that came back with no usable data — column absent or entirely NaN.

    yfinance drops tickers intermittently. Because the blended momentum signal
    is cross-sectionally z-scored, a silently dropped ticker shifts every other
    stock's score, so a run can select a different portfolio purely on download
    luck. Callers should report (or act on) what this returns rather than
    assume the universe arrived intact.
    """
    return [
        t for t in tickers
        if t not in data.columns or data[t].notna().sum() == 0
    ]


def _extract_field(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    """Pull one field out of a yfinance download, handling the 1-ticker shape."""
    if isinstance(raw.columns, pd.MultiIndex):
        # Multi-ticker download: columns are (field, ticker)
        data = raw[field]
    else:
        # Single-ticker edge case: flat columns
        data = raw[[field]].rename(columns={field: tickers[0]})
    data.index = pd.to_datetime(data.index)
    return data


def _download_field(
    tickers: list[str],
    start: str,
    end: str,
    field: str,
    retries: int = 1,
) -> pd.DataFrame:
    """
    Download one field for `tickers`, re-requesting any that come back empty.

    Failures are usually transient, and a retry of just the failed subset is
    far cheaper than re-downloading the universe. Tickers that are genuinely
    delisted stay missing and are surfaced by missing_tickers().
    """
    raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=False)
    data = _extract_field(raw, field, tickers)

    for _ in range(max(int(retries), 0)):
        failed = missing_tickers(data, tickers)
        if not failed:
            break
        raw_retry = yf.download(failed, start=start, end=end, progress=False, auto_adjust=False)
        if raw_retry.empty:
            break
        recovered = _extract_field(raw_retry, field, failed)
        for t in recovered.columns:
            if t in failed and recovered[t].notna().sum() > 0:
                data[t] = recovered[t].reindex(data.index)

    return data.dropna(how="all")


def load_prices_yfinance(
    tickers: list[str],
    start: str,
    end: str,
    price_field: str = "Adj Close",
    retries: int = 1,
) -> pd.DataFrame:
    """Return daily prices DataFrame indexed by date, columns=tickers."""
    return _download_field(tickers, start, end, price_field, retries=retries)


def load_volume_yfinance(
    tickers: list[str],
    start: str,
    end: str,
    retries: int = 1,
) -> pd.DataFrame:
    """
    Return daily traded volume DataFrame indexed by date, columns=tickers.

    Kept separate from load_prices_yfinance() so that price loading keeps its
    existing signature and return shape. Note this issues its own download, so
    fetching both prices and volume costs two round trips.

    A ticker missing here fails the liquidity filter, so retrying matters as
    much as it does for prices.
    """
    return _download_field(tickers, start, end, "Volume", retries=retries)


def drop_incomplete_period(resampled, last_observation):
    """
    Drop a trailing period whose data does not reach its final business day.

    Resampling buckets by calendar period and labels each bucket with the
    period end regardless of whether that period has finished. A month still
    in progress therefore arrives labelled as a completed month-end and is
    treated downstream as a full observation — producing a signal, a
    rebalance, or a return figure from a handful of days of data.

    Completeness is tested against the period end rolled back to a business
    day, so a period ending on a weekend is kept. A period whose final
    business day is an exchange holiday is dropped until the next session;
    omitting a real period is preferable to fabricating one.

    Accepts a Series or DataFrame and returns the same type.
    """
    if len(resampled) == 0 or last_observation is None:
        return resampled

    last_business_day = pd.tseries.offsets.BDay().rollback(resampled.index[-1])
    if pd.Timestamp(last_observation) < last_business_day:
        return resampled.iloc[:-1]
    return resampled


def sample_on_day(prices: pd.DataFrame, day_of_month: int) -> pd.DataFrame:
    """
    Sample prices once a month on (or just before) a given calendar day.

    Month-end sampling is a convention, not a feature of the data. Choosing a
    different day in the month produces a different — equally arbitrary —
    signal grid, and comparing across those grids is how rebalance timing luck
    is measured. It also lets a specification match when trades are actually
    placed, rather than assuming same-day execution on the month's last
    session.

    The last available price at or before the target day is used, so weekends
    and holidays resolve backwards to a real session. A month whose target day
    has not yet arrived is omitted, which is the same guarantee
    drop_incomplete_period() gives for month-end sampling.
    """
    if len(prices) == 0:
        return prices

    day = int(day_of_month)
    first, last = prices.index[0], prices.index[-1]

    targets = []
    for period in pd.period_range(first, last, freq="M"):
        month_start = period.to_timestamp()
        # Clamp to the month's length so day=31 works in February.
        target = month_start + pd.Timedelta(days=min(day, period.days_in_month) - 1)
        if target < first or target > last:
            continue
        targets.append(target)

    if not targets:
        return prices.iloc[0:0]

    index = pd.DatetimeIndex(targets)
    return prices.reindex(prices.index.union(index)).ffill().reindex(index)


def resample_prices(
    prices: pd.DataFrame,
    frequency: str = "M",
    sample_day: int | None = None,
) -> pd.DataFrame:
    """
    Resample to period end (e.g., month-end) using last available price.

    An in-progress trailing period is dropped — see drop_incomplete_period().

    Parameters
    ----------
    sample_day : int, optional
        Sample on this calendar day of each month instead of at period end.
        Only meaningful for monthly frequency; see sample_on_day().
    """
    if sample_day is not None:
        return sample_on_day(prices, sample_day)

    freq = FREQ_MAP.get(frequency, frequency)
    resampled = prices.resample(freq).last()
    last_obs = prices.index[-1] if len(prices) else None
    return drop_incomplete_period(resampled, last_obs)


def clip_extreme_returns(prices: pd.DataFrame, threshold: float = 5.0) -> pd.DataFrame:
    """
    Replace price observations that imply extreme period-on-period returns with
    forward-filled values from the prior period.

    Protects backtests against corrupted price data (e.g. unadjusted corporate
    actions in yfinance where a stock alternates between pre- and post-split
    prices, creating artificial returns of thousands of percent).

    A return of ±500% in a single month is the default threshold — well above
    any plausible genuine move for a listed equity.

    Parameters
    ----------
    prices : pd.DataFrame
        Period-end price matrix (dates x tickers).
    threshold : float
        Maximum allowed absolute return per period (e.g. 5.0 = 500%).
        Price observations that imply a larger move are set to NaN and
        forward-filled from the prior period.
    """
    returns = prices.pct_change()
    extreme = returns.abs() > threshold
    if not extreme.any().any():
        return prices
    cleaned = prices.copy()
    cleaned[extreme] = float("nan")
    return cleaned.ffill()



def load_benchmark_yfinance(
    ticker: str,
    start: str,
    end: str,
    price_field: str = "Adj Close",
) -> pd.Series:
    """Return daily price Series for a single benchmark ticker (e.g. '^FTSC')."""
    raw = yf.download([ticker], start=start, end=end, progress=False, auto_adjust=False)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw[price_field].iloc[:, 0]
    else:
        prices = raw[price_field]
    prices.index = pd.to_datetime(prices.index)
    return prices.dropna().rename(ticker)