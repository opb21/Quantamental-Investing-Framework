"""
Time-varying eligibility filters.

These answer "is this instrument investable at time t?" — a property of the
instrument rather than of any particular strategy, so they live in the data
layer and are composed by strategies. Any signal (momentum, value, quality)
benefits from the same screens.

Filters are applied to signal scores before selection, so an ineligible ticker
simply never gets picked. Existing holdings are not force-sold: a stock that
comes under offer mid-period is held until the next rebalance, which captures
the bid premium rather than crystallising a forced exit.
"""
import numpy as np
import pandas as pd


def _align_to_index(daily: pd.DataFrame, target_index: pd.Index) -> pd.DataFrame:
    """
    Carry a daily series forward onto the (typically month-end) target index.

    Target dates need not be trading days, so the last known value on or before
    each target date is used. No lookahead: only past observations propagate.
    """
    combined = daily.index.union(target_index)
    return daily.reindex(combined).ffill().reindex(target_index)


def liquidity_mask(
    volume: pd.DataFrame,
    target_index: pd.Index,
    min_traded_frac: float = 0.90,
    window_months: int = 12,
) -> pd.DataFrame:
    """
    True where a ticker traded on at least `min_traded_frac` of recent days.

    Catches suspended and stale-quoted instruments. A suspended stock keeps a
    frozen price in the feed while no trading occurs; when it resumes, the gap
    between the stale quote and the live price registers as enormous momentum
    that was never capturable.

    Volume that is missing (NaN) counts as not traded, so a ticker with no
    volume data is excluded. That is deliberately conservative: liquidity that
    cannot be verified is not assumed.

    Parameters
    ----------
    volume : pd.DataFrame
        Daily traded volume, columns = tickers.
    target_index : pd.Index
        Dates to evaluate on (the signal frequency).
    min_traded_frac : float
        Minimum fraction of days with non-zero volume.
    window_months : int
        Lookback window, converted at ~21 trading days per month.
    """
    window_days = max(int(window_months * 21), 1)
    traded = (volume.fillna(0.0) > 0).astype(float)
    frac = traded.rolling(window_days, min_periods=1).mean()
    return _align_to_index(frac, target_index) >= min_traded_frac


def under_offer_mask(
    prices_daily: pd.DataFrame,
    target_index: pd.Index,
    max_realised_vol: float = 0.07,
    window_days: int = 42,
    max_range_pct: float = 0.012,
    range_window_days: int = 10,
) -> pd.DataFrame:
    """
    True where a ticker's price looks pinned near a takeover offer.

    A stock under offer jumps on the bid and then trades in a very tight range
    around the offer price until the deal completes or breaks. The payoff is
    badly skewed — a point or two of upside to the offer against a fall back to
    the pre-bid price if the deal fails — while the bid pop makes the stock
    screen as strong momentum.

    Two independent tests, OR'd, because neither catches every case:

    **Robust volatility.** Volatility is estimated from the interquartile
    range of daily returns rather than their standard deviation. A standard
    deviation is dominated by its largest observation, so the bid jump itself
    inflates the estimate for as long as it stays in the window — exactly the
    weeks when detection matters most. Rotork sat in a 0.33% ten-day range
    while its standard-deviation vol read 164%; on the interquartile estimate
    it reads 2.9%. IQR/1.349 equals the standard deviation for normally
    distributed returns, so the threshold keeps its usual meaning.

    **Recent price range.** A short-window high/low range catches pins whose
    day-to-day noise is not quite low enough to trip the vol test, and needs
    no history beyond the window itself.

    Returns True for tickers to EXCLUDE. Tickers with insufficient history are
    False (not excluded), since a pin cannot be established.

    Parameters
    ----------
    prices_daily : pd.DataFrame
        Daily prices, columns = tickers.
    target_index : pd.Index
        Dates to evaluate on (the signal frequency).
    max_realised_vol : float
        Annualised robust volatility below which a price is treated as pinned.
    window_days : int
        Trailing window for the volatility estimate (~42 = two months).
    max_range_pct : float
        High/low range, as a fraction, below which a price is treated as
        pinned. Set to 0 to disable the range test.
    range_window_days : int
        Trailing window for the range test.
    """
    returns = prices_daily.pct_change(fill_method=None)
    min_obs = max(window_days // 2, 2)
    q75 = returns.rolling(window_days, min_periods=min_obs).quantile(0.75)
    q25 = returns.rolling(window_days, min_periods=min_obs).quantile(0.25)
    robust_vol = (q75 - q25) / 1.349 * np.sqrt(252)

    range_min_obs = max(range_window_days // 2, 2)
    roll = prices_daily.rolling(range_window_days, min_periods=range_min_obs)
    price_range = roll.max() / roll.min() - 1

    vol_aligned = _align_to_index(robust_vol, target_index)
    range_aligned = _align_to_index(price_range, target_index)

    # NaN (insufficient history) must not count as pinned.
    pinned = vol_aligned.notna() & (vol_aligned < max_realised_vol)
    if max_range_pct > 0:
        pinned = pinned | (range_aligned.notna() & (range_aligned < max_range_pct))
    return pinned


def eligibility_mask(
    scores: pd.DataFrame,
    filters_cfg: dict,
    prices_daily: pd.DataFrame | None = None,
    volume: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Combine the configured filters into one mask, True = investable.

    Shaped like `scores`. A filter that is disabled, absent from config, or
    missing its required input is skipped rather than failing, so a config
    without a `filters` block behaves exactly as before.

    Parameters
    ----------
    scores : pd.DataFrame
        Signal scores; defines the output index and columns.
    filters_cfg : dict
        The `filters` config block.
    prices_daily : pd.DataFrame, optional
        Required by the under_offer filter.
    volume : pd.DataFrame, optional
        Required by the liquidity filter.
    """
    eligible = pd.DataFrame(True, index=scores.index, columns=scores.columns)
    if not filters_cfg:
        return eligible

    liq_cfg = filters_cfg.get("liquidity", {}) or {}
    if liq_cfg.get("enabled", False) and volume is not None:
        mask = liquidity_mask(
            volume,
            scores.index,
            min_traded_frac=float(liq_cfg.get("min_traded_frac", 0.90)),
            window_months=int(liq_cfg.get("window_months", 12)),
        )
        # Unknown tickers fail the liquidity screen (see liquidity_mask).
        eligible &= mask.reindex(columns=scores.columns, fill_value=False).fillna(False)

    offer_cfg = filters_cfg.get("under_offer", {}) or {}
    if offer_cfg.get("enabled", False) and prices_daily is not None:
        mask = under_offer_mask(
            prices_daily,
            scores.index,
            max_realised_vol=float(offer_cfg.get("max_realised_vol", 0.07)),
            window_days=int(offer_cfg.get("window_days", 42)),
            max_range_pct=float(offer_cfg.get("max_range_pct", 0.012)),
            range_window_days=int(offer_cfg.get("range_window_days", 10)),
        )
        # Unknown tickers cannot be shown to be pinned, so they are kept.
        eligible &= ~mask.reindex(columns=scores.columns, fill_value=False).fillna(False)

    return eligible
