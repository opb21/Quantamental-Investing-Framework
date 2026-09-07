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
) -> pd.DataFrame:
    """
    True where a ticker's price looks pinned near a takeover offer.

    A stock under offer jumps on the bid and then trades in a very tight range
    around the offer price until the deal completes or breaks. Realised
    volatility collapses to a level equities do not otherwise reach. The
    payoff is badly skewed — a point or two of upside to the offer against a
    fall back to the pre-bid price if the deal fails — while the bid pop makes
    the stock screen as strong momentum.

    Returns True for tickers to EXCLUDE. Tickers with insufficient return
    history are False (not excluded), since a pin cannot be established.

    Parameters
    ----------
    prices_daily : pd.DataFrame
        Daily prices, columns = tickers.
    target_index : pd.Index
        Dates to evaluate on (the signal frequency).
    max_realised_vol : float
        Annualised realised volatility below which a price is treated as
        pinned.
    window_days : int
        Trailing window for the volatility estimate (~42 = two months).
    """
    returns = prices_daily.pct_change(fill_method=None)
    min_obs = max(window_days // 2, 2)
    vol = returns.rolling(window_days, min_periods=min_obs).std() * np.sqrt(252)
    aligned = _align_to_index(vol, target_index)
    # NaN (insufficient history) must not count as pinned.
    return aligned.notna() & (aligned < max_realised_vol)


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
        )
        # Unknown tickers cannot be shown to be pinned, so they are kept.
        eligible &= ~mask.reindex(columns=scores.columns, fill_value=False).fillna(False)

    return eligible
