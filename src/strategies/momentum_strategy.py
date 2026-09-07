import pandas as pd

from src.signals.momentum import momentum, blend_momentum
from src.data.filters import eligibility_mask
from src.portfolio.construction import (
    select_top_n, equal_weight, inverse_vol_weight,
    momentum_inv_vol_weight, rebalance_weights, staggered_rebalance_weights,
    apply_sector_cap,
)


def run_momentum_strategy(
    prices: pd.DataFrame,
    cfg: dict,
    prices_daily: pd.DataFrame | None = None,
    sector_map: dict[str, str] | None = None,
    volume: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build momentum signal and portfolio weights from prices and config.

    Parameters
    ----------
    volume : pd.DataFrame, optional
        Daily traded volume, required by the liquidity filter when the
        `filters` config block enables it.

    Returns
    -------
    weights : pd.DataFrame
        Rebalanced portfolio weights (tickers x dates).
    scores : pd.DataFrame
        Momentum scores used for selection, after eligibility filtering.
    """
    sig_cfg = cfg["signal"]
    port_cfg = cfg["portfolio"]

    # --- Eligibility ---
    # Computed before the signal so that ineligible tickers are removed from
    # the cross-section prior to normalisation. A suspended stock with a
    # corrupt price, or a name pinned under a takeover offer, would otherwise
    # still shift the mean, standard deviation and ranks of every stock the
    # model is genuinely choosing between.
    filters_cfg = cfg.get("filters", {})
    eligible = None
    if filters_cfg:
        eligible = eligibility_mask(
            prices, filters_cfg, prices_daily=prices_daily, volume=volume
        )

    # --- Signal ---
    vol_adjust = sig_cfg.get("vol_adjust", False)
    vol_method = sig_cfg.get("vol_method", "rolling")
    vol_window = sig_cfg.get("vol_window")  # None → dynamic (lookback × 21 days or lookback months)
    ewma_lambda = sig_cfg.get("ewma_lambda", 0.97)

    if sig_cfg.get("name") == "blend_momentum":
        scores = blend_momentum(
            prices,
            lookbacks=sig_cfg["lookbacks"],
            blend_weights=sig_cfg.get("blend_weights"),
            skip_recent_months=sig_cfg.get("skip_recent_months", 1),
            vol_adjust=vol_adjust,
            vol_method=vol_method,
            vol_window=vol_window,
            ewma_lambda=ewma_lambda,
            prices_daily=prices_daily,
            eligible=eligible,
            normalise=sig_cfg.get("normalise", "zscore"),
        )
    else:
        scores = momentum(
            prices,
            lookback_months=sig_cfg.get("lookback_months", 12),
            skip_recent_months=sig_cfg.get("skip_recent_months", 1),
            vol_adjust=vol_adjust,
            vol_method=vol_method,
            vol_window=vol_window,
            ewma_lambda=ewma_lambda,
            prices_daily=prices_daily,
        )

    # Mask the finished scores too. For the blended signal this is already
    # implied by the pre-normalisation mask; for the single-lookback signal
    # (no cross-sectional step) it is what actually excludes the ticker. Either
    # way it keeps ineligible names out of the leaders export and IC analytics,
    # which should reflect the signal actually acted on. Holdings are not
    # force-sold — a name filtered mid-period is simply not re-selected at the
    # next rebalance.
    if eligible is not None:
        scores = scores.where(eligible)

    # --- Selection & weighting ---
    selection = select_top_n(scores, n=int(port_cfg.get("n_positions", 12)))

    weighting = port_cfg.get("weighting", "equal")
    risk_window_months = int(cfg.get("risk", {}).get("window", 12))

    # Use daily returns for vol estimation when available — far more data points
    # (~252/yr vs 12/yr) gives much more stable and accurate volatility estimates.
    # Falls back to monthly returns if daily prices were not provided.
    if prices_daily is not None:
        vol_returns = prices_daily.pct_change()
        vol_window = risk_window_months * 21  # ~21 trading days per month
    else:
        vol_returns = prices.pct_change()
        vol_window = risk_window_months

    if weighting == "inv_vol":
        w_raw = inverse_vol_weight(selection, vol_returns, window=vol_window)
    elif weighting == "momentum_inv_vol":
        w_raw = momentum_inv_vol_weight(selection, scores, vol_returns, window=vol_window)
    else:
        w_raw = equal_weight(selection)

    # --- Sector cap ---
    sector_cap = port_cfg.get("sector_cap")
    if sector_cap is not None and sector_map:
        w_raw = apply_sector_cap(w_raw, sector_map, float(sector_cap))

    # --- Rebalancing ---
    n_tranches = int(port_cfg.get("n_tranches", 1))
    weights = staggered_rebalance_weights(
        w_raw, rebalance=port_cfg.get("rebalance", "Q"), n_tranches=n_tranches
    )

    return weights, scores
