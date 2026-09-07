import numpy as np
import pandas as pd


def _monthly_to_daily(weights_monthly: pd.DataFrame, daily_index: pd.Index) -> pd.DataFrame:
    """Forward-fill monthly weights to a daily index."""
    return weights_monthly.reindex(daily_index, method="ffill").fillna(0.0)


def apply_stop_loss_overlay(
    weights_daily: pd.DataFrame,
    prices_daily: pd.DataFrame,
    threshold_pct: float,
    exit_pct: float,
    rebalance_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Zero (or reduce) a position when its price falls more than threshold_pct
    from the entry price at the start of the current holding period.

    Entry price is set when a position opens or when a rebalance occurs.
    Once stopped, the position stays at the reduced size until the next
    rebalance resets it.  Freed capital goes to cash — remaining positions
    are not renormalised.

    Parameters
    ----------
    weights_daily  : daily weights [dates × tickers]
    prices_daily   : daily prices  [dates × tickers]
    threshold_pct  : drawdown from entry that triggers exit (e.g. 0.10 = 10%)
    exit_pct       : fraction of position to exit on trigger (1.0 = full exit)
    rebalance_mask : True on portfolio rebalance dates.  When provided this
                     is used for rebalance detection instead of weight changes
                     (required for drift-aware weights where weights change
                     every day due to price drift).
    """
    prices_aligned = (
        prices_daily
        .reindex(columns=weights_daily.columns)
        .reindex(weights_daily.index)
    )

    w = weights_daily.values.copy()
    p = prices_aligned.values
    result = w.copy()

    n_dates, n_tickers = w.shape
    entry_prices = np.full(n_tickers, np.nan)
    stopped = np.zeros(n_tickers, dtype=bool)

    mask_arr = None
    if rebalance_mask is not None:
        mask_arr = rebalance_mask.reindex(weights_daily.index, fill_value=False).values

    for t in range(n_dates):
        is_rebalance = mask_arr[t] if mask_arr is not None else False

        for j in range(n_tickers):
            curr_w = w[t, j]
            prev_w = w[t - 1, j] if t > 0 else 0.0

            if curr_w == 0.0:
                entry_prices[j] = np.nan
                stopped[j] = False
                result[t, j] = 0.0
            elif is_rebalance or (mask_arr is None and curr_w != prev_w):
                # Rebalance: reset entry price and stop flag
                entry_prices[j] = p[t, j]
                stopped[j] = False
                result[t, j] = curr_w
            else:
                # Holding period: apply overlay state
                if stopped[j]:
                    result[t, j] = curr_w * (1.0 - exit_pct)
                elif not np.isnan(entry_prices[j]) and entry_prices[j] > 0:
                    drawdown = p[t, j] / entry_prices[j] - 1.0
                    if drawdown < -threshold_pct:
                        stopped[j] = True
                        result[t, j] = curr_w * (1.0 - exit_pct)

    return pd.DataFrame(result, index=weights_daily.index, columns=weights_daily.columns)


def apply_ma_crossover_overlay(
    weights_daily: pd.DataFrame,
    prices_daily: pd.DataFrame,
    short_window: int,
    long_window: int,
    exit_pct: float,
    use_index: bool = False,
    index_prices: pd.Series | None = None,
    rebalance_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Zero (or reduce) a position when a moving-average death cross occurs.

    A death cross is defined as: short MA crosses *below* long MA.

    If use_index=False: the MA condition is evaluated per stock; a death cross
    on an individual ticker liquidates that position for the remainder of the
    current holding period (until the next rebalance resets the weight).

    If use_index=True: the MA condition is evaluated on index_prices; a death
    cross liquidates *all* positions for the remainder of the holding period.

    In both cases freed capital goes to cash — remaining positions are not
    renormalised.

    Parameters
    ----------
    weights_daily  : daily weights [dates × tickers]
    prices_daily   : daily prices  [dates × tickers]
    short_window   : fast MA window in trading days
    long_window    : slow MA window in trading days
    exit_pct       : fraction of position to exit on trigger (1.0 = full exit)
    use_index      : if True, use index_prices for the MA signal
    index_prices   : daily index price series (required when use_index=True)
    rebalance_mask : True on portfolio rebalance dates.  When provided this
                     is used for rebalance detection instead of weight changes.
    """
    prices_aligned = (
        prices_daily
        .reindex(columns=weights_daily.columns)
        .reindex(weights_daily.index)
    )

    w = weights_daily.values.copy()
    result = w.copy()
    n_dates, n_tickers = w.shape

    mask_arr = None
    if rebalance_mask is not None:
        mask_arr = rebalance_mask.reindex(weights_daily.index, fill_value=False).values

    if use_index:
        if index_prices is None:
            raise ValueError("index_prices must be provided when use_index=True")

        idx_p = index_prices.reindex(weights_daily.index, method="ffill").values
        idx_short = pd.Series(idx_p).rolling(short_window).mean().values
        idx_long = pd.Series(idx_p).rolling(long_window).mean().values

        all_stopped = False

        for t in range(n_dates):
            # Rebalance resets the portfolio-wide stop
            if t > 0:
                is_rebalance = mask_arr[t] if mask_arr is not None else np.any(w[t] != w[t - 1])
                if is_rebalance:
                    all_stopped = False

            # Detect new death cross on index
            if (
                t > 0
                and not all_stopped
                and not np.isnan(idx_short[t])
                and not np.isnan(idx_long[t])
                and not np.isnan(idx_short[t - 1])
                and not np.isnan(idx_long[t - 1])
                and idx_short[t] < idx_long[t]
                and idx_short[t - 1] >= idx_long[t - 1]
            ):
                all_stopped = True

            if all_stopped:
                for j in range(n_tickers):
                    if w[t, j] > 0:
                        result[t, j] = w[t, j] * (1.0 - exit_pct)

    else:
        # Per-stock: precompute MAs (vectorised), then loop for path state
        short_ma = prices_aligned.rolling(short_window).mean().values
        long_ma = prices_aligned.rolling(long_window).mean().values
        stopped = np.zeros(n_tickers, dtype=bool)

        for t in range(n_dates):
            is_rebalance = mask_arr[t] if mask_arr is not None else False

            for j in range(n_tickers):
                curr_w = w[t, j]
                prev_w = w[t - 1, j] if t > 0 else 0.0

                if curr_w == 0.0:
                    stopped[j] = False
                    result[t, j] = 0.0
                elif is_rebalance or (mask_arr is None and curr_w != prev_w):
                    # Rebalance: reset stop
                    stopped[j] = False
                    result[t, j] = curr_w
                else:
                    # Check for new death cross (only if not already stopped)
                    if (
                        t > 0
                        and not stopped[j]
                        and not np.isnan(short_ma[t, j])
                        and not np.isnan(long_ma[t, j])
                        and not np.isnan(short_ma[t - 1, j])
                        and not np.isnan(long_ma[t - 1, j])
                        and short_ma[t, j] < long_ma[t, j]
                        and short_ma[t - 1, j] >= long_ma[t - 1, j]
                    ):
                        stopped[j] = True

                    if stopped[j]:
                        result[t, j] = curr_w * (1.0 - exit_pct)

    return pd.DataFrame(result, index=weights_daily.index, columns=weights_daily.columns)


def apply_entry_filter_overlay(
    weights_daily: pd.DataFrame,
    prices_daily: pd.DataFrame,
    short_window: int,
    long_window: int,
    use_index: bool = False,
    index_prices: pd.Series | None = None,
    rebalance_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Prevent new entries into positions whose MA signal is bearish at rebalance.

    Unlike apply_ma_crossover_overlay, this never liquidates positions
    mid-holding-period.  It only acts at rebalance dates: if short MA < long MA
    at rebalance, the stock (or all stocks in index mode) is excluded from the
    new portfolio for that holding period.  The filter state persists between
    rebalances — a mid-period MA recovery does not re-open a position.

    Freed capital goes to cash; passing positions are not renormalised.

    Parameters
    ----------
    weights_daily  : daily weights [dates × tickers]
    prices_daily   : daily prices  [dates × tickers]
    short_window   : fast MA window in trading days
    long_window    : slow MA window in trading days
    use_index      : if True, filter all stocks based on index_prices MA level
    index_prices   : daily index price series (required when use_index=True)
    rebalance_mask : True on portfolio rebalance dates.  Should be provided
                     when using drifted weights (weight changes occur daily
                     due to price drift, so change-detection is unreliable).
    """
    prices_aligned = (
        prices_daily
        .reindex(columns=weights_daily.columns)
        .reindex(weights_daily.index)
    )

    w = weights_daily.values.copy()
    result = w.copy()
    n_dates, n_tickers = w.shape

    mask_arr = None
    if rebalance_mask is not None:
        mask_arr = rebalance_mask.reindex(weights_daily.index, fill_value=False).values

    if use_index:
        if index_prices is None:
            raise ValueError("index_prices must be provided when use_index=True")

        idx_p = index_prices.reindex(weights_daily.index, method="ffill").values
        idx_short = pd.Series(idx_p).rolling(short_window).mean().values
        idx_long = pd.Series(idx_p).rolling(long_window).mean().values

        all_filtered = False

        for t in range(n_dates):
            is_rebalance = mask_arr[t] if mask_arr is not None else (
                t == 0 or bool(np.any(w[t] != w[t - 1]))
            )

            if is_rebalance:
                if (
                    not np.isnan(idx_short[t])
                    and not np.isnan(idx_long[t])
                    and idx_short[t] < idx_long[t]
                ):
                    all_filtered = True
                else:
                    all_filtered = False

            if all_filtered:
                for j in range(n_tickers):
                    result[t, j] = 0.0

    else:
        short_ma = prices_aligned.rolling(short_window).mean().values
        long_ma = prices_aligned.rolling(long_window).mean().values
        filtered = np.zeros(n_tickers, dtype=bool)

        for t in range(n_dates):
            is_rebalance = mask_arr[t] if mask_arr is not None else (
                t == 0 or bool(np.any(w[t] != w[t - 1]))
            )

            for j in range(n_tickers):
                if is_rebalance:
                    if (
                        not np.isnan(short_ma[t, j])
                        and not np.isnan(long_ma[t, j])
                        and short_ma[t, j] < long_ma[t, j]
                    ):
                        filtered[j] = True
                    else:
                        filtered[j] = False

                if filtered[j]:
                    result[t, j] = 0.0

    return pd.DataFrame(result, index=weights_daily.index, columns=weights_daily.columns)


def apply_risk_overlay(
    weights_daily: pd.DataFrame,
    prices_daily: pd.DataFrame,
    overlay_cfg: dict,
    index_prices: pd.Series | None = None,
    rebalance_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Orchestrator: apply configured overlays to daily weights.

    Expects weights_daily to already be at daily frequency (e.g. drifted
    weights from compute_drifted_weights).  Returns a daily weights DataFrame
    ready to pass directly to backtest_long_only alongside daily prices.

    Parameters
    ----------
    weights_daily   : daily weights [daily dates × tickers]
    prices_daily    : raw daily prices [daily dates × tickers]
    overlay_cfg     : dict from cfg['risk_overlay']
    index_prices    : daily index price series for index-MA crossover, or None
    rebalance_mask  : True on actual rebalance dates; passed through to
                      overlay functions for correct state-reset detection
    """
    weights = weights_daily

    sl_cfg = overlay_cfg.get("stop_loss", {})
    if sl_cfg.get("enabled", False):
        weights = apply_stop_loss_overlay(
            weights,
            prices_daily,
            threshold_pct=float(sl_cfg["threshold_pct"]),
            exit_pct=float(sl_cfg.get("exit_pct", 1.0)),
            rebalance_mask=rebalance_mask,
        )

    ma_cfg = overlay_cfg.get("ma_crossover", {})
    if ma_cfg.get("enabled", False):
        weights = apply_ma_crossover_overlay(
            weights,
            prices_daily,
            short_window=int(ma_cfg["short_window"]),
            long_window=int(ma_cfg["long_window"]),
            exit_pct=float(ma_cfg.get("exit_pct", 1.0)),
            use_index=bool(ma_cfg.get("use_index", False)),
            index_prices=index_prices,
            rebalance_mask=rebalance_mask,
        )

    ef_cfg = overlay_cfg.get("entry_filter", {})
    if ef_cfg.get("enabled", False):
        weights = apply_entry_filter_overlay(
            weights,
            prices_daily,
            short_window=int(ef_cfg["short_window"]),
            long_window=int(ef_cfg["long_window"]),
            use_index=bool(ef_cfg.get("use_index", False)),
            index_prices=index_prices,
            rebalance_mask=rebalance_mask,
        )

    return weights


def resample_daily_results(results_daily: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """
    Compound daily backtest results to a periodic frequency for analytics.

    An in-progress trailing period is dropped, so a stub month of a few days
    is never reported as a full month's return or fed into the performance
    metrics.

    Parameters
    ----------
    results_daily : output of backtest_long_only with daily prices/weights
    freq          : target frequency matching cfg["pricing"]["frequency"] (e.g. "M")
    """
    from src.data.pricing import drop_incomplete_period

    _RULE = {"M": "ME", "Q": "QE", "Y": "YE"}
    rule = _RULE.get(freq, freq)

    def compound(r: pd.Series) -> float:
        return float((1 + r).prod() - 1)

    port_ret = results_daily["portfolio_returns"].resample(rule).apply(compound)
    port_ret_net = results_daily["portfolio_returns_net"].resample(rule).apply(compound)
    costs = port_ret_net - port_ret
    turnover = results_daily["turnover"].resample(rule).sum()

    resampled = pd.DataFrame(
        {
            "portfolio_returns": port_ret,
            "costs": costs,
            "portfolio_returns_net": port_ret_net,
            "cumulative_net": (1 + port_ret_net).cumprod(),
            "turnover": turnover,
        }
    )

    last_obs = results_daily.index[-1] if len(results_daily) else None
    return drop_incomplete_period(resampled, last_obs)
