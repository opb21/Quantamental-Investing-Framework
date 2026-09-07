import numpy as np
import pandas as pd
from src.backtest.costs import turnover as compute_turnover, apply_costs


def compute_drifted_weights(
    prices_daily: pd.DataFrame,
    weights_ffilled: pd.DataFrame,
    rebalance_mask: pd.Series,
) -> pd.DataFrame:
    """
    Compute actual daily portfolio weights under buy-and-hold between rebalances.

    At rebalance dates the portfolio resets to target weights (weights_ffilled).
    Between rebalances each position drifts with its price: winners grow larger,
    losers shrink.  The invested fraction of the portfolio (sum of weights) is
    preserved so the cash allocation stays constant between rebalances.

    Parameters
    ----------
    prices_daily    : daily prices [dates × tickers]
    weights_ffilled : target weights forward-filled to daily [dates × tickers]
    rebalance_mask  : True on dates where the portfolio rebalances to target
    """
    prices_aligned = (
        prices_daily
        .reindex(columns=weights_ffilled.columns)
        .reindex(weights_ffilled.index)
    )

    w_target = weights_ffilled.values.copy().astype(float)
    p = prices_aligned.values
    mask = rebalance_mask.reindex(weights_ffilled.index, fill_value=False).values
    n_dates = w_target.shape[0]
    result = w_target.copy()

    for t in range(1, n_dates):
        if mask[t]:
            result[t] = w_target[t]
        else:
            prev_w = result[t - 1]
            p_prev = p[t - 1]
            p_curr = p[t]
            with np.errstate(invalid="ignore", divide="ignore"):
                daily_ret = np.where(
                    (p_prev > 0) & np.isfinite(p_prev) & np.isfinite(p_curr),
                    p_curr / p_prev - 1.0,
                    0.0,
                )
            raw = prev_w * (1.0 + daily_ret)
            target_total = prev_w.sum()
            actual_total = raw.sum()
            if actual_total > 1e-10 and target_total > 1e-10:
                result[t] = raw * (target_total / actual_total)
            else:
                result[t] = prev_w

    return pd.DataFrame(result, index=weights_ffilled.index, columns=weights_ffilled.columns)


def backtest_long_only(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    commission_bps: float = 0.0,
    slippage_bps: float = 0.0,
    trade_dates_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Returns DataFrame with:
      - portfolio_returns (gross)
      - costs
      - portfolio_returns_net
      - cumulative_net
      - turnover

    Parameters
    ----------
    trade_dates_mask : optional boolean Series.
        When provided, turnover (and therefore costs) are only applied on True
        dates.  Use with drifted weights to avoid charging trading costs for
        natural price drift between rebalances.
    """
    prices, weights = prices.align(weights, join="inner", axis=0)

    asset_returns = prices.pct_change()

    # weights.shift(1): positions are set at the close of period T and earn
    # the return from T to T+1, so we lag weights by one period.
    portfolio_returns = (asset_returns * weights.shift(1)).sum(axis=1)

    to = compute_turnover(weights)
    if trade_dates_mask is not None:
        mask_aligned = trade_dates_mask.reindex(to.index, fill_value=False)
        to = to.where(mask_aligned, 0.0)

    portfolio_returns_net = apply_costs(portfolio_returns, to, commission_bps, slippage_bps)

    return pd.DataFrame(
        {
            "portfolio_returns": portfolio_returns,
            "costs": portfolio_returns_net - portfolio_returns,
            "portfolio_returns_net": portfolio_returns_net,
            "cumulative_net": (1 + portfolio_returns_net).cumprod(),
            "turnover": to,
        }
    )
