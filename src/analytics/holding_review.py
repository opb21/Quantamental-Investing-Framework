"""
Post-rebalance review: how each holding performed over one holding period, and
roughly why.

A holding period runs from one execution date to the next — not signal date to
signal date — because that is when the position was actually held (see
``discretion.measurement_start`` for the same rule applied to decisions).

"Why" is answered with a deliberately simple, additive decomposition of each
stock's period return:

    return = market + sector + specific

    market   = beta x benchmark return
    sector   = sector peer return - benchmark return
    specific = return - market - sector          (the residual)

Assumptions, stated plainly:

- **Beta is estimated before the period starts** (trailing daily returns up to
  ``start``), so the decomposition uses no information from the period being
  explained. With too little history, beta defaults to 1.0 and
  ``beta_estimated`` is False.
- UK small caps trade thinly; stale prices bias daily beta towards zero, which
  pushes market moves into ``specific``. Treat the split as a diagnostic, not a
  precise attribution.
- Sector peers are equal-weighted, exclude the stock itself, and treat the
  sector as having a beta of 1 to the benchmark. With no peers the sector
  component is NaN and its move is absorbed into ``specific``.
- Returns are simple price returns over the whole period, so the components add
  up exactly but are not compounded daily.
- Contribution is start weight x period return, which is exact for a
  buy-and-hold period: the portfolio return is the sum of contributions (plus
  zero for any cash).

The specific component is what the qualitative review (news, results, trading
updates) should try to explain. A large specific move with no news to explain
it should be reported as unexplained, not given a story.
"""
import numpy as np
import pandas as pd

from src.analytics.discretion import _period_return, _price_at

REVIEW_COLUMNS = [
    "ticker", "sector", "weight",
    "return", "benchmark_return", "excess_vs_benchmark", "excess_vs_universe",
    "contribution",
    "beta", "beta_estimated", "market_component", "sector_component",
    "specific_component", "sector_peers",
    "max_drawdown",
    "entry_rank", "exit_rank", "rank_change", "still_held",
]


def estimate_beta(
    stock: pd.Series,
    benchmark: pd.Series,
    end,
    window: int = 252,
    min_obs: int = 60,
) -> float | None:
    """
    Beta of daily stock returns to daily benchmark returns, using only
    observations dated on or before `end`.

    The two price series are aligned on their common dates before returns are
    taken, so a missing day in either does not pair returns from different
    days. Returns None when fewer than `min_obs` paired returns are available or
    the benchmark has no variance.
    """
    end = pd.Timestamp(end)
    pair = pd.concat(
        [stock.rename("s"), benchmark.rename("b")], axis=1, join="inner"
    ).dropna()
    pair = pair.loc[:end].tail(window + 1)
    rets = pair.pct_change().dropna()
    if len(rets) < min_obs:
        return None
    var = rets["b"].var()
    if not np.isfinite(var) or var == 0:
        return None
    return float(rets["s"].cov(rets["b"]) / var)


def _max_drawdown(series: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    """
    Worst peak-to-trough fall over the period, measured from the entry price.

    The entry price is included as the first peak, so a stock that fell
    straight away still shows the fall (a returns-based drawdown would start
    its high-water mark after the first day).
    """
    series = series.dropna()
    p0 = _price_at(series, start)
    if p0 is None or p0 == 0:
        return None
    path = series[(series.index > start) & (series.index <= end)]
    values = np.concatenate([[p0], path.to_numpy(dtype=float)])
    peaks = np.maximum.accumulate(values)
    return float((values / peaks - 1).min())


def _rank(ranks: pd.Series | None, ticker: str) -> float:
    if ranks is None or ticker not in ranks.index:
        return np.nan
    return float(ranks[ticker])


def holding_period_review(
    weights: pd.Series,
    prices: pd.DataFrame,
    benchmark: pd.Series,
    start,
    end,
    sectors: dict[str, str] | None = None,
    universe: list[str] | None = None,
    entry_ranks: pd.Series | None = None,
    exit_ranks: pd.Series | None = None,
    next_weights: pd.Series | None = None,
    beta_window: int = 252,
    beta_min_obs: int = 60,
) -> pd.DataFrame:
    """
    Per-holding review of one holding period.

    Parameters
    ----------
    weights : pd.Series
        Ticker -> weight held at `start`. Zero weights are ignored. Weights may
        sum to less than 1 (the rest is cash).
    prices : pd.DataFrame
        Daily prices, one column per ticker. Should cover the holdings, the
        peer universe, and `beta_window` days of history before `start`.
    benchmark : pd.Series
        Daily benchmark level on the same calendar.
    start, end
        Execution dates bounding the period. Non-trading days resolve to the
        nearest available price (last before, else first after).
    sectors : dict, optional
        Ticker -> sector, for the sector component and peer groups.
    universe : list, optional
        Peer universe for the universe and sector comparisons. Defaults to every
        column of `prices`.
    entry_ranks, exit_ranks : pd.Series, optional
        Ticker -> signal rank at the start and end of the period (1 = strongest),
        e.g. a row of ``rankings.rank_history``.
    next_weights : pd.Series, optional
        Weights after the closing rebalance; sets ``still_held``.

    Returns
    -------
    pd.DataFrame
        One row per holding with ``REVIEW_COLUMNS``, sorted by contribution
        (largest first). Return-based columns are NaN where prices are missing,
        so a data gap stays distinguishable from a flat return.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end <= start:
        raise ValueError(f"end ({end.date()}) must be after start ({start.date()})")
    if weights.index.duplicated().any():
        dupes = weights.index[weights.index.duplicated()].unique().tolist()
        raise ValueError(f"Duplicate tickers in weights: {dupes}")

    weights = weights[weights.fillna(0) != 0]
    sectors = sectors or {}
    universe = list(prices.columns) if universe is None else list(universe)

    bench_frame = benchmark.rename("__benchmark__").to_frame()
    r_bench = _period_return(bench_frame, "__benchmark__", start, end)
    r_bench = np.nan if r_bench is None else r_bench

    peer_returns = pd.Series(
        {t: _period_return(prices, t, start, end) for t in universe}, dtype=float
    ).dropna()
    r_universe = peer_returns.mean() if not peer_returns.empty else np.nan

    rows = []
    for ticker, weight in weights.items():
        r = _period_return(prices, ticker, start, end)
        r = np.nan if r is None else r

        beta = None
        if ticker in prices.columns:
            beta = estimate_beta(
                prices[ticker], benchmark, start,
                window=beta_window, min_obs=beta_min_obs,
            )
        beta_estimated = beta is not None
        beta = beta if beta_estimated else 1.0

        sector = sectors.get(ticker, "")
        peers = peer_returns.drop(ticker, errors="ignore")
        if sector:
            peers = peers[[sectors.get(t, "") == sector for t in peers.index]]
        else:
            peers = peers.iloc[0:0]
        r_sector = peers.mean() if not peers.empty else np.nan

        market = beta * r_bench
        sector_comp = r_sector - r_bench
        specific = r - market - (0.0 if np.isnan(sector_comp) else sector_comp)

        entry_rank = _rank(entry_ranks, ticker)
        exit_rank = _rank(exit_ranks, ticker)

        if next_weights is None:
            still_held = np.nan
        else:
            nw = next_weights.get(ticker, 0)
            still_held = bool(pd.notna(nw) and nw != 0)

        mdd = _max_drawdown(prices[ticker], start, end) if ticker in prices.columns else None

        rows.append({
            "ticker": ticker,
            "sector": sector,
            "weight": float(weight),
            "return": r,
            "benchmark_return": r_bench,
            "excess_vs_benchmark": r - r_bench,
            "excess_vs_universe": r - r_universe,
            "contribution": float(weight) * r,
            "beta": beta,
            "beta_estimated": beta_estimated,
            "market_component": market,
            "sector_component": sector_comp,
            "specific_component": specific,
            "sector_peers": len(peers),
            "max_drawdown": np.nan if mdd is None else mdd,
            "entry_rank": entry_rank,
            "exit_rank": exit_rank,
            "rank_change": exit_rank - entry_rank,
            "still_held": still_held,
        })

    if not rows:
        return pd.DataFrame(columns=REVIEW_COLUMNS)

    review = pd.DataFrame(rows, columns=REVIEW_COLUMNS)
    return review.sort_values("contribution", ascending=False, na_position="last").reset_index(drop=True)


def review_summary(review: pd.DataFrame) -> dict:
    """
    Portfolio-level roll-up of a ``holding_period_review`` table.

    ``portfolio_return`` is the sum of contributions over holdings with prices;
    ``n_missing`` says how many holdings were left out, so a partial figure is
    never mistaken for a complete one. The weighted components show how much of
    the period came from the market, sector tilts, and stock-specific moves.
    """
    if review.empty:
        return {"n_holdings": 0}

    valid = review.dropna(subset=["return"])
    w = valid["weight"]
    bench = review["benchmark_return"].iloc[0]
    port = float(valid["contribution"].sum())

    best = valid.loc[valid["contribution"].idxmax(), "ticker"] if not valid.empty else None
    worst = valid.loc[valid["contribution"].idxmin(), "ticker"] if not valid.empty else None

    return {
        "n_holdings": len(review),
        "n_missing": len(review) - len(valid),
        "invested_weight": float(review["weight"].sum()),
        "portfolio_return": port,
        "benchmark_return": float(bench),
        "excess_vs_benchmark": port - float(bench),
        "market_contribution": float((w * valid["market_component"]).sum()),
        "sector_contribution": float((w * valid["sector_component"].fillna(0)).sum()),
        "specific_contribution": float((w * valid["specific_component"]).sum()),
        "hit_rate_vs_benchmark": float((valid["excess_vs_benchmark"] > 0).mean()) if not valid.empty else np.nan,
        "best": best,
        "worst": worst,
    }
