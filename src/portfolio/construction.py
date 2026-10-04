import numpy as np
import pandas as pd

from src.data.pricing import FREQ_MAP as _FREQ_MAP


def select_top_n(scores: pd.DataFrame, n: int) -> pd.DataFrame:
    """Boolean selection matrix True for selected tickers at each date."""
    return scores.rank(axis=1, ascending=False, method="first") <= n


def equal_weight(selection: pd.DataFrame) -> pd.DataFrame:
    """Convert selection matrix to weights that sum to 1 per date (or 0 if none)."""
    counts = selection.sum(axis=1)
    return selection.div(counts, axis=0).fillna(0.0)


def inverse_vol_weight(
    selection: pd.DataFrame,
    asset_returns: pd.DataFrame,
    window: int = 252,
) -> pd.DataFrame:
    """
    Convert selection matrix to inverse-volatility weights.

    Each selected ticker's weight is proportional to 1/σ, where σ is its
    trailing standard deviation over the last `window` observations of
    `asset_returns`. High-vol stocks receive smaller allocations.

    `asset_returns` may be at any frequency (daily or monthly). `window`
    should be expressed in the same frequency (e.g. 252 for one year of
    daily returns, 12 for one year of monthly returns). Using daily returns
    produces more stable vol estimates due to the larger sample size.

    Slicing uses date-based lookup (.loc[:date]) so that the function is
    correct regardless of whether asset_returns and selection share the
    same index frequency.

    Falls back to equal weight when there is insufficient return history or
    all selected tickers have zero/NaN volatility. No lookahead.
    """
    result = pd.DataFrame(0.0, index=selection.index, columns=selection.columns)

    for date in selection.index:
        cols = selection.columns[selection.loc[date]].tolist()
        if not cols:
            continue

        # Slice by date: last `window` observations up to and including `date`
        ret_window = asset_returns.loc[:date, cols].iloc[-window:].dropna(axis=1)

        # Need at least 2 observations to estimate vol; fall back to equal weight
        if ret_window.shape[0] < 2 or ret_window.empty:
            result.loc[date, cols] = 1.0 / len(cols)
            continue

        vols = ret_window.std().replace(0, np.nan).dropna()

        if vols.empty:
            result.loc[date, cols] = 1.0 / len(cols)
            continue

        inv_vols = 1.0 / vols
        weights = inv_vols / inv_vols.sum()
        result.loc[date, weights.index] = weights.values

    return result


def momentum_inv_vol_weight(
    selection: pd.DataFrame,
    scores: pd.DataFrame,
    asset_returns: pd.DataFrame,
    window: int = 252,
) -> pd.DataFrame:
    """
    Weight proportional to momentum rank × inverse volatility.

    For each selected ticker:
        composite_i = rank_i * (1 / σ_i)
    where rank_i is the cross-sectional momentum rank among selected tickers
    (1 = weakest, n = strongest) and σ_i is the trailing standard deviation
    over the last `window` observations of `asset_returns`.

    Using rank avoids negative composite values when some tickers have
    negative absolute momentum.

    `asset_returns` may be at any frequency; `window` must match that
    frequency (e.g. 252 for daily, 12 for monthly). Slicing uses date-based
    lookup so the function is correct across mismatched index frequencies.

    Falls back to equal weight when there is insufficient history or all
    selected tickers have zero/NaN volatility. No lookahead.
    """
    result = pd.DataFrame(0.0, index=selection.index, columns=selection.columns)

    for date in selection.index:
        cols = selection.columns[selection.loc[date]].tolist()
        if not cols:
            continue

        # Cross-sectional momentum rank among selected tickers (1 = weakest, n = strongest)
        s = scores.loc[date, cols] if date in scores.index else pd.Series(dtype=float)
        ranks = s.rank(method="average") if not (s.empty or s.isna().all()) else pd.Series(1.0, index=cols)

        # Trailing volatility — date-based slice, frequency-agnostic
        ret_window = asset_returns.loc[:date, cols].iloc[-window:].dropna(axis=1)
        if ret_window.shape[0] < 2 or ret_window.empty:
            result.loc[date, cols] = 1.0 / len(cols)
            continue

        vols = ret_window.std().replace(0, np.nan).dropna()
        if vols.empty:
            result.loc[date, cols] = 1.0 / len(cols)
            continue

        common = ranks.index.intersection(vols.index)
        if common.empty:
            result.loc[date, cols] = 1.0 / len(cols)
            continue

        composite = ranks[common] * (1.0 / vols[common])
        weights = composite / composite.sum()
        result.loc[date, weights.index] = weights.values

    return result


def apply_sector_cap(
    weights: pd.DataFrame,
    sector_map: dict[str, str],
    cap: float,
) -> pd.DataFrame:
    """Cap any single sector's total weight to `cap` and renormalise.

    Tickers absent from sector_map are grouped as "Unknown" and are also
    subject to the cap. Uses a "freeze and redistribute" approach: once a
    sector is capped its tickers are frozen and freed weight flows only to
    uncapped tickers. This converges in O(number of sectors) iterations and
    correctly handles cascading caps (capping one sector pushes another over).
    """
    tickers = weights.columns.tolist()
    sectors: dict[str, list[str]] = {}
    for t in tickers:
        s = sector_map.get(t, "Unknown")
        sectors.setdefault(s, []).append(t)

    result = weights.copy()
    for date in result.index:
        row = result.loc[date].copy()
        if row.sum() == 0:
            continue
        row = row / row.sum()

        frozen: set[str] = set()
        for _ in range(len(sectors) + 1):
            over_cap = {
                s: s_tickers for s, s_tickers in sectors.items()
                if row[s_tickers].sum() > cap + 1e-8
            }
            if not over_cap:
                break

            freed = 0.0
            for s_tickers in over_cap.values():
                sector_wt = row[s_tickers].sum()
                freed += sector_wt - cap
                row[s_tickers] *= cap / sector_wt
                frozen.update(s_tickers)

            free_tickers = [t for t in row.index if t not in frozen]
            free_wt = float(row[free_tickers].sum()) if free_tickers else 0.0
            if free_wt > 1e-10:
                row[free_tickers] *= (free_wt + freed) / free_wt

        total = row.sum()
        if total > 0:
            row /= total
        result.loc[date] = row
    return result


def _rebalance_positions(
    index: pd.DatetimeIndex,
    rebalance: str = "Q",
    offset_months: int = 0,
) -> list[int]:
    """
    Integer positions of ``index`` that fall at the end of a rebalance period.

    Resampling returns period-*end* labels (a quarterly resample yields
    month-end dates), which only coincide with the signal grid when that grid
    is itself month-end. A signal sampled mid-month would find none of those
    labels in its index, so reindexing onto them yields all-NaN. Selecting
    positions instead keeps this correct for any sampling grid.

    ``offset_months`` shifts the schedule, which is how staggered tranches
    rebalance a fixed number of months away from the standard period end. Only
    the labels are shifted; the row values are untouched, so no lookahead is
    introduced.
    """
    freq = _FREQ_MAP.get(rebalance, rebalance)
    shifted = index - pd.DateOffset(months=offset_months) if offset_months else index
    positions = pd.Series(range(len(index)), index=shifted)

    last_in_period = positions.resample(freq).last().dropna()
    if last_in_period.empty:
        return []

    # Drop a trailing period that has not finished. Its final row is only the
    # latest signal so far, not the period's last word, and rebalancing on it
    # would fire mid-period — the same error drop_incomplete_period() guards
    # against for prices.
    horizon = shifted.max()
    complete = last_in_period[last_in_period.index <= horizon]
    return sorted(complete.astype(int).tolist())


def rebalance_weights(weights: pd.DataFrame, rebalance: str = "Q") -> pd.DataFrame:
    """Hold weights constant between rebalance dates (quarterly by default)."""
    # Keep only the last weight observation in each rebalance period, then
    # forward-fill across the full signal index.
    positions = _rebalance_positions(weights.index, rebalance)
    if not positions:
        return weights
    return weights.iloc[positions].reindex(weights.index).ffill()


def staggered_rebalance_weights(
    weights: pd.DataFrame,
    rebalance: str = "Q",
    n_tranches: int = 3,
) -> pd.DataFrame:
    """
    Reduce rebalance timing risk by averaging N staggered tranches.

    Each tranche rebalances at a 1-month offset from the previous. For
    n_tranches=3 with quarterly rebalancing:
      Tranche 0 rebalances Mar, Jun, Sep, Dec  (standard Q-end)
      Tranche 1 rebalances Apr, Jul, Oct, Jan  (Q-end + 1 month)
      Tranche 2 rebalances May, Aug, Nov, Feb  (Q-end + 2 months)

    Each tranche uses the signal available at its own rebalance date —
    no lookahead. The portfolio is the equal-weight average of all tranches.

    n_tranches=1 returns identical results to rebalance_weights().

    Note: n_tranches > months-in-rebalance-period (e.g. 4 tranches with
    quarterly = 3 months) produces overlapping offsets; mathematically
    valid but weights some months more than others.
    """
    if n_tranches == 1:
        return rebalance_weights(weights, rebalance=rebalance)

    tranche_list = []

    for offset in range(n_tranches):
        # Each tranche rebalances `offset` months away from the standard
        # period end. Positions are resolved on the shifted schedule but read
        # from the original rows, so no lookahead is introduced.
        positions = _rebalance_positions(weights.index, rebalance, offset_months=offset)
        if not positions:
            tranche_list.append(weights)
            continue
        tranche = weights.iloc[positions].reindex(weights.index).ffill()
        tranche_list.append(tranche)

    blended = sum(tranche_list) / n_tranches
    return blended.fillna(0.0)