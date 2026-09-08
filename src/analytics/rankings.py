"""
Signal rank history and cohort rank migration.

Turnover is a summary statistic; it says a portfolio changed but not why. These
functions expose the underlying movement — where a set of stocks ranked at each
rebalance, and how far they travelled between them — so a full portfolio
turnover can be read as either genuine signal rotation or a handful of names
being filtered out.

All functions are pure and operate on saved run artifacts (scores, weights).
"""
import pandas as pd


def rank_history(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Cross-sectional rank of every score, 1 = strongest signal.

    Ties share the lower rank (method="min"), which reads more naturally in a
    table than the arbitrary tie-breaking used for selection. NaN scores stay
    NaN rather than ranking last: a ticker that was filtered out, or has too
    little history, has no rank, and conflating that with "ranked worst" would
    misrepresent why it left the portfolio.
    """
    return scores.rank(axis=1, ascending=False, method="min", na_option="keep")


def rebalance_dates(weights: pd.DataFrame) -> pd.DatetimeIndex:
    """
    Dates on which target weights actually changed.

    The first invested date counts as a rebalance — it is the initial buy-in,
    which a diff alone would miss.
    """
    w = weights.fillna(0.0)
    changed = w.diff().abs().sum(axis=1) > 1e-6

    invested = w.abs().sum(axis=1) > 0
    if invested.any():
        changed.loc[invested.idxmax()] = True

    return changed[changed].index


def cohort_at(weights: pd.DataFrame, date) -> list[str]:
    """
    Tickers holding a non-zero target weight on `date`.

    Falls back to the most recent prior date when `date` is not in the index,
    so a rebalance date taken from another frequency still resolves.
    """
    w = weights.fillna(0.0)
    date = pd.Timestamp(date)

    if date not in w.index:
        prior = w.index[w.index <= date]
        if len(prior) == 0:
            return []
        date = prior[-1]

    row = w.loc[date]
    return sorted(row[row > 0].index.tolist())


def top_n_at(scores: pd.DataFrame, date, n: int) -> list[str]:
    """
    The `n` highest-scoring tickers on `date`, best first.

    Lets a cohort be widened past the portfolio itself, so the names ranked
    just outside it — the ones a small signal move would pull in — can be read
    alongside the holdings.

    Falls back to the most recent prior date when `date` is not in the index,
    matching cohort_at(). Tickers with no score are excluded rather than
    ranked last.
    """
    date = pd.Timestamp(date)
    pos = scores.index.get_indexer([date], method="ffill")[0]
    if pos == -1:
        return []
    row = scores.iloc[pos].dropna()
    return row.sort_values(ascending=False).head(max(int(n), 0)).index.tolist()


def cohort_rank_table(
    scores: pd.DataFrame,
    cohort: list[str],
    periods,
    values: str = "rank",
) -> pd.DataFrame:
    """
    Rank (or score) of each ticker in `cohort` at each date in `periods`.

    Parameters
    ----------
    scores : pd.DataFrame
        Signal scores, dates x tickers.
    cohort : list[str]
        Tickers to report on — typically the portfolio held at some rebalance.
    periods : sequence of dates
        Columns of the resulting table, in the order given.
    values : {"rank", "score"}
        Whether cells hold cross-sectional rank (1 = best) or the raw score.

    Returns
    -------
    pd.DataFrame
        Indexed by ticker (cohort order preserved), one column per period.
        NaN where the ticker had no score at that date.
    """
    if values not in ("rank", "score"):
        raise ValueError(f"values must be 'rank' or 'score', got {values!r}")

    source = rank_history(scores) if values == "rank" else scores

    periods = [pd.Timestamp(p) for p in periods]
    # Resolve each requested date onto the last available observation at or
    # before it, so periods drawn from a different frequency still line up.
    positions = source.index.get_indexer(periods, method="ffill")

    table = pd.DataFrame(index=list(cohort), columns=periods, dtype=float)
    for period, pos in zip(periods, positions):
        if pos == -1:
            continue
        row = source.iloc[pos]
        table[period] = row.reindex(table.index).values

    return table


def rank_change(table: pd.DataFrame) -> pd.Series:
    """
    Improvement in rank between the last two columns of a rank table.

    Positive means the stock moved up (its rank number fell). NaN where either
    period has no rank, since a move cannot be measured against an absence.
    """
    if table.shape[1] < 2:
        return pd.Series(float("nan"), index=table.index)
    return table.iloc[:, -2] - table.iloc[:, -1]
