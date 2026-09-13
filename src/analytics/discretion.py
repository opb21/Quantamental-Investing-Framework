"""
Recording and evaluating discretionary departures from the model portfolio.

The model portfolio is the benchmark. A discretionary decision is not "I bought
X" but "I bought X *instead of* Y", so every row carries its own counterfactual
and its contribution is directly attributable:

    contribution = weight x (return of what you bought - return of what you did not)

An empty side means cash: adding a name without dropping one is measured
against a zero return, as is dropping one without a replacement. That is an
approximation — in practice the capital comes from or goes to the rest of the
book — but it is transparent and does not require modelling the funding.

Naming note: ``_apply_overrides`` in run_sweep.py already means *config*
overrides. These are decisions about holdings, hence "discretion".
"""
from pathlib import Path

import pandas as pd

# Controlled vocabulary. Individual decisions are far too few to judge; reason
# codes are what aggregate quickly enough to reveal a pattern ("my deal-risk
# calls help, my valuation calls cost me") long before any single call is
# statistically meaningful.
REASON_CODES = [
    "valuation",
    "deal_risk",
    "governance",
    "fundamentals",
    "data_doubt",
    "conviction",
    "other",
]

DECISION_COLUMNS = [
    "rebalance_date",   # the rebalance this decision applies to
    "run_id",           # pins the counterfactual to a specific model run
    "in_ticker",        # bought instead of out_ticker; blank = funded to cash
    "out_ticker",       # the model name displaced; blank = added from cash
    "model_rank_in",    # where in_ticker ranked at the time
    "model_rank_out",   # where out_ticker ranked at the time
    "reason_code",
    "rationale",
    "notion_url",
    "weight",           # blank = use the caller's default (usually 1/n_positions)
    "recorded_on",      # set once when the row is first saved
    "closed_on",        # blank = still live
]


def empty_decisions() -> pd.DataFrame:
    """An empty ledger with the full schema, so the editor always has columns."""
    return pd.DataFrame({c: pd.Series(dtype="object") for c in DECISION_COLUMNS})


def load_decisions(path: str | Path) -> pd.DataFrame:
    """
    Read the decision ledger, returning an empty one if the file does not exist.

    Missing columns are added rather than raising, so a ledger written by an
    older version still loads.
    """
    p = Path(path)
    if not p.exists():
        return empty_decisions()

    df = pd.read_csv(p, dtype=str).fillna("")
    for col in DECISION_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[DECISION_COLUMNS]


def save_decisions(df: pd.DataFrame, path: str | Path) -> None:
    """Write the ledger, keeping column order stable so diffs stay readable."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col in DECISION_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    out[DECISION_COLUMNS].fillna("").to_csv(p, index=False)


def validate_decisions(
    df: pd.DataFrame,
    universe: list[str] | None = None,
) -> list[str]:
    """
    Return a list of human-readable problems; empty means the ledger is valid.

    Validation is deliberately returned rather than raised so the UI can show
    every problem at once instead of failing on the first.
    """
    errors: list[str] = []
    if df.empty:
        return errors

    known = set(universe or [])
    seen: set[tuple] = set()

    for i, row in df.iterrows():
        label = f"Row {int(i) + 1}"

        date = str(row.get("rebalance_date", "")).strip()
        if not date:
            errors.append(f"{label}: rebalance_date is required.")
        else:
            try:
                pd.Timestamp(date)
            except (ValueError, TypeError):
                errors.append(f"{label}: '{date}' is not a valid date.")

        tin = str(row.get("in_ticker", "")).strip()
        tout = str(row.get("out_ticker", "")).strip()
        if not tin and not tout:
            errors.append(f"{label}: needs an in_ticker, an out_ticker, or both.")
        if tin and tout and tin == tout:
            errors.append(f"{label}: in_ticker and out_ticker are both {tin}.")
        if known:
            for t, side in ((tin, "in_ticker"), (tout, "out_ticker")):
                if t and t not in known:
                    errors.append(f"{label}: {side} '{t}' is not in the universe.")

        reason = str(row.get("reason_code", "")).strip()
        if reason and reason not in REASON_CODES:
            errors.append(
                f"{label}: reason_code '{reason}' is not one of {', '.join(REASON_CODES)}."
            )

        if not str(row.get("rationale", "")).strip():
            # The rationale is the whole point of the exercise, so this is an
            # error rather than a warning.
            errors.append(f"{label}: rationale is required — record why, before the outcome.")

        key = (date, tin, tout)
        if key in seen:
            errors.append(f"{label}: duplicates an earlier row ({date} {tin or '-'}/{tout or '-'}).")
        seen.add(key)

    return errors


def _price_at(series: pd.Series, when: pd.Timestamp) -> float | None:
    """
    Price on `when`, falling back to the last observation before it and then
    to the first observation after it.

    The forward fallback matters: rebalance dates are month-ends, which are
    routinely not trading days (31 August 2026 was a UK bank holiday), and a
    price series fetched from the rebalance date therefore starts *after* it.
    Executing at the next available price is also what happens in practice.
    """
    if series.empty:
        return None

    at_or_before = series.loc[:when]
    if not at_or_before.empty:
        return float(at_or_before.iloc[-1])

    at_or_after = series.loc[when:]
    if not at_or_after.empty:
        return float(at_or_after.iloc[0])

    return None


def _period_return(
    prices: pd.DataFrame,
    ticker: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> float | None:
    """
    Price return between two dates. Returns None when the ticker or either
    endpoint is unavailable, so the caller can distinguish "no position" from
    "no data".
    """
    if not ticker or ticker not in prices.columns:
        return None

    series = prices[ticker].dropna()
    p0 = _price_at(series, start)
    p1 = _price_at(series, end)
    if p0 is None or p1 is None or p0 == 0:
        return None
    return p1 / p0 - 1


def decision_attribution(
    decisions: pd.DataFrame,
    prices: pd.DataFrame,
    as_of=None,
    default_weight: float = 0.10,
) -> pd.DataFrame:
    """
    Contribution of each decision, in portfolio percentage points.

    Each decision runs from its rebalance_date until ``closed_on`` if set,
    otherwise until ``as_of`` (default: the last date in ``prices``).

    Parameters
    ----------
    decisions : pd.DataFrame
        Ledger rows, as produced by load_decisions().
    prices : pd.DataFrame
        Daily prices covering every ticker referenced, columns = tickers.
    as_of : date-like, optional
        End of the evaluation window for still-live decisions.
    default_weight : float
        Position weight used when a row does not specify one — normally
        1 / n_positions for the model portfolio.

    Returns
    -------
    pd.DataFrame
        One row per decision with return_in, return_out, weight and
        contribution. contribution is NaN when a needed price is missing,
        rather than silently counting the leg as zero.
    """
    if decisions.empty:
        return pd.DataFrame(
            columns=[
                "rebalance_date", "in_ticker", "out_ticker", "reason_code",
                "days_held", "return_in", "return_out", "weight", "contribution",
            ]
        )

    end_default = pd.Timestamp(as_of) if as_of is not None else (
        prices.index[-1] if len(prices) else None
    )

    rows = []
    for _, row in decisions.iterrows():
        try:
            start = pd.Timestamp(str(row.get("rebalance_date", "")).strip())
        except (ValueError, TypeError):
            continue

        closed = str(row.get("closed_on", "")).strip()
        try:
            end = pd.Timestamp(closed) if closed else end_default
        except (ValueError, TypeError):
            end = end_default
        if end is None:
            continue

        tin = str(row.get("in_ticker", "")).strip()
        tout = str(row.get("out_ticker", "")).strip()

        raw_w = str(row.get("weight", "")).strip()
        try:
            weight = float(raw_w) if raw_w else default_weight
        except ValueError:
            weight = default_weight

        r_in = _period_return(prices, tin, start, end)
        r_out = _period_return(prices, tout, start, end)

        # An empty side is cash, which returns zero. A named side with no price
        # data is a gap, and must not be silently treated as cash.
        leg_in = 0.0 if not tin else r_in
        leg_out = 0.0 if not tout else r_out
        contribution = (
            weight * (leg_in - leg_out)
            if leg_in is not None and leg_out is not None
            else float("nan")
        )

        rows.append({
            "rebalance_date": start.date(),
            "in_ticker": tin,
            "out_ticker": tout,
            "reason_code": str(row.get("reason_code", "")).strip(),
            "days_held": (end - start).days,
            "return_in": r_in,
            "return_out": r_out,
            "weight": weight,
            "contribution": contribution,
        })

    return pd.DataFrame(rows)


def attribution_by_reason(attribution: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate contributions by reason code — the level at which a pattern is
    likely to emerge first.
    """
    if attribution.empty or "reason_code" not in attribution.columns:
        return pd.DataFrame(columns=["reason_code", "decisions", "hit_rate", "total_contribution"])

    valid = attribution.dropna(subset=["contribution"])
    if valid.empty:
        return pd.DataFrame(columns=["reason_code", "decisions", "hit_rate", "total_contribution"])

    grouped = valid.groupby(valid["reason_code"].replace("", "unspecified"))
    return (
        pd.DataFrame({
            "decisions": grouped["contribution"].size(),
            "hit_rate": grouped["contribution"].apply(lambda s: (s > 0).mean()),
            "total_contribution": grouped["contribution"].sum(),
        })
        .reset_index()
        .rename(columns={"index": "reason_code"})
        .sort_values("total_contribution", ascending=False)
    )
