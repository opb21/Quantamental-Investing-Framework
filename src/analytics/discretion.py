"""
Recording and evaluating discretionary departures from the model portfolio.

The model portfolio is the benchmark. A divergence is a **group**: a set of
names kept or added that the model did not hold, against a set of model names
skipped or sold. Attribution nets across the group rather than pairing names
one-to-one, because that is how the decision is actually made — "I kept these
three and skipped those three", not "I bought PAF *because of* SCT".

    group contribution = weight x (sum of include returns - sum of exclude returns)

Each ticker still carries its own reason code and rationale, since that is
where the reasoning lives and what aggregates into a usable pattern. A
one-for-one swap is just a group with a single name on each side, so the
pairwise case is a special case rather than a separate mechanism.

Naming note: ``_apply_overrides`` in run_sweep.py already means *config*
overrides. These are decisions about holdings, hence "discretion".
"""
from pathlib import Path

import pandas as pd

# Controlled vocabulary. Individual decisions are far too few to judge;
# reason codes are what aggregate quickly enough to reveal a pattern ("my
# macro calls help, my valuation calls cost me") long before any single
# decision is statistically meaningful.
REASON_CODES = [
    "macro",            # thematic or top-down exposure the model cannot see
    "fundamentals",     # business quality, structural threat to the industry
    "valuation",
    "governance",       # accounting, board, disclosure concerns
    "deal_risk",        # takeover or corporate-action payoff skew
    "concentration",    # avoiding correlated or duplicated exposure
    "turnover",         # avoiding a round trip for a marginal ranking gain
    "signal_timing",    # the signal looks stale or mis-timed for this name
    "data_doubt",       # the model's inputs look wrong for this name
    "conviction",       # judgement with no more specific category
    "other",
]

SIDES = ["include", "exclude"]

DECISION_COLUMNS = [
    "rebalance_date",   # the model's signal date — pins the counterfactual
    "executed_on",      # when the trade actually happened; blank = rebalance_date
    "run_id",           # pins the counterfactual to a specific model run
    "group_id",         # rows sharing one net against each other as a basket
    "side",             # include = held against the model; exclude = skipped
    "ticker",
    "model_rank",       # where the model ranked it at the time
    "reason_code",
    "rationale",
    "notion_url",
    "weight",           # blank = the caller's default (usually 1/n_positions)
    "recorded_on",      # stamped on first save
    "closed_on",        # blank = still live
]


def measurement_start(row) -> pd.Timestamp | None:
    """
    When a decision's clock starts: ``executed_on`` if set, else
    ``rebalance_date``.

    These are routinely different. The model's signal is dated to its
    rebalance, but the trade happens whenever you get to it — a month later is
    not unusual. Measuring from the signal date would credit or charge the
    decision with price action over a period the position was not held, so the
    window has to start at execution. The model counterfactual is measured
    from the same date, keeping the comparison like-for-like.
    """
    for field in ("executed_on", "rebalance_date"):
        raw = str(row.get(field, "")).strip()
        if raw:
            try:
                return pd.Timestamp(raw)
            except (ValueError, TypeError):
                continue
    return None


def empty_decisions() -> pd.DataFrame:
    """An empty ledger with the full schema, so the editor always has columns."""
    return pd.DataFrame({c: pd.Series(dtype="object") for c in DECISION_COLUMNS})


def load_decisions(path: str | Path) -> pd.DataFrame:
    """
    Read the decision ledger, returning an empty one if the file does not exist.

    Ledgers written against the earlier pairwise schema (in_ticker/out_ticker)
    are converted on read: each side becomes its own row, sharing a group_id so
    the pair still nets together.
    """
    p = Path(path)
    if not p.exists():
        return empty_decisions()

    df = pd.read_csv(p, dtype=str).fillna("")

    if "in_ticker" in df.columns or "out_ticker" in df.columns:
        df = _migrate_pairwise(df)

    for col in DECISION_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[DECISION_COLUMNS]


def _migrate_pairwise(df: pd.DataFrame) -> pd.DataFrame:
    """Expand the old one-row-per-swap layout into one row per ticker."""
    rows = []
    for i, row in df.iterrows():
        gid = str(row.get("group_id", "")).strip() or f"{row.get('rebalance_date', '')}-p{i + 1}"
        for side, tcol, rcol in (
            ("include", "in_ticker", "model_rank_in"),
            ("exclude", "out_ticker", "model_rank_out"),
        ):
            ticker = str(row.get(tcol, "")).strip()
            if not ticker:
                continue
            rows.append({
                "rebalance_date": row.get("rebalance_date", ""),
                "run_id": row.get("run_id", ""),
                "group_id": gid,
                "side": side,
                "ticker": ticker,
                "model_rank": row.get(rcol, ""),
                "reason_code": row.get("reason_code", ""),
                "rationale": row.get("rationale", ""),
                "notion_url": row.get("notion_url", ""),
                "weight": row.get("weight", ""),
                "recorded_on": row.get("recorded_on", ""),
                "closed_on": row.get("closed_on", ""),
            })
    return pd.DataFrame(rows) if rows else empty_decisions()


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

    Problems are returned rather than raised so the UI can show every one at
    once instead of failing on the first.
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

        executed = str(row.get("executed_on", "")).strip()
        if executed:
            try:
                if date and pd.Timestamp(executed) < pd.Timestamp(date):
                    errors.append(
                        f"{label}: executed_on ({executed}) is before the signal date ({date})."
                    )
            except (ValueError, TypeError):
                errors.append(f"{label}: executed_on '{executed}' is not a valid date.")

        ticker = str(row.get("ticker", "")).strip()
        if not ticker:
            errors.append(f"{label}: ticker is required.")
        elif known and ticker not in known:
            errors.append(f"{label}: ticker '{ticker}' is not in the universe.")

        side = str(row.get("side", "")).strip()
        if side not in SIDES:
            errors.append(f"{label}: side must be 'include' or 'exclude', got '{side}'.")

        reason = str(row.get("reason_code", "")).strip()
        if reason and reason not in REASON_CODES:
            errors.append(
                f"{label}: reason_code '{reason}' is not one of {', '.join(REASON_CODES)}."
            )

        if not str(row.get("rationale", "")).strip():
            # The rationale is the whole point of the exercise.
            errors.append(f"{label}: rationale is required — record why, before the outcome.")

        key = (date, str(row.get("group_id", "")).strip(), ticker)
        if key in seen:
            errors.append(f"{label}: {ticker} appears twice in the same group.")
        seen.add(key)

    # A ticker on both sides of one group is contradictory.
    if not df.empty and {"group_id", "ticker", "side"} <= set(df.columns):
        grouped = df.groupby([df["group_id"].astype(str), df["ticker"].astype(str)])["side"]
        for (gid, ticker), sides in grouped:
            if len(set(s.strip() for s in sides)) > 1:
                errors.append(f"Group '{gid}': {ticker} is both an include and an exclude.")

    return errors


def _price_at(series: pd.Series, when: pd.Timestamp) -> float | None:
    """
    Price on `when`, falling back to the last observation before it and then
    to the first observation after it.

    The forward fallback matters: rebalance dates are month-ends, which are
    routinely not trading days (31 August 2026 was a UK bank holiday), so a
    series fetched from the rebalance date starts *after* it. Executing at the
    next available price is also what happens in practice.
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
    Price return between two dates. None when the ticker or either endpoint is
    unavailable, so a data gap stays distinguishable from a flat return.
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
    Per-ticker view of every recorded decision.

    ``contribution`` is the ticker's return relative to the mean of its whole
    group, signed by side: an include that beat the group average helped, an
    exclude that beat it hurt (you were wrong to skip it). Defined this way the
    per-ticker figures sum to the group total for a balanced group, and the
    one-for-one case reduces to weight x (r_in - r_out) / 2 per side, which
    sums to the familiar pairwise result.

    ``weighted_return`` is simply weight x return, signed by side — what the
    name added to or cost the book in isolation, with no counterfactual.

    Returns
    -------
    pd.DataFrame
        One row per decision. ``asset_return`` is NaN where a price was
        unavailable, and ``contribution`` is NaN for every row of a group that
        contains such a gap, since the group mean would be unreliable.
    """
    cols = [
        "rebalance_date", "group_id", "side", "ticker", "reason_code",
        "days_held", "asset_return", "weight", "weighted_return", "contribution",
    ]
    if decisions.empty:
        return pd.DataFrame(columns=cols)

    end_default = pd.Timestamp(as_of) if as_of is not None else (
        prices.index[-1] if len(prices) else None
    )

    rows = []
    for _, row in decisions.iterrows():
        start = measurement_start(row)
        if start is None:
            continue

        closed = str(row.get("closed_on", "")).strip()
        try:
            end = pd.Timestamp(closed) if closed else end_default
        except (ValueError, TypeError):
            end = end_default
        if end is None:
            continue

        ticker = str(row.get("ticker", "")).strip()
        side = str(row.get("side", "")).strip()
        sign = 1.0 if side == "include" else -1.0

        raw_w = str(row.get("weight", "")).strip()
        try:
            weight = float(raw_w) if raw_w else default_weight
        except ValueError:
            weight = default_weight

        r = _period_return(prices, ticker, start, end)

        rows.append({
            "rebalance_date": start.date(),
            "group_id": str(row.get("group_id", "")).strip() or str(start.date()),
            "side": side,
            "ticker": ticker,
            "reason_code": str(row.get("reason_code", "")).strip(),
            "days_held": (end - start).days,
            "asset_return": r,
            "weight": weight,
            "weighted_return": sign * weight * r if r is not None else float("nan"),
            "_sign": sign,
        })

    att = pd.DataFrame(rows)
    if att.empty:
        return pd.DataFrame(columns=cols)

    # Contribution is measured against the group mean, so a group with any
    # missing price yields NaN throughout rather than a mean built on a hole.
    att["contribution"] = float("nan")
    for gid, grp in att.groupby("group_id"):
        if grp["asset_return"].isna().any():
            continue
        group_mean = grp["asset_return"].mean()
        att.loc[grp.index, "contribution"] = (
            grp["_sign"] * grp["weight"] * (grp["asset_return"] - group_mean)
        )

    return att[cols]


def group_summary(attribution: pd.DataFrame) -> pd.DataFrame:
    """
    Net effect of each divergence group.

    ``net_contribution`` is weight x (sum of include returns - sum of exclude
    returns): the honest basket swap, with any size imbalance implicitly funded
    from cash at a zero return. ``balanced`` flags whether the group has equal
    numbers of includes and excludes — when it does, the per-ticker
    contributions in ``decision_attribution`` sum to this figure.
    """
    cols = ["group_id", "rebalance_date", "n_include", "n_exclude", "balanced",
            "include_return", "exclude_return", "net_contribution"]
    if attribution.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for gid, grp in attribution.groupby("group_id"):
        inc = grp[grp["side"] == "include"]
        exc = grp[grp["side"] == "exclude"]
        weight = float(grp["weight"].iloc[0])

        if grp["asset_return"].isna().any():
            net = float("nan")
            inc_r = exc_r = float("nan")
        else:
            inc_r = float(inc["asset_return"].mean()) if not inc.empty else 0.0
            exc_r = float(exc["asset_return"].mean()) if not exc.empty else 0.0
            net = weight * (inc["asset_return"].sum() - exc["asset_return"].sum())

        rows.append({
            "group_id": gid,
            "rebalance_date": grp["rebalance_date"].iloc[0],
            "n_include": len(inc),
            "n_exclude": len(exc),
            "balanced": len(inc) == len(exc),
            "include_return": inc_r,
            "exclude_return": exc_r,
            "net_contribution": net,
        })

    return pd.DataFrame(rows)[cols].sort_values("rebalance_date")


def book_divergence(
    model_weights: pd.Series,
    decisions: pd.DataFrame,
    prices: pd.DataFrame,
    as_of=None,
    rebalance_date=None,
) -> pd.DataFrame:
    """
    Exact decomposition of actual book return minus model book return.

    The basket view in ``group_summary`` answers "were the names I swapped
    better than the names I skipped". It does not capture a change in the
    *number* of positions: holding eleven equally weighted names instead of
    ten dilutes every retained holding from 10% to 9.09%, which has its own
    effect on return regardless of whether the swaps were good.

    This computes the whole difference from first principles:

        divergence = sum over all tickers of (actual weight - model weight) x return

    which is exact for any position count, any imbalance between includes and
    excludes, and any dilution of retained names. Retained holdings appear
    with a small negative weight difference when the book was scaled up, so
    the cost of widening is explicit rather than assumed away.

    The actual book is reconstructed as: the model's holdings, less excluded
    tickers, plus included tickers — equally weighted across whatever that
    leaves.

    Parameters
    ----------
    model_weights : pd.Series
        The model's target weights at the rebalance, indexed by ticker.
    decisions : pd.DataFrame
        Ledger rows for the rebalance in question.
    prices : pd.DataFrame
        Daily prices covering every ticker involved.
    as_of : date-like, optional
        End of the measurement window (default: last date in ``prices``).
    rebalance_date : date-like, optional
        Start of the window. Defaults to the earliest rebalance_date in
        ``decisions``.

    Returns
    -------
    pd.DataFrame
        One row per ticker with role, weight_model, weight_actual,
        weight_diff, asset_return and contribution. contribution sums to the
        total divergence in portfolio percentage points.
    """
    cols = ["ticker", "role", "weight_model", "weight_actual", "weight_diff",
            "asset_return", "contribution"]
    if decisions.empty or model_weights is None or model_weights.empty:
        return pd.DataFrame(columns=cols)

    if rebalance_date is None:
        # Earliest execution date, not signal date — the book only diverges
        # from the model once the trades are actually done.
        starts = [s for s in (measurement_start(r) for _, r in decisions.iterrows()) if s]
        if not starts:
            return pd.DataFrame(columns=cols)
        rebalance_date = min(starts)
    start = pd.Timestamp(rebalance_date)
    end = pd.Timestamp(as_of) if as_of is not None else (
        prices.index[-1] if len(prices) else None
    )
    if end is None:
        return pd.DataFrame(columns=cols)

    model_held = model_weights[model_weights > 0]
    sides = decisions.set_index(decisions["ticker"].astype(str).str.strip())["side"]
    includes = [t for t, s in sides.items() if str(s).strip() == "include"]
    excludes = [t for t, s in sides.items() if str(s).strip() == "exclude"]

    actual = [t for t in model_held.index if t not in excludes]
    actual += [t for t in includes if t not in actual]
    w_actual = (1.0 / len(actual)) if actual else 0.0

    rows = []
    for ticker in sorted(set(model_held.index) | set(actual)):
        wm = float(model_held.get(ticker, 0.0))
        wa = w_actual if ticker in actual else 0.0
        if ticker in includes:
            role = "include"
        elif ticker in excludes:
            role = "exclude"
        else:
            role = "retained"

        r = _period_return(prices, ticker, start, end)
        diff = wa - wm
        rows.append({
            "ticker": ticker,
            "role": role,
            "weight_model": wm,
            "weight_actual": wa,
            "weight_diff": diff,
            "asset_return": r,
            "contribution": diff * r if r is not None else float("nan"),
        })

    return pd.DataFrame(rows)[cols]


def attribution_by_reason(attribution: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-ticker contributions by reason code — the level at which a
    pattern can emerge while individual decisions are still pure noise.
    """
    cols = ["reason_code", "decisions", "hit_rate", "total_contribution"]
    if attribution.empty or "reason_code" not in attribution.columns:
        return pd.DataFrame(columns=cols)

    valid = attribution.dropna(subset=["contribution"])
    if valid.empty:
        return pd.DataFrame(columns=cols)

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
