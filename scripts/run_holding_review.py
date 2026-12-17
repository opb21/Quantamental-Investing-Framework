"""
Post-rebalance holding review of the *actual* book, from a Trading 212 export.

Usage:
    python scripts/run_holding_review.py --start 2026-09-29 \
        --entry-run reports/runs/<run that produced the signal you traded> \
        [--end 2026-12-17] [--exit-scores <scores csv>] [--next-weights <weights csv>]

What it does:
    1. Rebuilds holdings at the end of --start (the execution date) from the
       T212 transaction log, and weights them by closing value that day.
    2. Runs analytics.holding_review over --start → --end (default: today).
    3. Adds dividend income separately: yfinance UK prices are price-only, and
       T212 reinvests dividends, so without this the review would understate
       what the book earned.
    4. Writes review.csv and summary.json to reports/reviews/<start>_<end>/.

Peers, sectors and the benchmark come from the entry run's config, i.e. the
universe as it was when the decision was made, not today's.

Assumptions:
    - Start weights use closing prices on the execution date, not fill prices.
    - Dividend reinvestment buys during the period are small and are ignored
      for weighting (the review is buy-and-hold from the start weights); the
      dividends themselves are counted as income.
    - Dividends are counted by payment date in T212, which can differ from the
      ex-date the price reacts to.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analytics.holding_review import holding_period_review, review_summary  # noqa: E402
from src.analytics.rankings import rank_history  # noqa: E402
from src.data.pricing import load_benchmark_yfinance, load_prices_yfinance  # noqa: E402
from src.data.universe import load_sector_map, load_universe  # noqa: E402
from src.io.trading212 import parse_t212_transactions, positions_on  # noqa: E402

BETA_HISTORY_DAYS = 400   # calendar days before start, enough for a 252-day beta


def dividends_per_share(t212_csv: Path, start, end, suffix: str = ".L") -> pd.Series:
    """Sum of dividend per share paid in (start, end], by ticker, in price units (GBX)."""
    raw = pd.read_csv(t212_csv)
    raw.columns = raw.columns.str.strip()
    time_col = next(c for c in raw.columns if c.startswith("Time"))
    div = raw[raw["Action"].str.lower().str.startswith("dividend")].copy()
    div["date"] = pd.to_datetime(div[time_col], errors="coerce").dt.tz_localize(None).dt.normalize()
    div = div[(div["date"] > pd.Timestamp(start)) & (div["date"] <= pd.Timestamp(end))]
    div["ticker"] = div["Ticker"].astype(str).str.strip() + suffix
    return pd.to_numeric(div["Price / share"], errors="coerce").groupby(div["ticker"]).sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="execution date that opened the period")
    ap.add_argument("--end", default=str(pd.Timestamp.today().date()),
                    help="execution date that closes the period (default: today, provisional)")
    ap.add_argument("--entry-run", required=True, help="run dir whose signal was traded at --start")
    ap.add_argument("--exit-scores", help="CSV with Ticker and rank columns for the closing signal")
    ap.add_argument("--next-weights", help="CSV of weights after the closing rebalance (Ticker, weight)")
    ap.add_argument("--t212", default=str(ROOT / "data" / "t212_upload.csv"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "reviews"))
    args = ap.parse_args()

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    entry_run = Path(args.entry_run)
    cfg = yaml.safe_load((entry_run / "config.yaml").read_text())
    ucfg = cfg["universe"]
    suffix = ucfg.get("ticker_suffix", "")
    universe_csv = ROOT / ucfg["file"]

    # ── Holdings at the end of the execution day ─────────────────────────────
    tx = parse_t212_transactions(args.t212, ticker_suffix=suffix)
    shares = positions_on(tx, start)
    if shares.empty:
        sys.exit(f"No positions held at end of {start.date()}")

    universe = load_universe(universe_csv, ucfg.get("ticker_column", "ticker"), suffix)
    sectors = load_sector_map(universe_csv, ucfg.get("ticker_column", "ticker"), "sector", suffix)

    # ── Prices ───────────────────────────────────────────────────────────────
    hist_start = (start - pd.Timedelta(days=BETA_HISTORY_DAYS)).strftime("%Y-%m-%d")
    fetch_end = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")   # yfinance end is exclusive
    tickers = sorted(set(universe) | set(shares.index))
    prices = load_prices_yfinance(tickers, hist_start, fetch_end)
    bench = load_benchmark_yfinance(cfg["benchmark"]["ticker"], hist_start, fetch_end)

    close_at_start = prices.loc[:start].ffill().iloc[-1].reindex(shares.index)
    no_price = close_at_start[close_at_start.isna()].index.tolist()
    if no_price:
        print(f"WARNING: no price at start for {no_price}; excluded from weights")
    value = (shares * close_at_start).dropna()
    weights = value / value.sum()

    # ── Ranks and closing weights ────────────────────────────────────────────
    scores = pd.read_csv(entry_run / "scores.csv", index_col=0, parse_dates=True)
    signal_date = scores.index[scores.index <= start][-1]
    entry_ranks = rank_history(scores).loc[signal_date]

    exit_ranks = None
    if args.exit_scores:
        ex = pd.read_csv(args.exit_scores)
        exit_ranks = ex.set_index("Ticker")["rank"]

    next_weights = None
    if args.next_weights:
        nw = pd.read_csv(args.next_weights)
        next_weights = nw.set_index(nw.columns[0])[nw.columns[1]]

    # ── Review ───────────────────────────────────────────────────────────────
    review = holding_period_review(
        weights, prices, bench, start, end,
        sectors=sectors, universe=universe,
        entry_ranks=entry_ranks, exit_ranks=exit_ranks, next_weights=next_weights,
    )

    dps = dividends_per_share(Path(args.t212), start, end, suffix)
    review["dividend_return"] = (
        review["ticker"].map(dps).fillna(0.0) / review["ticker"].map(close_at_start)
    )
    review["total_return"] = review["return"] + review["dividend_return"]

    summary = review_summary(review)
    summary["dividend_contribution"] = float((review["weight"] * review["dividend_return"]).sum())
    summary["portfolio_total_return"] = summary["portfolio_return"] + summary["dividend_contribution"]
    summary.update({
        "start": str(start.date()), "end": str(end.date()),
        "provisional": args.end == str(pd.Timestamp.today().date()),
        "entry_run": entry_run.name, "entry_signal_date": str(signal_date.date()),
        "benchmark": cfg["benchmark"]["ticker"], "universe_file": ucfg["file"],
        "t212_export": Path(args.t212).name,
    })

    out = Path(args.out) / f"{start.date()}_{end.date()}"
    out.mkdir(parents=True, exist_ok=True)
    review.to_csv(out / "review.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    pd.set_option("display.width", 200)
    cols = ["ticker", "sector", "weight", "return", "dividend_return", "excess_vs_benchmark",
            "contribution", "beta", "market_component", "sector_component",
            "specific_component", "max_drawdown", "entry_rank", "exit_rank", "still_held"]
    print(review[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
