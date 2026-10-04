"""
How much of the backtest result depends on *when* in the month you rebalance?

Month-end rebalancing is a convention. A strategy sampled on the 15th holds a
different portfolio from one sampled on the 31st, even though neither date is
more correct. The spread of outcomes across those arbitrary choices is
"rebalance timing luck" (Hoffstein, Sibears & Faber, 2019), and it is a direct
measure of how much of a backtest is specification rather than signal.

Two dimensions are varied:

``sample_day``
    The calendar day of the month the signal is sampled on. Answers "would I
    have held the same names had I looked a fortnight later?"

``anchor``
    Which months a quarterly rebalance lands in. A quarterly cycle has three
    distinct anchors (Feb/May/Aug/Nov, Mar/Jun/Sep/Dec, Jan/Apr/Jul/Oct);
    further anchors repeat the same schedule.

Interpretation: a genuine edge should survive any of these choices, so the
*level* should be similar across variants. The dispersion does not vanish with
a longer sample — it shrinks slowly, and is proportional to turnover — so a
wide spread is a warning that the headline number was partly a lucky draw.
The standard remedy is overlapping portfolios, already available here as
``portfolio.n_tranches``.
"""
import copy
from pathlib import Path

import pandas as pd
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Three distinct schedules for a quarterly rebalance.
QUARTERLY_ANCHORS = ["QE-AUG", "QE-SEP", "QE-OCT"]

# Spread across the month; 31 resolves to the last session of each month.
SAMPLE_DAYS = [7, 15, 22, 31]

_METRICS = [
    "CAGR", "Volatility", "Sharpe", "Sortino", "MaxDrawdown",
    "AvgTurnover", "ExcessCAGR", "InformationRatio",
]


def run_timing_sensitivity(
    config_path: str | Path,
    sample_days: list[int] | None = None,
    anchors: list[str] | None = None,
    log_runs: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run the pipeline across rebalance-timing variants and collect metrics.

    Daily prices and volume are downloaded once and re-resampled per variant,
    since the monthly grid is the thing being varied.

    Parameters
    ----------
    config_path : str | Path
        Base config. Its ``pricing.sample_day`` and ``portfolio.rebalance``
        are overridden per variant.
    sample_days, anchors : list, optional
        Variants to test. Default to SAMPLE_DAYS and QUARTERLY_ANCHORS.
    log_runs : bool
        Whether each variant is written to the run registry. Variants are
        tagged via ``strategy_name`` so they stay identifiable.
    verbose : bool
        Print progress, since a full grid takes a while.

    Returns
    -------
    pd.DataFrame
        One row per variant with sample_day, anchor and the metrics in
        _METRICS. Failed variants are omitted and reported.
    """
    from src.main import (
        load_prices_for_config, resolve_config_paths, run_pipeline, read_text,
    )
    from src.data.pricing import clip_extreme_returns, resample_prices

    sample_days = sample_days or SAMPLE_DAYS
    anchors = anchors or QUARTERLY_ANCHORS

    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = _PROJECT_ROOT / cfg_path
    base_cfg = yaml.safe_load(read_text(cfg_path))
    resolve_config_paths(base_cfg, _PROJECT_ROOT)

    if verbose:
        print(f"Loading prices once for {len(sample_days) * len(anchors)} variants...")
    _, prices_daily, volume, benchmark_returns = load_prices_for_config(base_cfg)

    freq = base_cfg["pricing"].get("frequency", "M")
    rows = []

    for day in sample_days:
        # The monthly grid depends only on the sample day, so resample once
        # per day and reuse it across anchors.
        prices = clip_extreme_returns(
            resample_prices(prices_daily, frequency=freq, sample_day=day)
        )
        for anchor in anchors:
            cfg = copy.deepcopy(base_cfg)
            cfg["pricing"]["sample_day"] = day
            cfg["portfolio"]["rebalance"] = anchor
            cfg["strategy_name"] = f"timing_d{day}_{anchor}"

            label = f"day {day:>2}, {anchor}"
            if verbose:
                print(f"  {label} ...", end=" ", flush=True)
            try:
                result = run_pipeline(
                    cfg,
                    prices=prices,
                    prices_daily=prices_daily,
                    benchmark_returns=benchmark_returns,
                    volume=volume,
                )
            except Exception as exc:
                if verbose:
                    print(f"FAILED: {exc}")
                continue

            m = result["metrics"]
            row = {"sample_day": day, "anchor": anchor}
            row.update({k: m.get(k) for k in _METRICS})
            row["run_id"] = result["run_id"] if log_runs else ""
            rows.append(row)
            if verbose:
                print(f"CAGR {m.get('CAGR', float('nan')):+.1%}  Sharpe {m.get('Sharpe', float('nan')):.2f}")

    return pd.DataFrame(rows)


def timing_dispersion(results: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """
    Spread of each metric across timing variants.

    ``spread`` (max - min) is the headline: it is the range of outcomes
    available purely by choosing a different, equally arbitrary, rebalance
    date. A spread that is large relative to the mean means the backtest
    number is substantially a timing draw.
    """
    metrics = metrics or [m for m in _METRICS if m in results.columns]
    if results.empty:
        return pd.DataFrame(columns=["metric", "n", "mean", "std", "min", "max", "spread"])

    rows = []
    for metric in metrics:
        series = pd.to_numeric(results[metric], errors="coerce").dropna()
        if series.empty:
            continue
        rows.append({
            "metric": metric,
            "n": len(series),
            "mean": series.mean(),
            "std": series.std(),
            "min": series.min(),
            "max": series.max(),
            "spread": series.max() - series.min(),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys

    config = sys.argv[1] if len(sys.argv) > 1 else "config/uk_smallcap_best.yaml"
    results = run_timing_sensitivity(config)
    pd.set_option("display.width", 200)
    print("\n=== Variants ===")
    print(results.to_string(index=False))
    print("\n=== Dispersion across timing choices ===")
    print(timing_dispersion(results).to_string(index=False))
