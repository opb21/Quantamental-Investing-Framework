"""
Overlay Evaluation
==================
Runs a set of pre-specified risk overlay configs against a collection of
existing baseline runs and summarises whether overlays add value on average.

Design principles
-----------------
- Prices are downloaded once per unique (universe, start, end) config and
  reused across all overlay variants for that config.
- Baseline metrics are read directly from the run DB — baselines are never
  re-run.
- Results are returned as a tidy DataFrame so the caller (CLI or dashboard)
  can slice, aggregate, and visualise freely.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

# Pre-specified overlay variants following practitioner conventions.
# Parameters are chosen before looking at results — this is the guard against
# overfitting.  Callers can pass their own list to override.
DEFAULT_OVERLAY_CONFIGS: list[dict] = [
    {
        "label": "Stop-loss 15%",
        "config": {"stop_loss": {"enabled": True, "threshold_pct": 0.15, "exit_pct": 1.0}},
    },
    {
        "label": "Stop-loss 10%",
        "config": {"stop_loss": {"enabled": True, "threshold_pct": 0.10, "exit_pct": 1.0}},
    },
    {
        "label": "Stop-loss 7%",
        "config": {"stop_loss": {"enabled": True, "threshold_pct": 0.07, "exit_pct": 1.0}},
    },
    {
        "label": "MA 50/200 (stock)",
        "config": {"ma_crossover": {"enabled": True, "short_window": 50, "long_window": 200, "exit_pct": 1.0, "use_index": False}},
    },
    {
        "label": "MA 50/200 (index)",
        "config": {"ma_crossover": {"enabled": True, "short_window": 50, "long_window": 200, "exit_pct": 1.0, "use_index": True}},
    },
    {
        "label": "MA 100/200 (index)",
        "config": {"ma_crossover": {"enabled": True, "short_window": 100, "long_window": 200, "exit_pct": 1.0, "use_index": True}},
    },
    {
        "label": "Entry filter 50/200 (stock)",
        "config": {"entry_filter": {"enabled": True, "short_window": 50, "long_window": 200, "use_index": False}},
    },
    {
        "label": "Entry filter 50/200 (index)",
        "config": {"entry_filter": {"enabled": True, "short_window": 50, "long_window": 200, "use_index": True}},
    },
]

# Metrics to compute deltas for (overlay - baseline).
# Positive delta is better for return/ratio metrics; negative is better for
# drawdown metrics (handled by sign convention in the summary).
_DELTA_METRICS = [
    "CAGR", "Sharpe", "Sortino", "Calmar", "MaxDrawdown",
    "Volatility", "ExcessCAGR", "InformationRatio",
]

# Metrics where a *lower* value is better (so improvement = negative delta).
_LOWER_IS_BETTER = {"MaxDrawdown", "Volatility"}


def evaluate_overlays(
    baseline_run_dirs: list[str],
    overlay_configs: list[dict] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """
    Run each overlay config against each baseline run and return delta metrics.

    Comparison methodology
    ----------------------
    For a fair comparison, the baseline is re-run at daily resolution using the
    same fresh price download as the overlay variants — NOT taken from the stored
    metrics.json.  This eliminates two sources of noise:

      1. Stale prices: a saved run may have been computed with prices fetched
         weeks ago; re-downloading controls for this.
      2. Frequency mismatch: the stored baseline uses monthly constant-mix;
         overlay runs use daily constant-mix (resampled to monthly).  When no
         overlay fires, a daily-baseline run gives nearly identical metrics to
         the monthly baseline, but the comparison is precisely controlled.

    Both the daily baseline and each overlay variant use the same prices, the
    same weights, and the same resampling, so the only difference in delta
    metrics is the overlay itself.

    Parameters
    ----------
    baseline_run_dirs : list of absolute paths to existing run directories.
        Each dir must contain a config.yaml (saved by save_run_artifacts).
    overlay_configs : list of dicts with keys 'label' (str) and 'config'
        (dict matching the risk_overlay YAML schema).
        Defaults to DEFAULT_OVERLAY_CONFIGS.
    progress_callback : optional callable(message: str) for status updates.

    Returns
    -------
    pd.DataFrame with columns:
        baseline_run, overlay_label,
        <metric>_baseline, <metric>_overlay, delta_<metric>
        for each metric in _DELTA_METRICS.
    """
    import json
    from src.main import run_pipeline, load_prices_for_config, resolve_config_paths
    from src.portfolio.risk_overlay import apply_risk_overlay, resample_daily_results
    from src.strategies.momentum_strategy import run_momentum_strategy
    from src.backtest.engine import backtest_long_only
    from src.analytics.performance import calculate_performance, calculate_relative_performance, _PERIODS_PER_YEAR
    from src.data.universe import load_sector_map

    if overlay_configs is None:
        overlay_configs = DEFAULT_OVERLAY_CONFIGS

    def _log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)

    # Load the saved config from each run dir.
    baseline_cfgs: dict[str, dict] = {}
    for run_dir in baseline_run_dirs:
        rd = Path(run_dir)
        cfg_path = rd / "config.yaml"
        if not cfg_path.exists():
            _log(f"Skipping {rd.name} — config.yaml not found")
            continue
        baseline_cfgs[run_dir] = yaml.safe_load(cfg_path.read_text())

    if not baseline_cfgs:
        return pd.DataFrame()

    _PROJECT_ROOT = Path(__file__).resolve().parents[2]

    def _price_key(cfg: dict) -> tuple:
        return (
            cfg.get("universe", {}).get("file", ""),
            str(cfg.get("start_date", "")),
            str(cfg.get("end_date", "")),
        )

    price_cache: dict[tuple, tuple] = {}

    def _daily_metrics(cfg: dict, prices, prices_daily, benchmark_returns, volume=None) -> dict:
        """
        Compute performance metrics for cfg using daily prices throughout.

        The strategy (signal + portfolio construction) runs on monthly prices
        as normal — this is the signal layer and shouldn't change.  Only the
        backtest runs at daily resolution, then results are resampled to the
        configured frequency so metrics are on the same scale as a standard run.
        """
        freq = cfg["pricing"].get("frequency", "M")
        universe_cfg = cfg["universe"]
        sector_map = load_sector_map(
            universe_cfg["file"],
            ticker_column=universe_cfg.get("ticker_column", "ticker"),
            ticker_suffix=universe_cfg.get("ticker_suffix", ""),
        )
        weights, _ = run_momentum_strategy(
            prices, cfg, prices_daily=prices_daily, sector_map=sector_map, volume=volume
        )

        # Drift-aware daily baseline: same methodology as the refactored run_pipeline.
        from src.portfolio.risk_overlay import _monthly_to_daily
        from src.backtest.engine import compute_drifted_weights
        weights_ffilled = _monthly_to_daily(weights, prices_daily.index)
        rebalance_mask = (weights_ffilled.diff().abs().sum(axis=1) > 1e-8)
        rebalance_mask.iloc[0] = True
        weights_drifted = compute_drifted_weights(prices_daily, weights_ffilled, rebalance_mask)
        costs_cfg = cfg.get("costs", {})
        results_daily = backtest_long_only(
            prices=prices_daily,
            weights=weights_drifted,
            commission_bps=float(costs_cfg.get("commission_bps", 0.0)),
            slippage_bps=float(costs_cfg.get("slippage_bps", 0.0)),
            trade_dates_mask=rebalance_mask,
        )
        results = resample_daily_results(results_daily, freq=freq)

        m = calculate_performance(results["portfolio_returns_net"], freq=freq)
        if benchmark_returns is not None and len(benchmark_returns.dropna()) > 1:
            m.update(calculate_relative_performance(
                results["portfolio_returns_net"], benchmark_returns, freq=freq
            ))
        return m

    rows = []
    n_total = len(baseline_cfgs) * (1 + len(overlay_configs))
    n_done = 0

    for run_dir, base_cfg in baseline_cfgs.items():
        run_name = Path(run_dir).name

        cfg_resolved = dict(base_cfg)
        resolve_config_paths(cfg_resolved, _PROJECT_ROOT)

        # Download prices once per unique data config.
        pkey = _price_key(cfg_resolved)
        if pkey not in price_cache:
            _log(f"Downloading prices for {run_name}...")
            prices, prices_daily, volume, benchmark_returns = load_prices_for_config(cfg_resolved)
            price_cache[pkey] = (prices, prices_daily, volume, benchmark_returns)
        prices, prices_daily, volume, benchmark_returns = price_cache[pkey]

        # Compute a fresh daily-frequency baseline for this config.
        # This is the controlled reference: same prices, same frequency assumption
        # as the overlay variants, zero overlay effect.
        n_done += 1
        _log(f"[{n_done}/{n_total}] {run_name} — daily baseline...")
        try:
            base_m = _daily_metrics(cfg_resolved, prices, prices_daily, benchmark_returns, volume=volume)
        except Exception as exc:
            _log(f"  Daily baseline failed for {run_name}: {exc}")
            continue

        for ov in overlay_configs:
            ov_label = ov["label"]
            ov_cfg_section = ov["config"]
            n_done += 1
            _log(f"[{n_done}/{n_total}] {run_name} + {ov_label}...")

            cfg_with_overlay = {**cfg_resolved, "risk_overlay": ov_cfg_section}

            try:
                result = run_pipeline(
                    cfg=cfg_with_overlay,
                    prices=prices,
                    prices_daily=prices_daily,
                    benchmark_returns=benchmark_returns,
                    volume=volume,
                )
                ov_m = result["metrics"]
            except Exception as exc:
                _log(f"  Failed: {exc}")
                continue

            row: dict = {"baseline_run": run_name, "overlay_label": ov_label}
            for metric in _DELTA_METRICS:
                bv = base_m.get(metric)
                ov_v = ov_m.get(metric)
                row[f"{metric}_baseline"] = bv
                row[f"{metric}_overlay"] = ov_v
                if bv is not None and ov_v is not None:
                    row[f"delta_{metric}"] = float(ov_v) - float(bv)
                else:
                    row[f"delta_{metric}"] = None
            rows.append(row)

    return pd.DataFrame(rows)


def overlay_summary(eval_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-(strategy, overlay) delta metrics into a summary table.

    For each overlay label, reports:
      - Median delta for each metric across baseline strategies
      - % of strategies where the overlay improved the metric
      - N strategies evaluated

    A positive delta is better for return/ratio metrics.
    For drawdown/vol (lower-is-better), a *negative* delta is improvement.

    Returns a DataFrame indexed by overlay_label.
    """
    if eval_df.empty:
        return pd.DataFrame()

    delta_cols = [c for c in eval_df.columns if c.startswith("delta_")]
    records = []

    for label, grp in eval_df.groupby("overlay_label"):
        row: dict = {"overlay_label": label, "n_strategies": len(grp)}
        for col in delta_cols:
            metric = col.replace("delta_", "")
            vals = grp[col].dropna()
            if vals.empty:
                row[f"median_{col}"] = None
                row[f"pct_improved_{metric}"] = None
                continue
            row[f"median_{col}"] = float(vals.median())
            # "improved" means delta < 0 for lower-is-better metrics, delta > 0 otherwise
            if metric in _LOWER_IS_BETTER:
                improved = (vals < 0).sum()
            else:
                improved = (vals > 0).sum()
            row[f"pct_improved_{metric}"] = float(improved / len(vals))
        records.append(row)

    return pd.DataFrame(records).set_index("overlay_label")
