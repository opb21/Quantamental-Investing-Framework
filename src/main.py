from pathlib import Path
import numpy as np
import yaml
import pandas as pd

from src.data.universe import load_universe, load_sector_map
from src.data.pricing import (
    load_prices_yfinance, load_volume_yfinance, resample_prices,
    clip_extreme_returns, load_benchmark_yfinance, missing_tickers,
)
from src.strategies.momentum_strategy import run_momentum_strategy
from src.backtest.engine import backtest_long_only
from src.analytics.performance import calculate_performance, calculate_relative_performance, rolling_sharpe, _PERIODS_PER_YEAR
from src.analytics.risk import drawdown_series, rolling_vol, avg_pairwise_correlation, contribution_to_vol
from src.analytics.signal_analysis import information_coefficient, ic_decay as compute_ic_decay, ic_summary
from src.io.results_store import create_run_dir, save_run_artifacts
from src.io.run_db import log_run
from src.io.exports import current_leaders
from src.portfolio.risk_overlay import apply_risk_overlay, resample_daily_results, _monthly_to_daily
from src.backtest.engine import compute_drifted_weights


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def resolve_config_paths(cfg: dict, base_dir: Path) -> None:
    """
    Resolve relative file/directory paths in a config dict to absolute paths.

    Mutates cfg in place. base_dir is the reference point for resolution
    (typically the project root). Callers — both the CLI main() and the
    dashboard — pass their own base_dir so this function stays pure of any
    CWD assumptions.
    """
    def _abs(p: str) -> str:
        path = Path(p)
        return str(base_dir / path) if not path.is_absolute() else p

    if "universe" in cfg and "file" in cfg["universe"]:
        cfg["universe"]["file"] = _abs(cfg["universe"]["file"])
    if "outputs" in cfg:
        for key in ("runs_dir", "db_path"):
            if key in cfg["outputs"]:
                cfg["outputs"][key] = _abs(cfg["outputs"][key])


def load_prices_for_config(
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.Series | None]:
    """
    Fetch and resample universe prices, volume, and benchmark returns.

    Separating data loading from pipeline execution allows a sweep to download
    prices once and reuse them across all variants (which share the same
    universe, date range, and pricing frequency).

    Returns
    -------
    prices : pd.DataFrame
        Month-end (or configured frequency) prices, columns = tickers.
    prices_daily : pd.DataFrame
        Raw daily prices — retained for daily-return vol estimation in
        portfolio construction (more observations → more stable vol).
    volume : pd.DataFrame or None
        Raw daily traded volume, used by the liquidity filter. None when no
        `filters.liquidity` block is enabled, so the extra download is only
        paid for when it is needed.
    benchmark_returns : pd.Series or None
        Periodic benchmark returns, or None if no benchmark configured.
    """
    universe_cfg = cfg["universe"]
    tickers = load_universe(
        universe_cfg["file"],
        universe_cfg.get("ticker_column", "ticker"),
        universe_cfg.get("ticker_suffix", ""),
    )
    freq = cfg["pricing"].get("frequency", "M")
    prices_daily = load_prices_yfinance(
        tickers=tickers,
        start=cfg["start_date"],
        end=cfg["end_date"],
        price_field=cfg["pricing"].get("price_field", "Adj Close"),
    )
    # Report tickers that returned nothing. This is not cosmetic: the blended
    # momentum signal is cross-sectionally z-scored, so a silently dropped
    # ticker shifts every other stock's score and can change the selected
    # portfolio. Set pricing.max_failed_tickers to abort instead of warn.
    failed = missing_tickers(prices_daily, tickers)
    if failed:
        print(
            f"WARNING: {len(failed)}/{len(tickers)} tickers returned no price data "
            f"after retry: {', '.join(sorted(failed))}"
        )
    max_failed = cfg["pricing"].get("max_failed_tickers")
    if max_failed is not None and len(failed) > int(max_failed):
        raise RuntimeError(
            f"{len(failed)} tickers failed to download, above the configured "
            f"limit of {max_failed}. Scores are cross-sectionally z-scored, so "
            f"a degraded universe would silently change the portfolio. "
            f"Failed: {', '.join(sorted(failed))}"
        )

    prices = resample_prices(
        prices_daily, frequency=freq, sample_day=cfg["pricing"].get("sample_day")
    )
    prices = clip_extreme_returns(prices)

    # Volume is only fetched when a filter needs it — it costs a second download.
    volume = None
    liquidity_cfg = (cfg.get("filters", {}) or {}).get("liquidity", {}) or {}
    if liquidity_cfg.get("enabled", False):
        volume = load_volume_yfinance(
            tickers=tickers,
            start=cfg["start_date"],
            end=cfg["end_date"],
        )
        vol_failed = missing_tickers(volume, tickers)
        # A ticker with no volume fails the liquidity filter, so a download
        # gap here silently removes it from the investable set.
        extra = sorted(set(vol_failed) - set(failed))
        if extra:
            print(
                f"WARNING: {len(extra)} tickers have prices but no volume data; "
                f"they will fail the liquidity filter: {', '.join(extra)}"
            )

    benchmark_returns = None
    bench_cfg = cfg.get("benchmark", {})
    if bench_cfg:
        bench_daily = load_benchmark_yfinance(
            ticker=bench_cfg["ticker"],
            start=cfg["start_date"],
            end=cfg["end_date"],
            price_field=cfg["pricing"].get("price_field", "Adj Close"),
        )
        benchmark_returns = resample_prices(bench_daily.to_frame(), frequency=freq).iloc[:, 0].pct_change()

    return prices, prices_daily, volume, benchmark_returns


def _build_run_name(cfg: dict, wf_period: str | None = None) -> str:
    """
    Construct a human-readable run name encoding the key degrees of freedom.

    Format (fields omitted when they carry no information):
        [wf_period__][strategy__]market_signal_vol_Npos_rebalance[_weighting][_Ntr]

    Examples
    --------
    UK_blend3-6-12_ewma97_20pos_Q
    ewma_0.97__UK_blend3-6-12_ewma97_10pos_Q
    UK_mom12_20pos_Q_invvol_3tr
    OOS__rolling_dynamic__UK_blend3-6-12_roll_20pos_Q
    """
    sig = cfg.get("signal", {})
    port = cfg.get("portfolio", {})
    market = cfg.get("market", "UNK")

    # Signal component
    name = sig.get("name", "signal")
    if name == "blend_momentum":
        lbs = sig.get("lookbacks", [])
        sig_part = "blend" + ("-".join(str(l) for l in lbs) if lbs else "")
    else:
        lb = sig.get("lookback_months", 12)
        sig_part = f"mom{lb}"

    # Vol component (omit entirely when vol_adjust is off)
    vol_part = ""
    if sig.get("vol_adjust"):
        method = sig.get("vol_method", "rolling")
        if method == "ewma":
            lam = sig.get("ewma_lambda", 0.97)
            vol_part = f"ewma{int(round(lam * 100))}"
        else:
            vw = sig.get("vol_window")
            vol_part = f"roll{vw}d" if vw else "roll"

    # Portfolio components
    n_pos = port.get("n_positions", "?")
    rebal = port.get("rebalance", "Q")
    weighting = port.get("weighting", "equal")
    tranches = int(port.get("n_tranches", 1))

    parts = [market, sig_part]
    if vol_part:
        parts.append(vol_part)
    parts.append(f"{n_pos}pos")
    parts.append(rebal)
    if weighting and weighting != "equal":
        parts.append(weighting)
    if tranches > 1:
        parts.append(f"{tranches}tr")
    sector_cap = port.get("sector_cap")
    if sector_cap is not None:
        parts.append(f"scap{int(round(float(sector_cap) * 100))}")

    ov = cfg.get("risk_overlay", {})
    overlay_parts = []
    sl = ov.get("stop_loss", {})
    if sl.get("enabled", False):
        thr = int(round(float(sl["threshold_pct"]) * 100))
        ep = float(sl.get("exit_pct", 1.0))
        overlay_parts.append(f"sl{thr}" if abs(ep - 1.0) < 0.01 else f"sl{thr}x{int(ep * 100)}")
    ma = ov.get("ma_crossover", {})
    if ma.get("enabled", False):
        idx_tag = "idx" if ma.get("use_index", False) else ""
        overlay_parts.append(f"ma{idx_tag}{ma['short_window']}x{ma['long_window']}")
    if overlay_parts:
        parts.append("+".join(overlay_parts))

    run_name = "_".join(str(p) for p in parts)

    # Sweep variant label (strategy_name) as a readable prefix
    strategy = cfg.get("strategy_name")
    if strategy and str(strategy) not in ("None", "nan", "", "momentum", "blend_momentum"):
        run_name = f"{strategy}__{run_name}"

    if wf_period:
        run_name = f"{wf_period.upper()}__{run_name}"

    return run_name


def run_pipeline(
    cfg: dict,
    cfg_text: str = "",
    prices: pd.DataFrame | None = None,
    prices_daily: pd.DataFrame | None = None,
    benchmark_returns: pd.Series | None = None,
    volume: pd.DataFrame | None = None,
    wf_group: str | None = None,
    wf_period: str | None = None,
) -> dict:
    """
    Run the full pipeline for a given config dict.

    Parameters
    ----------
    prices : pd.DataFrame, optional
        Pre-loaded monthly prices. If None, fetched from yfinance.
    prices_daily : pd.DataFrame, optional
        Pre-loaded daily prices. Used for vol estimation in portfolio
        construction. If None, fetched alongside prices.
    benchmark_returns : pd.Series, optional
        Pre-loaded benchmark return series. If None, fetched from yfinance
        (unless no benchmark is configured).
    volume : pd.DataFrame, optional
        Pre-loaded daily volume, used by the liquidity filter.

    Returns a dict with keys: 'metrics', 'run_dir', 'run_id'.
    """
    if prices is None:
        prices, prices_daily, volume, benchmark_returns = load_prices_for_config(cfg)

    # Sector map (empty dict if universe CSV has no sector column)
    universe_cfg = cfg["universe"]
    sector_map = load_sector_map(
        universe_cfg["file"],
        ticker_column=universe_cfg.get("ticker_column", "ticker"),
        ticker_suffix=universe_cfg.get("ticker_suffix", ""),
    )

    # Strategy
    weights, scores = run_momentum_strategy(
        prices, cfg, prices_daily=prices_daily, sector_map=sector_map, volume=volume
    )

    # Backtest — always daily with drift-aware weights.
    # Monthly prices are retained for analytics (IC, attribution, correlation)
    # which measure signal quality and should stay on the signal frequency.
    costs_cfg = cfg.get("costs", {})
    overlay_cfg = cfg.get("risk_overlay")
    freq = cfg["pricing"].get("frequency", "M")

    # Forward-fill monthly target weights to daily
    weights_ffilled = _monthly_to_daily(weights, prices_daily.index)

    # Rebalance mask: True on dates where target weights actually changed
    rebalance_mask = (weights_ffilled.diff().abs().sum(axis=1) > 1e-8)
    rebalance_mask.iloc[0] = True  # first day is always initial buy-in

    # Drift-aware weights: buy-and-hold between rebalances
    weights_drifted = compute_drifted_weights(prices_daily, weights_ffilled, rebalance_mask)

    # Apply overlay to drifted weights if configured
    if overlay_cfg:
        index_prices = None
        if benchmark_returns is not None:
            index_prices = (1 + benchmark_returns.fillna(0)).cumprod()
        weights_backtest = apply_risk_overlay(
            weights_drifted, prices_daily, overlay_cfg, index_prices, rebalance_mask
        )
    else:
        weights_backtest = weights_drifted

    # Trade-date mask: only charge costs at actual rebalances + overlay triggers
    trade_dates_mask = rebalance_mask.copy()
    if overlay_cfg:
        overlay_trigger_mask = (weights_backtest - weights_drifted).abs().sum(axis=1) > 1e-8
        trade_dates_mask = trade_dates_mask | overlay_trigger_mask

    results_daily = backtest_long_only(
        prices=prices_daily,
        weights=weights_backtest,
        commission_bps=float(costs_cfg.get("commission_bps", 0.0)),
        slippage_bps=float(costs_cfg.get("slippage_bps", 0.0)),
        trade_dates_mask=trade_dates_mask,
    )
    results = resample_daily_results(results_daily, freq=freq)

    risk_window = cfg.get("risk", {}).get("window", 12)
    periods = _PERIODS_PER_YEAR.get(freq, 12)

    metrics = calculate_performance(results["portfolio_returns_net"], freq=freq)
    _gross_metrics = calculate_performance(results["portfolio_returns"], freq=freq)
    metrics["AnnualCostDrag"] = round(_gross_metrics["CAGR"] - metrics["CAGR"], 4)
    results["rolling_sharpe_12m"] = rolling_sharpe(results["portfolio_returns_net"], window=12, freq=freq)

    relative_metrics = {}
    if benchmark_returns is not None and len(benchmark_returns.dropna()) > 1:
        relative_metrics = calculate_relative_performance(results["portfolio_returns_net"], benchmark_returns, freq=freq)

    # Risk analytics
    asset_returns = prices.pct_change()
    dd = drawdown_series(results["portfolio_returns_net"])
    results["drawdown"] = dd
    rv = rolling_vol(results["portfolio_returns_net"], window=risk_window, freq=freq)
    results["rolling_vol"] = rv
    avg_corr = avg_pairwise_correlation(weights, asset_returns, window=risk_window)
    ctv = contribution_to_vol(weights, asset_returns, window=risk_window, freq=freq)

    rv_clean = rv.dropna()
    risk_metrics: dict = {}
    if not rv_clean.empty:
        risk_metrics["AvgVol"] = float(rv_clean.mean())
        risk_metrics["VolOfVol"] = float(rv_clean.std())

    # Annualised turnover: total turnover divided by number of years.
    # Using sum/years rather than mean-of-nonzero so that overlay strategies
    # with more frequent (but smaller) trades are not misleadingly reported
    # as lower-turnover than less active baseline strategies.
    n_years = len(results) / periods
    if n_years > 0:
        risk_metrics["AvgTurnover"] = float(results["turnover"].sum() / n_years)

    # Signal quality analytics
    ic_series = information_coefficient(scores, asset_returns)
    ic_decay_curve = compute_ic_decay(scores, asset_returns, max_horizon=risk_window)
    signal_metrics = ic_summary(ic_series)

    # Overlay metadata (null when no overlay configured)
    overlay_meta: dict = {}
    if overlay_cfg:
        sl = overlay_cfg.get("stop_loss", {})
        ma = overlay_cfg.get("ma_crossover", {})
        active = []
        if sl.get("enabled", False):
            active.append("stop_loss")
        if ma.get("enabled", False):
            active.append("ma_crossover")
        overlay_meta["OverlayType"] = "+".join(active) if active else None
        overlay_meta["StopLossThresholdPct"] = float(sl["threshold_pct"]) if sl.get("enabled") else None
        overlay_meta["StopLossExitPct"] = float(sl.get("exit_pct", 1.0)) if sl.get("enabled") else None
        overlay_meta["MAShortWindow"] = int(ma["short_window"]) if ma.get("enabled") else None
        overlay_meta["MALongWindow"] = int(ma["long_window"]) if ma.get("enabled") else None
        overlay_meta["MAExitPct"] = float(ma.get("exit_pct", 1.0)) if ma.get("enabled") else None
        overlay_meta["MAUseIndex"] = int(bool(ma.get("use_index", False))) if ma.get("enabled") else None

    all_metrics = {**metrics, **relative_metrics, **risk_metrics, **signal_metrics, **overlay_meta}

    # Current holdings snapshot with per-stock stats
    last_weights_date = weights.dropna(how="all").index[-1]
    last_weights = weights.loc[last_weights_date]
    current_tickers = last_weights[last_weights > 0].index.tolist()
    daily_returns = prices_daily.pct_change() if prices_daily is not None else None
    holdings_rows = []
    for t in current_tickers:
        # Use prices directly for returns to avoid NaN-gap distortion from pct_change.
        t_prices_nm = prices[t].iloc[-(risk_window + 1):].dropna()
        period_return = (
            float(t_prices_nm.iloc[-1] / t_prices_nm.iloc[0] - 1)
            if len(t_prices_nm) >= 2 else None
        )
        t_prices_1m = prices[t].iloc[-2:].dropna()
        return_1m = (
            float(t_prices_1m.iloc[-1] / t_prices_1m.iloc[0] - 1)
            if len(t_prices_1m) >= 2 else None
        )
        # Volatility: prefer daily returns (more observations, more stable estimate).
        if daily_returns is not None and t in daily_returns.columns:
            t_rets_vol = daily_returns[t].iloc[-(risk_window * 21):].dropna()
            t_vol = float(t_rets_vol.std() * np.sqrt(252)) if len(t_rets_vol) > 1 else None
        else:
            t_rets_window = asset_returns[t].iloc[-risk_window:].dropna()
            t_vol = float(t_rets_window.std() * np.sqrt(periods)) if len(t_rets_window) > 1 else None
        holdings_rows.append({
            "ticker": t,
            f"return_{risk_window}m": round(period_return, 4) if period_return is not None else None,
            "return_1m": round(return_1m, 4) if return_1m is not None else None,
            "volatility": round(t_vol, 4) if t_vol is not None else None,
        })
    if holdings_rows:
        holdings_stats = pd.DataFrame(holdings_rows).set_index("ticker")
    else:
        holdings_stats = pd.DataFrame(
            columns=[f"return_{risk_window}m", "return_1m", "volatility"]
        )
        holdings_stats.index.name = "ticker"

    # Stock-level return attribution (period × held tickers)
    held_tickers = [t for t in weights.columns if (weights[t] > 0).any()]
    stock_attribution = (weights[held_tickers].shift(1) * asset_returns[held_tickers]).dropna(how="all")

    # Leaders export
    last_date = scores.dropna(how="all").index.max()
    leaders = current_leaders(scores, asof_date=last_date, top_k=25)

    # Save artifacts
    sig_cfg = cfg["signal"]
    port_cfg = cfg["portfolio"]
    run_name = _build_run_name(cfg, wf_period=wf_period)
    run_dir, run_id = create_run_dir(cfg["outputs"]["runs_dir"], run_name=run_name)

    if not cfg_text:
        cfg_text = yaml.dump(cfg)

    save_run_artifacts(
        run_dir=run_dir,
        config_text=cfg_text,
        metrics=all_metrics,
        weights=weights,
        returns=results,
        leaders=leaders,
        benchmark_returns=benchmark_returns,
        avg_pairwise_corr=avg_corr,
        contrib_to_vol=ctv,
        holdings_stats=holdings_stats,
        stock_attribution=stock_attribution,
        asset_returns=asset_returns[held_tickers],
        scores=scores,
        ic_series=ic_series,
        ic_decay=ic_decay_curve,
    )

    # Log to registry
    db_path = cfg["outputs"].get("db_path", Path(cfg["outputs"]["runs_dir"]).parent / "runs.db")
    log_run(
        db_path=db_path,
        run_id=run_id,
        run_name=run_name,
        run_dir=run_dir,
        cfg=cfg,
        metrics=all_metrics,
        wf_group=wf_group,
        wf_period=wf_period,
    )

    return {"metrics": all_metrics, "run_dir": run_dir, "run_id": run_id}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="config/uk_smallcap.yaml",
                        help="Path to config YAML (default: config/uk_smallcap.yaml)")
    args = parser.parse_args()

    _project_root = Path(__file__).resolve().parents[1]
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = _project_root / cfg_path
    cfg_text = read_text(cfg_path)
    cfg = yaml.safe_load(cfg_text)
    resolve_config_paths(cfg, _project_root)

    result = run_pipeline(cfg, cfg_text=cfg_text)
    m = result["metrics"]

    print("Run saved to:", result["run_dir"])
    print("Portfolio :", {k: m[k] for k in ("CAGR", "Volatility", "Sharpe", "Sortino", "Calmar", "MaxDrawdown") if k in m})
    if "ExcessCAGR" in m:
        print("vs Benchmark:", {k: m[k] for k in ("BenchmarkCAGR", "ExcessCAGR", "Beta", "TrackingError", "InformationRatio") if k in m})
    if "AvgVol" in m:
        print("Risk        :", {k: m[k] for k in ("AvgVol", "VolOfVol") if k in m})


if __name__ == "__main__":
    main()
