"""
Quantamental Research Dashboard.

Run from the project root:
    streamlit run src/dashboard/app.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml
import pandas as pd
import streamlit as st

from src.io.trading212 import (
    fetch_current_prices,
    fetch_prices_since,
    parse_t212_csv,
    parse_t212_transactions,
    compute_portfolio_nav,
)
from src.analytics.rankings import (
    cohort_at,
    cohort_rank_table,
    rank_change,
    rebalance_dates,
    top_n_at,
)
from src.dashboard.loader import (
    fetch_ticker_info,
    get_active_tickers,
    list_runs,
    load_run_data,
    load_run_returns,
)
from src.dashboard.charts import (
    annual_returns_bar,
    attribution_bar_chart,
    wf_scatter,
    avg_corr_chart,
    contrib_to_vol_chart,
    contrib_to_vol_industry_chart,
    contribution_vs_return_chart,
    cumulative_attribution_chart,
    cost_drag_chart,
    distribution_with_marker_chart,
    drawdown_chart,
    ic_decay_chart,
    ic_timeseries_chart,
    is_oos_histogram_chart,
    equity_curve,
    monthly_returns_heatmap,
    multi_equity_curves,
    multi_turnover_chart,
    rolling_risk_chart,
    stock_contribution_chart,
    stock_cumulative_return_chart,
    stock_signal_chart,
    strategy_scatter,
    sweep_heatmap,
    sweep_sensitivity_chart,
    turnover_bar_chart,
    weights_area_chart,
    weights_industry_chart,
)

# ── Metric formatting ──────────────────────────────────────────────────────────

_PCT_KEYS = {
    "CAGR", "Volatility", "MaxDrawdown", "ExcessCAGR", "BenchmarkCAGR",
    "TrackingError", "HitRate", "AvgWin", "AvgLoss", "AvgVol", "VolOfVol", "AvgTurnover",
}
_RATIO_KEYS = {"Sharpe", "Sortino", "Calmar", "InformationRatio", "Beta"}


def _fmt(key: str, value) -> str:
    if value is None:
        return "N/A"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if key in _PCT_KEYS:
        return f"{v:.1%}"
    if key in _RATIO_KEYS:
        return f"{v:.2f}"
    return f"{v:.4f}"


# ── Fundamental data formatting ────────────────────────────────────────────────

_FUND_PCT_COLS = {"dividendYield", "returnOnEquity", "revenueGrowth", "profitMargins", "earningsGrowth"}
_FUND_RATIO_COLS = {"trailingPE", "priceToBook", "enterpriseToEbitda", "debtToEquity", "trailingEps", "currentRatio"}


def _fmt_fundamental(col: str, value) -> str:
    import math
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    v = float(value)
    if col == "marketCap":
        if v >= 1e9:
            return f"£{v/1e9:.1f}bn"
        if v >= 1e6:
            return f"£{v/1e6:.0f}m"
        return f"£{v:,.0f}"
    if col in _FUND_PCT_COLS:
        return f"{v:.1%}"
    if col in _FUND_RATIO_COLS:
        return f"{v:.1f}"
    return str(value)


# ── Sidebar ────────────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_pipeline(config_path: str) -> None:
    from src.main import run_pipeline, read_text, resolve_config_paths
    resolved = Path(config_path)
    if not resolved.is_absolute():
        resolved = _PROJECT_ROOT / resolved
    cfg_text = read_text(resolved)
    cfg = yaml.safe_load(cfg_text)
    resolve_config_paths(cfg, _PROJECT_ROOT)
    result = run_pipeline(cfg, cfg_text=cfg_text)
    m = result["metrics"]
    st.sidebar.success(
        f"Run complete — CAGR {m.get('CAGR', 0):.1%}  Sharpe {m.get('Sharpe', 0):.2f}"
    )
    list_runs.clear()


def _run_sweep(sweep_config_path: str) -> int:
    from src.experiments.run_sweep import run_sweep
    results = run_sweep(sweep_config_path)
    list_runs.clear()
    return len(results)


def _run_walk_forward(wf_config_path: str) -> tuple[int, int]:
    from src.experiments.walk_forward import run_walk_forward
    result = run_walk_forward(wf_config_path)
    list_runs.clear()
    return len(result["is_results"]), len(result["oos_results"])


def _run_overlay_eval(run_dirs: list[str], overlay_configs: list[dict]) -> pd.DataFrame:
    from src.experiments.overlay_eval import evaluate_overlays
    messages = []
    def _log(msg):
        messages.append(msg)
        st.session_state["overlay_eval_log"] = messages[:]
    return evaluate_overlays(run_dirs, overlay_configs=overlay_configs, progress_callback=_log)


def _resolve_path(p: str) -> str:
    path = Path(p)
    return str(_PROJECT_ROOT / path) if not path.is_absolute() else p


def _list_configs(subdir: str = "") -> list[str]:
    """Return relative paths of all YAML files under config/ (or a subdirectory)."""
    search_dir = _PROJECT_ROOT / "config" / subdir if subdir else _PROJECT_ROOT / "config"
    return sorted(
        str(p.relative_to(_PROJECT_ROOT)).replace("\\", "/")
        for p in search_dir.glob("*.yaml")
    )


def _render_sidebar() -> tuple[str, str]:
    st.sidebar.title("Quantamental")
    db_path = st.sidebar.text_input("Database path", value="reports/runs.db")
    db_path_abs = _resolve_path(db_path)

    # ── Deep Dive Run Selector ─────────────────────────────────────────────────
    runs = list_runs(db_path_abs)
    run_dir = ""
    if not runs.empty and "run_dir" in runs.columns:
        dir_map = {
            _run_label(row): row.run_dir
            for row in _runs_newest_first(runs).itertuples()
            if pd.notna(row.run_dir)
        }
        label_options = list(dir_map.keys())
        if label_options:
            prev = st.session_state.get("drill_run_dir", "")
            prev_labels = [l for l, d in dir_map.items() if d == prev]
            default_idx = label_options.index(prev_labels[0]) if prev_labels else 0
            selected_label = st.sidebar.selectbox(
                "Deep dive run", label_options, index=default_idx
            )
            run_dir = dir_map[selected_label]
            st.session_state["drill_run_dir"] = run_dir

    st.sidebar.divider()
    with st.sidebar.expander("Run Experiments"):
        st.subheader("Single Run")
        single_configs = _list_configs()
        default_single = next((c for c in single_configs if "uk_smallcap.yaml" in c), single_configs[0] if single_configs else "")
        config_path = st.selectbox("Config file", single_configs, index=single_configs.index(default_single) if default_single in single_configs else 0)
        if st.button("▶  Run", use_container_width=True):
            with st.spinner("Running pipeline..."):
                try:
                    _run_pipeline(config_path)
                except Exception as e:
                    st.error(f"Pipeline failed: {e}")

        st.divider()
        st.subheader("Sweep")
        sweep_configs = _list_configs("experiments")
        default_sweep = sweep_configs[0] if sweep_configs else ""
        sweep_config_path = st.selectbox("Sweep config", sweep_configs, index=sweep_configs.index(default_sweep) if default_sweep in sweep_configs else 0)
        if st.button("Run Sweep", use_container_width=True):
            with st.spinner("Running sweep (may take several minutes)..."):
                try:
                    n = _run_sweep(sweep_config_path)
                    st.success(f"Sweep complete — {n} variants run")
                except Exception as e:
                    st.error(f"Sweep failed: {e}")

        st.divider()
        st.subheader("Walk-Forward")
        wf_configs = _list_configs("experiments")
        default_wf = next((c for c in wf_configs if "walk_forward.yaml" in c), wf_configs[0] if wf_configs else "")
        wf_config_path = st.selectbox("Walk-forward config", wf_configs, index=wf_configs.index(default_wf) if default_wf in wf_configs else 0)
        if st.button("Run Walk-Forward", use_container_width=True):
            with st.spinner("Running walk-forward (IS sweep + OOS validation)..."):
                try:
                    n_is, n_oos = _run_walk_forward(wf_config_path)
                    st.success(f"Done — {n_is} IS variants, {n_oos} OOS runs")
                except Exception as e:
                    st.error(f"Walk-forward failed: {e}")

    return db_path_abs, run_dir


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _get_ticker_info(tickers: list[str]) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    try:
        return fetch_ticker_info(tuple(tickers))
    except Exception:
        return pd.DataFrame()


def _to_sector_map(ticker_info: pd.DataFrame) -> dict[str, str]:
    if ticker_info.empty or "sector" not in ticker_info.columns:
        return {}
    return ticker_info["sector"].to_dict()


def _group_by_sector(df: pd.DataFrame, ticker_to_sector: dict[str, str]) -> pd.DataFrame:
    """Aggregate DataFrame columns by sector via sum."""
    renamed = df.copy()
    renamed.columns = [ticker_to_sector.get(c, "Unknown") for c in renamed.columns]
    return renamed.T.groupby(level=0).sum().T


# ── Tab renderers ──────────────────────────────────────────────────────────────

def _render_overview(data: dict, run_name: str) -> None:
    m = data["metrics"]

    cols = st.columns(5)
    for col, (label, key) in zip(cols, [
        ("CAGR", "CAGR"), ("Sharpe", "Sharpe"), ("Max Drawdown", "MaxDrawdown"),
        ("Excess CAGR", "ExcessCAGR"), ("Info Ratio", "InformationRatio"),
    ]):
        col.metric(label, _fmt(key, m.get(key)))

    st.divider()
    st.subheader("Equity Curve")
    st.plotly_chart(
        equity_curve(data["returns"], data["benchmark_returns"], run_name),
        use_container_width=True,
    )

    st.divider()
    st.subheader("Calendar Returns")
    col_ann, col_heat = st.columns(2)
    port_r = data["returns"]["portfolio_returns_net"].dropna()
    with col_ann:
        st.caption("Annual returns (portfolio vs benchmark)")
        st.plotly_chart(
            annual_returns_bar(port_r, data["benchmark_returns"]),
            use_container_width=True,
        )
    with col_heat:
        st.caption("Monthly returns heatmap")
        st.plotly_chart(
            monthly_returns_heatmap(port_r),
            use_container_width=True,
        )

    with st.expander("All Metrics"):
        _GROUPS = {
            "Performance": ["CAGR", "Volatility", "Sharpe", "Sortino", "Calmar",
                            "MaxDrawdown", "HitRate", "AvgWin", "AvgLoss"],
            "vs Benchmark": ["BenchmarkCAGR", "ExcessCAGR", "Beta",
                             "TrackingError", "InformationRatio"],
            "Risk & Signal": ["AvgVol", "VolOfVol", "MeanIC", "ICIR", "ICHitRate", "ICTStat"],
        }
        g_cols = st.columns(len(_GROUPS))
        for gc, (group_name, keys) in zip(g_cols, _GROUPS.items()):
            rows = [{"Metric": k, "Value": _fmt(k, m[k])} for k in keys if k in m]
            if rows:
                gc.caption(group_name)
                gc.dataframe(rows, hide_index=True, use_container_width=True)


def _render_risk(data: dict) -> None:
    st.subheader("Drawdown")
    st.plotly_chart(drawdown_chart(data["returns"]), use_container_width=True)

    st.subheader("Rolling Volatility & Sharpe")
    st.plotly_chart(rolling_risk_chart(data["returns"]), use_container_width=True)

    if data["avg_pairwise_corr"] is not None:
        st.subheader("Average Pairwise Correlation of Holdings")
        st.plotly_chart(avg_corr_chart(data["avg_pairwise_corr"]), use_container_width=True)
    else:
        st.info("Average pairwise correlation not available for this run.")

    if data["contrib_to_vol"] is not None:
        ctv = data["contrib_to_vol"]
        ctv_tickers = [c for c in ctv.columns if (ctv[c] > 0).any()]
        t2s = _to_sector_map(_get_ticker_info(ctv_tickers))

        st.subheader("Contribution to Volatility")
        col1, col2 = st.columns(2)
        with col1:
            st.caption("By holding")
            st.plotly_chart(contrib_to_vol_chart(ctv), use_container_width=True)
        with col2:
            st.caption("By sector")
            if t2s:
                st.plotly_chart(contrib_to_vol_industry_chart(ctv, t2s), use_container_width=True)
            else:
                st.info("Sector data not available.")
    else:
        st.info("Contribution to volatility not available for this run.")


@st.cache_data(ttl=3600)
def _fetch_price_stats(tickers: tuple[str, ...], risk_window: int) -> pd.DataFrame:
    """
    Fetch recent daily prices for a set of tickers and compute stats consistent
    with how holdings_stats is built in main.py:

        return_{risk_window}m : end/start monthly price ratio over risk_window months
        return_1m             : last month's price return (end/start monthly)
        volatility            : daily returns std × √252, last risk_window × 21 trading days

    Results are cached for one hour so slider interactions don't re-fetch.
    Returns a DataFrame indexed by ticker with those three columns.
    """
    import datetime
    from src.data.pricing import load_prices_yfinance, resample_prices

    # Need (risk_window + 1) complete monthly prices for the period return, plus
    # risk_window*21 trading days for vol. Use calendar days with a buffer to
    # ensure enough complete months survive resampling.
    days_needed = (risk_window + 3) * 31
    end = datetime.date.today().strftime("%Y-%m-%d")
    start = (datetime.date.today() - datetime.timedelta(days=days_needed)).strftime("%Y-%m-%d")

    try:
        daily = load_prices_yfinance(list(tickers), start=start, end=end)
        monthly = resample_prices(daily, frequency="M")
    except Exception:
        return pd.DataFrame(
            index=pd.Index(list(tickers), name="ticker"),
            columns=[f"return_{risk_window}m", "return_1m", "volatility"],
        )

    rows = []
    for t in tickers:
        ret_nm = ret_1m = vol = None

        # Returns: from monthly prices (start/end ratio), matching main.py
        if t in monthly.columns:
            m_prices = monthly[t].dropna()
            if len(m_prices) >= 2:
                ret_1m = float(m_prices.iloc[-1] / m_prices.iloc[-2] - 1)
            if len(m_prices) >= risk_window + 1:
                ret_nm = float(m_prices.iloc[-1] / m_prices.iloc[-(risk_window + 1)] - 1)

        # Volatility: from daily returns, annualised with √252, matching main.py
        if t in daily.columns:
            d_rets = daily[t].pct_change().dropna()
            window_d = d_rets.iloc[-(risk_window * 21):]
            if len(window_d) > 1:
                vol = float(window_d.std() * (252 ** 0.5))

        rows.append({"ticker": t, f"return_{risk_window}m": ret_nm, "return_1m": ret_1m, "volatility": vol})

    return pd.DataFrame(rows).set_index("ticker")


def _render_holdings_table(data: dict, ticker_info: pd.DataFrame) -> None:
    holdings = data.get("holdings_stats")

    if holdings is None:
        leaders = data["leaders"]
        fmt = {"score": "{:.3f}"} if "score" in leaders.columns else {}
        st.dataframe(leaders.style.format(fmt), hide_index=True, use_container_width=True)
        return

    scores_df = data.get("scores")

    # Determine currently held tickers and infer risk window
    held_tickers = set(holdings.index.tolist())
    n_held = len(held_tickers)
    return_nm_col = next((c for c in holdings.columns if c.startswith("return_") and c != "return_1m"), None)
    risk_window = int(return_nm_col.replace("return_", "").replace("m", "")) if return_nm_col else 12

    # Last signal scores across the full universe (current)
    last_scores = pd.Series(dtype=float)
    signal_date = None
    if scores_df is not None and not scores_df.empty:
        valid_rows = scores_df.dropna(how="all")
        if not valid_rows.empty:
            signal_date = valid_rows.index[-1]
            last_scores = valid_rows.iloc[-1].dropna().sort_values(ascending=False)

    # Signal scores at the last rebalance date
    # Find the last date the weights actually changed — that's the last rebalance
    rebalance_scores = pd.Series(dtype=float)
    last_rebalance = None
    weights_df = data.get("weights")
    if weights_df is not None and scores_df is not None and not scores_df.empty:
        w = weights_df.fillna(0)
        weight_changes = w.diff().abs().sum(axis=1)
        rebalance_dates = weight_changes[weight_changes > 1e-6].index
        if len(rebalance_dates) > 0:
            last_rebalance = rebalance_dates[-1]
            if last_rebalance in scores_df.index:
                rebalance_scores = scores_df.loc[last_rebalance].dropna()
            else:
                idx = scores_df.index.get_indexer([last_rebalance], method="nearest")[0]
                rebalance_scores = scores_df.iloc[idx].dropna()

    # N selector — only show slider when there are near-misses to reveal
    max_n = min(len(last_scores), 50) if not last_scores.empty else n_held
    if max_n > n_held:
        n_show = st.slider(
            "Show top N by signal score",
            min_value=n_held, max_value=max_n, value=n_held, step=1,
            key="holdings_top_n",
            help=f"Currently held: {n_held}. Increase to see near-misses.",
        )
    else:
        n_show = n_held

    top_n = last_scores.head(n_show).index.tolist() if not last_scores.empty else list(held_tickers)

    # Fetch price-derived stats for near-miss tickers from yfinance
    near_miss_tickers = [t for t in top_n if t not in held_tickers]
    near_miss_stats = (
        _fetch_price_stats(tuple(near_miss_tickers), risk_window)
        if near_miss_tickers else pd.DataFrame()
    )

    # Build a unified row for each ticker in top-N
    nm_ret_col = return_nm_col or f"return_{risk_window}m"
    rows = []
    for t in top_n:
        is_held = t in held_tickers
        if is_held:
            row = holdings.loc[t].to_dict()
        else:
            if not near_miss_stats.empty and t in near_miss_stats.index:
                s = near_miss_stats.loc[t]
                row = {
                    nm_ret_col: s.get(f"return_{risk_window}m"),
                    "return_1m": s.get("return_1m"),
                    "volatility": s.get("volatility"),
                }
            else:
                row = {nm_ret_col: None, "return_1m": None, "volatility": None}
        s_now = float(last_scores.get(t, float("nan"))) if not last_scores.empty else float("nan")
        s_reb = float(rebalance_scores.get(t, float("nan"))) if not rebalance_scores.empty else float("nan")
        row["score_rebalance"] = s_reb
        row["score_now"] = s_now
        row["score_delta"] = s_now - s_reb if not (pd.isna(s_now) or pd.isna(s_reb)) else float("nan")
        row["status"] = "Held" if is_held else "Near Miss"
        row["ticker"] = t
        rows.append(row)

    display = pd.DataFrame(rows).set_index("ticker")

    # Fetch ticker_info for any near-miss tickers not already cached
    known = set(ticker_info.index) if not ticker_info.empty else set()
    extra = [t for t in top_n if t not in known]
    if extra:
        extra_info = _get_ticker_info(extra)
        ticker_info = pd.concat([ticker_info, extra_info]) if not ticker_info.empty else extra_info

    if not ticker_info.empty:
        for col in ["name", "sector", "website"]:
            if col in ticker_info.columns:
                display[col] = ticker_info[col].reindex(display.index)

    # Sort by current score descending (drives the top-N ranking)
    if "score_now" in display.columns:
        display = display.sort_values("score_now", ascending=False, na_position="last")

    # Column order and rename
    nm_col = return_nm_col or f"return_{risk_window}m"
    col_order = [
        "status", "name", "sector",
        "score_rebalance", "score_now", "score_delta",
        nm_col, "return_1m", "volatility", "website",
    ]
    display = display[[c for c in col_order if c in display.columns]]
    display.index.name = "Ticker"

    rename = {
        "status": "Status",
        "score_rebalance": "Score (rebalance)",
        "score_now": "Score (now)",
        "score_delta": "Δ Score",
        "return_1m": "Return (1m)", "volatility": "Vol (ann.)", "website": "Website",
    }
    if nm_col in display.columns:
        n = nm_col.replace("return_", "").replace("m", "")
        rename[nm_col] = f"Return ({n}m)"

    pct_cols = {rename.get(c, c) for c in [nm_col, "return_1m", "volatility"] if c in display.columns}
    fmt = {c: "{:.1%}" for c in pct_cols}
    fmt["Score (rebalance)"] = "{:.3f}"
    fmt["Score (now)"] = "{:.3f}"
    fmt["Δ Score"] = "{:+.3f}"

    _day_fmt = "%#d" if os.name == "nt" else "%-d"
    signal_date_str = signal_date.strftime(f"{_day_fmt} %b %Y") if signal_date is not None else "unknown"
    rebalance_date_str = last_rebalance.strftime(f"{_day_fmt} %b %Y") if last_rebalance is not None else "unknown"
    st.caption(
        f"Signals scored as of **{signal_date_str}** · "
        f"Portfolio holdings as of last rebalance **{rebalance_date_str}**. "
        f"Near-miss stocks have high *current* scores but may not have ranked "
        f"highly at the last rebalance — they are candidates for the next rebalance."
    )

    col_config = {}
    if "website" in display.columns:
        col_config["Website"] = st.column_config.LinkColumn(display_text="Visit site")

    def _style_status(row):
        if row.get("Status") == "Held":
            return ["background-color: #eaf4ea"] * len(row)
        return [""] * len(row)

    st.dataframe(
        display.rename(columns=rename).reset_index()
        .style.apply(_style_status, axis=1).format(fmt, na_rep="—"),
        hide_index=True,
        use_container_width=True,
        column_config=col_config if col_config else None,
    )


def _render_fundamentals_expander(ticker_info: pd.DataFrame) -> None:
    if ticker_info.empty:
        st.info("Fundamental data not available.")
        return

    _SECTIONS = [
        ("Company", [
            ("name", "Name"), ("sector", "Sector"), ("industry", "Industry"),
            ("marketCap", "Mkt Cap"),
        ]),
        ("Valuation", [
            ("trailingPE", "P/E"), ("priceToBook", "P/B"),
            ("enterpriseToEbitda", "EV/EBITDA"),
        ]),
        ("Profitability", [
            ("trailingEps", "EPS"), ("earningsGrowth", "EPS Growth"),
            ("revenueGrowth", "Rev Growth"), ("profitMargins", "Margin"),
            ("returnOnEquity", "ROE"),
        ]),
        ("Balance Sheet", [
            ("debtToEquity", "Debt/Equity"), ("currentRatio", "Current Ratio"),
            ("dividendYield", "Div Yield"),
        ]),
    ]

    _STRING_COLS = {"name", "sector", "industry"}

    for section_label, col_defs in _SECTIONS:
        present = [(col, label) for col, label in col_defs if col in ticker_info.columns]
        if not present:
            continue
        cols, labels = zip(*present)
        display = ticker_info[list(cols)].copy().reset_index()
        display.columns = ["Ticker"] + list(labels)
        label_map = {label: col for col, label in present}
        fmt = {
            label: (lambda v, c=label_map[label]: _fmt_fundamental(c, v))
            for col, label in present if col not in _STRING_COLS
        }
        st.caption(section_label)
        st.dataframe(
            display.style.format(fmt, na_rep="—"),
            hide_index=True,
            use_container_width=True,
        )


def _holdings_cum_returns(data: dict, current_tickers: list[str]) -> pd.DataFrame:
    """Cumulative returns of current holdings from asset_returns artifact."""
    asset_returns = data.get("asset_returns")
    if asset_returns is None or not current_tickers:
        return pd.DataFrame()
    cols = [t for t in current_tickers if t in asset_returns.columns]
    if not cols:
        return pd.DataFrame()
    return (1 + asset_returns[cols].fillna(0)).cumprod() - 1


def _render_stock_deepdive(data: dict, ticker_info: pd.DataFrame) -> None:
    """Stock-level deep dive section at the bottom of the Portfolio tab."""
    weights = data.get("weights")
    asset_returns = data.get("asset_returns")
    scores = data.get("scores")
    stock_attr = data.get("stock_attribution")

    if weights is None or asset_returns is None:
        st.info("Asset return data not available for this run — please re-run the pipeline.")
        return

    ever_held = sorted(
        [t for t in weights.columns if (weights[t].fillna(0) > 0).any()]
    )
    if not ever_held:
        st.info("No held tickers found in weights.")
        return

    # Build display labels: "TICKER — Company Name" where available
    def _ticker_label(t: str) -> str:
        if not ticker_info.empty and t in ticker_info.index:
            name = ticker_info.loc[t, "name"] if "name" in ticker_info.columns else ""
            if name and str(name) not in ("nan", "None", ""):
                return f"{t} — {name}"
        return t

    label_to_ticker = {_ticker_label(t): t for t in ever_held}
    labels = list(label_to_ticker.keys())

    selected_label = st.selectbox("Select stock", labels, key="stock_drill_select")
    ticker = label_to_ticker[selected_label]

    # ── Summary stats ──────────────────────────────────────────────────────────
    held_series = weights[ticker].fillna(0) if ticker in weights.columns else pd.Series(dtype=float)
    periods_held = int((held_series > 0).sum())
    total_periods = len(held_series)
    pct_time = periods_held / total_periods if total_periods > 0 else 0.0
    avg_weight = float(held_series[held_series > 0].mean()) if periods_held > 0 else 0.0

    # Total return while held (compound)
    total_return_held = float("nan")
    if ticker in asset_returns.columns and ticker in weights.columns:
        lagged_w = weights[ticker].shift(1).reindex(asset_returns.index).fillna(0)
        held_mask = lagged_w > 0
        period_rets = asset_returns[ticker][held_mask]
        if not period_rets.empty:
            total_return_held = float((1 + period_rets.dropna()).prod() - 1)

    # Total contribution to portfolio
    total_contrib = float("nan")
    if stock_attr is not None and ticker in stock_attr.columns:
        total_contrib = float(stock_attr[ticker].sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Periods held", f"{periods_held} ({pct_time:.0%})")
    m2.metric("Avg weight (when held)", f"{avg_weight:.1%}" if avg_weight else "—")
    m3.metric("Return while held", f"{total_return_held:.1%}" if not pd.isna(total_return_held) else "—")
    m4.metric("Total contribution", f"{total_contrib:.2%}" if not pd.isna(total_contrib) else "—")

    # ── Charts ─────────────────────────────────────────────────────────────────
    st.plotly_chart(
        stock_cumulative_return_chart(ticker, asset_returns, weights),
        use_container_width=True,
    )

    col_sig, col_contrib = st.columns(2)
    with col_sig:
        st.caption("Signal score over time")
        if scores is not None:
            st.plotly_chart(stock_signal_chart(ticker, scores, weights), use_container_width=True)
        else:
            st.info("Signal scores not saved for this run.")
    with col_contrib:
        st.caption("Per-period contribution to portfolio")
        if stock_attr is not None:
            st.plotly_chart(stock_contribution_chart(ticker, stock_attr), use_container_width=True)
        else:
            st.info("Attribution data not available for this run.")


def _render_rank_migration(
    data: dict,
    extra_cohorts: dict[str, list[str]] | None = None,
    key_prefix: str = "rank",
) -> None:
    """
    Show how a chosen set of stocks moved through the signal ranking over time.

    Turnover says the portfolio changed; this says why. Pick a cohort — the
    current model portfolio, the portfolio from N rebalances ago, or (where
    available) actual holdings — and read its rank at each rebalance.

    extra_cohorts lets a caller offer cohorts it alone can source, such as
    Trading212 positions, without this function knowing where they came from.
    """
    scores = data.get("scores")
    weights = data.get("weights")
    if scores is None or scores.empty or weights is None or weights.empty:
        st.info("This run has no saved signal scores, so rank history is unavailable.")
        return

    r_dates = rebalance_dates(weights)
    if len(r_dates) == 0:
        st.info("No rebalances found in this run.")
        return

    # Cohort options, newest model portfolio first, then any caller-supplied
    # cohorts, then progressively older portfolios. Model cohorts keep their
    # rebalance date so the list can be widened past the portfolio itself;
    # caller-supplied cohorts are a fixed set of tickers and are not widened.
    options: dict[str, dict] = {}
    for i, d in enumerate(reversed(list(r_dates))):
        if i == 0:
            label = f"Model portfolio — current ({d:%d %b %Y})"
        else:
            label = f"Model portfolio — {i} rebalance{'s' if i > 1 else ''} ago ({d:%d %b %Y})"
        options[label] = {"kind": "model", "date": d}
    if extra_cohorts:
        # Caller-supplied cohorts lead: in My Portfolio the actual book is the
        # thing being asked about.
        fixed = {
            k: {"kind": "fixed", "tickers": v}
            for k, v in extra_cohorts.items() if v
        }
        options = {**fixed, **options}

    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    with c1:
        selected = st.selectbox("Cohort", list(options.keys()), key=f"{key_prefix}_cohort")
    with c2:
        max_periods = min(12, len(r_dates))
        n_periods = st.slider(
            "Periods", min_value=2, max_value=max(max_periods, 2),
            value=min(4, max_periods), key=f"{key_prefix}_periods",
            help="Number of rebalance dates to show, most recent last.",
        )
    with c3:
        show_scores = st.toggle("Scores", value=False, key=f"{key_prefix}_scores",
                                help="Show raw signal scores instead of ranks.")

    opt = options[selected]
    held: list[str] = (
        cohort_at(weights, opt["date"]) if opt["kind"] == "model" else opt["tickers"]
    )
    if not held:
        st.info("That cohort holds no positions.")
        return

    if opt["kind"] == "model":
        # Widen past the portfolio to show the names ranked just outside it.
        n_universe = int(scores.notna().sum(axis=1).max())
        with c4:
            n_rows = st.number_input(
                "Rows", min_value=len(held), max_value=max(n_universe, len(held)),
                value=len(held), step=5, key=f"{key_prefix}_rows",
                help="Extend past the portfolio to see the next names down the ranking.",
            )
        cohort = top_n_at(scores, opt["date"], int(n_rows))
        # Anything held but no longer scoring (filtered out) would drop off the
        # top-N list, so add it back rather than hiding it.
        cohort += [t for t in held if t not in cohort]
    else:
        cohort = held

    periods = list(r_dates[-n_periods:])
    ranks = cohort_rank_table(scores, cohort, periods, values="rank")
    table = cohort_rank_table(scores, cohort, periods, values="score") if show_scores else ranks

    # Delta is measured in whatever is on display, so the arrow always matches
    # the numbers next to it.
    if show_scores and table.shape[1] >= 2:
        delta = table.iloc[:, -1] - table.iloc[:, -2]
    else:
        delta = rank_change(ranks)

    # A blank cell means "no score": either filtered out or too little history.
    latest = ranks.iloc[:, -1]
    known = [t for t in cohort if t in scores.columns]
    ever_scored = scores[known].notna().any() if known else pd.Series(dtype=bool)

    def _status(t: str) -> str:
        if t not in scores.columns or not bool(ever_scored.get(t, False)):
            return "no data"
        return "filtered" if pd.isna(latest.get(t)) else ""

    held_set = set(held)
    disp = table.copy()
    disp.columns = [d.strftime("%d %b %y") for d in table.columns]
    disp.insert(0, "Ticker", disp.index)
    # With the list widened past the portfolio, the held names have to stay
    # identifiable — otherwise a near-miss reads the same as a holding.
    disp.insert(1, "Held", ["●" if t in held_set else "" for t in table.index])
    disp["Δ prior"] = delta.values
    disp["Status"] = [_status(t) for t in table.index]

    value_cols = [d.strftime("%d %b %y") for d in table.columns]
    num_fmt = "{:.3f}" if show_scores else "{:.0f}"

    def _color_delta(col):
        out = []
        for v in col:
            if pd.isna(v) or v == 0:
                out.append("")
            elif v > 0:
                out.append("background-color: #d4edda")   # moved up
            else:
                out.append("background-color: #f8d7da")   # moved down
        return out

    styled = (
        disp.style
        .apply(_color_delta, subset=["Δ prior"])
        .format({**{c: num_fmt for c in value_cols}, "Δ prior": "{:+.0f}" if not show_scores else "{:+.3f}"},
                na_rep="—")
    )
    st.dataframe(styled, hide_index=True, use_container_width=True)
    st.caption(
        "Rank 1 = strongest signal, across the eligible universe. "
        "● marks names actually held by the selected cohort — raise **Rows** to see "
        "the next names down the ranking alongside them. "
        "“—” means no score at that date: *filtered* (liquidity or under-offer screen) "
        "or too little history. Δ compares the last two columns; positive = moved up."
    )


def _render_portfolio(data: dict) -> None:
    active = get_active_tickers(data["weights"])
    ticker_info = _get_ticker_info(active)
    t2s = _to_sector_map(ticker_info)

    st.subheader("Portfolio Weights Over Time")
    col1, col2 = st.columns(2)
    with col1:
        st.caption("By holding")
        if active:
            st.plotly_chart(weights_area_chart(data["weights"], active), use_container_width=True)
        else:
            st.info("No non-zero weights found.")
    with col2:
        st.caption("By sector")
        if active and t2s:
            st.plotly_chart(weights_industry_chart(data["weights"], active, t2s), use_container_width=True)
        else:
            st.info("Sector data not available.")

    st.divider()
    st.subheader("Current Holdings")

    holdings = data.get("holdings_stats")
    current_tickers = holdings.index.tolist() if holdings is not None else []
    holdings_info = _get_ticker_info(current_tickers) if current_tickers else ticker_info
    _render_holdings_table(data, ticker_info)  # pass broad info so near-misses are pre-cached

    with st.expander("Fundamentals"):
        _render_fundamentals_expander(holdings_info)  # fundamentals stay current-holdings only

    st.divider()
    col_to, col_cost = st.columns(2)
    with col_to:
        st.subheader("Turnover")
        st.plotly_chart(turnover_bar_chart(data["returns"]), use_container_width=True)
    with col_cost:
        st.subheader("Transaction Cost Drag")
        st.plotly_chart(cost_drag_chart(data["returns"]), use_container_width=True)

    st.divider()
    st.subheader("Rank Migration")
    st.caption(
        "Where a portfolio's holdings sat in the signal ranking at each rebalance — "
        "the detail behind the turnover figure above."
    )
    _render_rank_migration(data, key_prefix="portfolio_rank")

    st.divider()
    st.subheader("Stock Deep Dive")
    _render_stock_deepdive(data, ticker_info)


def _stock_returns_while_held(stock_attr: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """
    For each ticker, compound its per-period standalone return (contribution / lagged weight)
    across all periods it was held, yielding total return while held.
    """
    lagged_w = weights.shift(1)
    results = {}
    for t in stock_attr.columns:
        held_mask = lagged_w[t] > 0 if t in lagged_w.columns else pd.Series(False, index=stock_attr.index)
        period_rets = stock_attr[t][held_mask] / lagged_w[t][held_mask]
        period_rets = period_rets.replace([float("inf"), float("-inf")], float("nan")).dropna()
        if period_rets.empty:
            results[t] = float("nan")
        else:
            results[t] = float((1 + period_rets).prod() - 1)
    return pd.Series(results)


def _render_attribution(data: dict) -> None:
    stock_attr = data.get("stock_attribution")
    if stock_attr is None:
        st.info("Attribution data not available for this run — please re-run the pipeline.")
        return

    held = stock_attr.columns.tolist()
    ticker_info = _get_ticker_info(held)
    t2s = _to_sector_map(ticker_info)

    total_by_stock = stock_attr.sum().sort_values(ascending=False)
    stock_returns = _stock_returns_while_held(stock_attr, data["weights"])

    # ── Contribution vs standalone return ─────────────────────────────────────
    st.subheader("Contribution to Portfolio vs Stock Return While Held")
    n_stocks = len(total_by_stock)
    if n_stocks > 5:
        top_n_contrib = st.slider(
            "Show top / bottom N contributors", 3, n_stocks, min(10, n_stocks), key="contrib_top_n",
        )
    else:
        top_n_contrib = n_stocks
    n_show = min(top_n_contrib, n_stocks)
    top_idx = total_by_stock.head(n_show).index.tolist()
    bot_idx = total_by_stock.tail(n_show).index.tolist()
    show_idx = list(dict.fromkeys(top_idx + bot_idx))
    st.plotly_chart(
        contribution_vs_return_chart(total_by_stock[show_idx], stock_returns.reindex(show_idx)),
        use_container_width=True,
    )

    # ── Attribution by sector ─────────────────────────────────────────────────
    if t2s:
        st.divider()
        st.subheader("Total Return Attribution by Sector")
        sector_attr = _group_by_sector(stock_attr, t2s)
        total_by_sector = sector_attr.sum().sort_values(ascending=False)
        st.plotly_chart(attribution_bar_chart(total_by_sector), use_container_width=True)

    # ── Leaderboard tables ────────────────────────────────────────────────────
    st.divider()
    st.subheader("Attribution Leaderboard")
    col1, col2 = st.columns(2)

    with col1:
        st.caption("By stock")
        tbl = total_by_stock.rename("Contribution").reset_index()
        tbl.columns = ["Ticker", "Contribution"]
        tbl["Return While Held"] = tbl["Ticker"].map(stock_returns)
        if not ticker_info.empty:
            tbl = tbl.merge(
                ticker_info[["sector"]].reset_index().rename(columns={"ticker": "Ticker"}),
                on="Ticker", how="left",
            )
        st.dataframe(
            tbl.style.format(
                {"Contribution": "{:.2%}", "Return While Held": "{:.2%}"}, na_rep="—"
            ),
            hide_index=True, use_container_width=True,
        )

    with col2:
        st.caption("By sector")
        if t2s:
            tbl_s = total_by_sector.rename("contribution").reset_index()
            tbl_s.columns = ["Sector", "Contribution"]
            st.dataframe(
                tbl_s.style.format({"Contribution": "{:.2%}"}, na_rep="—"),
                hide_index=True, use_container_width=True,
            )
        else:
            st.info("Sector data not available.")

    # ── Cumulative attribution over time ──────────────────────────────────────
    st.divider()
    st.subheader("Cumulative Attribution Over Time")
    col1, col2 = st.columns(2)

    with col1:
        st.caption("Top contributors by stock")
        st.plotly_chart(cumulative_attribution_chart(stock_attr, top_n=8), use_container_width=True)

    with col2:
        st.caption("By sector")
        if t2s:
            st.plotly_chart(
                cumulative_attribution_chart(_group_by_sector(stock_attr, t2s), top_n=20),
                use_container_width=True,
            )
        else:
            st.info("Sector data not available.")


def _run_label(row) -> str:
    parts = [row.rebalance, f"{row.n_positions}pos"]
    lk = getattr(row, "blend_lookbacks", None)
    if lk and str(lk) not in ("None", "nan", ""):
        parts.append(f"lk[{lk}]")
    else:
        lk_m = getattr(row, "lookback_months", None)
        if lk_m and str(lk_m) not in ("None", "nan", ""):
            parts.append(f"lk{int(lk_m)}")
    w = getattr(row, "weighting", None)
    if w and str(w) not in ("None", "nan", "", "equal"):
        parts.append(str(w))
    t = getattr(row, "n_tranches", None)
    if t and str(t) not in ("None", "nan", "", "1"):
        parts.append(f"{int(t)}tr")
    vm = getattr(row, "vol_method", None)
    if vm and str(vm) not in ("None", "nan", ""):
        va = getattr(row, "vol_adjust", None)
        if va:
            parts.append(str(vm))
    # Prefix with strategy_name when it carries meaningful identity (e.g. sweep variant labels)
    sn = getattr(row, "strategy_name", None)
    prefix = f"{sn} · " if sn and str(sn) not in ("None", "nan", "") else ""

    # The timestamp is not decoration. Run pickers key their {label: run_dir}
    # maps on this string, so two runs of the same config would collide and
    # silently resolve to whichever happened to be iterated last — selecting a
    # run other than the one named. Re-running a config is the normal case, so
    # the label has to carry something unique.
    return f"{prefix}{row.run_name} ({', '.join(parts)}) · {_run_timestamp(row)}"


def _run_timestamp(row) -> str:
    """Readable run time from the run_id (format YYYYMMDD_HHMMSS)."""
    rid = str(getattr(row, "run_id", "") or "")
    try:
        # Seconds matter: sweep variants are logged within the same minute, and
        # minute precision would put them back into label collision.
        return pd.to_datetime(rid, format="%Y%m%d_%H%M%S").strftime("%d %b %y %H:%M:%S")
    except (ValueError, TypeError):
        return rid or "unknown"


def _runs_newest_first(runs: pd.DataFrame) -> pd.DataFrame:
    """
    Order runs most-recent-first for selection widgets.

    list_runs() sorts by Sharpe so the comparison tables lead with the best
    result, which is the wrong default when picking the run you just produced.
    """
    if runs.empty or "run_id" not in runs.columns:
        return runs
    return runs.sort_values("run_id", ascending=False)


def _render_compare(db_path: str) -> None:
    runs = list_runs(db_path)
    if runs.empty:
        st.info("No runs in database.")
        return

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        # Prefer strategy_name for filtering (sweep variant labels); fall back to signal_name
        use_strategy_col = (
            "strategy_name" in runs.columns
            and runs["strategy_name"].dropna().nunique() > 1
        )
        filter_col = "strategy_name" if use_strategy_col else "signal_name"
        strategy_options = sorted(runs[filter_col].dropna().unique().tolist())
        selected_strategies = st.multiselect("Strategies", strategy_options, default=strategy_options)
    with col2:
        sort_col = st.selectbox(
            "Sort by",
            ["sharpe", "cagr", "volatility", "sortino", "excess_cagr", "information_ratio", "max_drawdown"],
        )
    with col3:
        period_options = ["All", "Non-WF only", "IS only", "OOS only"]
        period_filter = st.selectbox("Period", period_options)

    active_strategies = selected_strategies if selected_strategies else strategy_options
    filtered = runs[runs[filter_col].isin(active_strategies)]
    if period_filter == "Non-WF only" and "wf_period" in filtered.columns:
        filtered = filtered[filtered["wf_period"].isna()]
    elif period_filter == "IS only" and "wf_period" in filtered.columns:
        filtered = filtered[filtered["wf_period"] == "is"]
    elif period_filter == "OOS only" and "wf_period" in filtered.columns:
        filtered = filtered[filtered["wf_period"] == "oos"]

    if sort_col in filtered.columns:
        filtered = filtered.sort_values(sort_col, ascending=False).reset_index(drop=True)

    display_cols = [
        "run_name", "strategy_name", "created_at",
        "wf_period", "wf_group",
        "signal_name", "lookback_months", "skip_recent_months",
        "n_positions", "rebalance", "weighting", "n_tranches", "blend_lookbacks",
        "vol_method", "vol_window", "ewma_lambda",
        "cagr", "volatility", "sharpe", "sortino",
        "max_drawdown", "excess_cagr", "information_ratio",
        "avg_turnover", "annual_cost_drag", "mean_ic", "icir", "ic_tstat",
    ]
    display_cols = [c for c in display_cols if c in filtered.columns]
    pct_cols = {"cagr", "volatility", "max_drawdown", "excess_cagr", "avg_turnover", "annual_cost_drag"}
    ratio_cols = {"sharpe", "sortino", "calmar", "information_ratio", "icir"}
    ic_cols = {"mean_ic", "ic_tstat"}
    fmt = {}
    for c in display_cols:
        if c in pct_cols:
            fmt[c] = "{:.1%}"
        elif c in ratio_cols:
            fmt[c] = "{:.2f}"
        elif c in ic_cols:
            fmt[c] = "{:.4f}"

    top_n = st.slider(
        "Show top N runs",
        min_value=5,
        max_value=max(5, len(filtered)),
        value=min(25, len(filtered)),
        step=5,
    )
    filtered_display = filtered.head(top_n)

    selection = st.dataframe(
        filtered_display[display_cols].style.format(fmt, na_rep="—"),
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    selected_rows = selection.selection.rows if selection and selection.selection else []
    if selected_rows and "run_dir" in filtered_display.columns:
        chosen_dir = filtered_display.iloc[selected_rows[0]]["run_dir"]
        if pd.notna(chosen_dir) and st.session_state.get("drill_run_dir") != chosen_dir:
            st.session_state["drill_run_dir"] = chosen_dir
            st.rerun()

    current_drill = st.session_state.get("drill_run_dir", "")
    if current_drill:
        drill_label = next(
            (_run_label(r) for r in filtered_display.itertuples()
             if pd.notna(getattr(r, "run_dir", None)) and r.run_dir == current_drill),
            Path(current_drill).name,
        )
        st.caption(f"Deep dive loaded: **{drill_label}** — switch to Overview / Risk / Portfolio tabs to explore.")

    # ── Strategy Scatter ───────────────────────────────────────────────────────
    st.divider()
    st.subheader("Strategy Scatter")
    _all_metrics = [c for c in ["cagr", "volatility", "sharpe", "sortino", "max_drawdown",
                                 "excess_cagr", "avg_turnover", "annual_cost_drag", "information_ratio", "mean_ic", "ic_tstat"]
                    if c in filtered.columns]
    _cat_cols = [c for c in ["strategy_name", "signal_name", "vol_method", "rebalance", "weighting", "n_tranches"]
                 if c in filtered.columns and filtered[c].nunique() > 1]
    if _all_metrics:
        sc1, sc2, sc3 = st.columns(3)
        x_metric = sc1.selectbox(
            "X axis", _all_metrics,
            index=_all_metrics.index("volatility") if "volatility" in _all_metrics else 0,
            key="sc_x",
        )
        y_metric = sc2.selectbox(
            "Y axis", _all_metrics,
            index=_all_metrics.index("cagr") if "cagr" in _all_metrics else 0,
            key="sc_y",
        )
        color_by = sc3.selectbox("Colour by", _cat_cols, key="sc_color") if _cat_cols else "signal_name"
        st.plotly_chart(strategy_scatter(filtered, x_metric, y_metric, color_by), use_container_width=True)

    # ── Sweep Analysis ─────────────────────────────────────────────────────────
    _sweep_params = [c for c in ["strategy_name", "signal_name", "vol_method", "lookback_months",
                                  "n_positions", "rebalance", "weighting", "n_tranches", "blend_lookbacks"]
                     if c in filtered.columns and filtered[c].nunique() > 1]
    _sweep_metrics = [c for c in ["sharpe", "cagr", "volatility", "sortino", "max_drawdown",
                                   "excess_cagr", "information_ratio", "avg_turnover", "annual_cost_drag", "mean_ic", "icir", "ic_tstat"]
                      if c in filtered.columns]

    if len(filtered) >= 2 and _sweep_params and _sweep_metrics:
        st.divider()
        st.subheader("Sweep Analysis")

        sa_left, sa_right = st.columns(2)

        with sa_left:
            st.caption("Parameter Sensitivity")
            sens_param = st.selectbox("Parameter", _sweep_params, key="sens_param")
            sens_metric = st.selectbox("Metric", _sweep_metrics, key="sens_metric")
            multi_strategy = (
                "strategy_name" in filtered.columns and filtered["strategy_name"].nunique() > 1
            )
            multi_signal = "signal_name" in filtered.columns and filtered["signal_name"].nunique() > 1
            group_by_col = "strategy_name" if multi_strategy else ("signal_name" if multi_signal else None)
            st.plotly_chart(
                sweep_sensitivity_chart(
                    filtered, sens_param, sens_metric,
                    group_by=group_by_col,
                ),
                use_container_width=True,
            )

        with sa_right:
            st.caption("Performance Heatmap")
            x_param = st.selectbox("X axis", _sweep_params, key="hm_x")
            y_param = st.selectbox(
                "Y axis", _sweep_params,
                index=min(1, len(_sweep_params) - 1),
                key="hm_y",
            )
            hm_metric = st.selectbox("Metric", _sweep_metrics, key="hm_metric")
            st.plotly_chart(
                sweep_heatmap(filtered, x_param, y_param, hm_metric),
                use_container_width=True,
            )

    # ── Walk-forward diagnostic ────────────────────────────────────────────────
    if "wf_period" in runs.columns and runs["wf_period"].notna().any():
        st.divider()
        st.subheader("Walk-Forward Analysis")
        st.caption("Compares in-sample (IS) optimisation results against the held-out out-of-sample (OOS) period. "
                   "A high rank correlation means the sweep is finding genuine signal, not overfit parameters.")

        wf_runs = runs[runs["wf_period"].notna()]
        wf_groups = sorted(wf_runs["wf_group"].dropna().unique().tolist(), reverse=True)
        selected_group = st.selectbox(
            "Walk-forward group",
            wf_groups,
            format_func=lambda g: f"Group {g}",
        )
        group_runs = wf_runs[wf_runs["wf_group"] == selected_group]
        is_df = group_runs[group_runs["wf_period"] == "is"].copy()
        oos_df = group_runs[group_runs["wf_period"] == "oos"].copy()

        key_cols = [c for c in ["strategy_name", "lookback_months", "n_positions", "rebalance", "weighting"]
                    if c in is_df.columns and c in oos_df.columns]

        paired = (
            is_df.merge(oos_df, on=key_cols, suffixes=("_is", "_oos"), how="inner")
            if key_cols else pd.DataFrame()
        )

        scatter_metric = st.selectbox(
            "Metric to compare",
            ["sharpe", "cagr", "sortino", "excess_cagr", "information_ratio", "max_drawdown"],
            key="wf_scatter_metric",
        )

        col_scatter, col_table = st.columns(2)
        with col_scatter:
            st.caption(f"IS vs OOS {scatter_metric} — each dot is one parameter config")
            if not paired.empty:
                st.plotly_chart(wf_scatter(paired, metric=scatter_metric), use_container_width=True)
            else:
                st.info("No paired IS/OOS configs found for this group.")

        with col_table:
            st.caption("IS vs OOS — key metrics")
            if not paired.empty:
                _show_metrics = [m for m in ["sharpe", "cagr", "max_drawdown", "excess_cagr"]
                                 if f"{m}_is" in paired.columns]
                comp_rows = []
                for _, r in paired.iterrows():
                    label = " | ".join(f"{c}={r[c]}" for c in key_cols if c in r.index)
                    row: dict = {"Config": label}
                    for mc in _show_metrics:
                        is_v = r.get(f"{mc}_is")
                        oos_v = r.get(f"{mc}_oos")
                        row[f"IS {mc}"] = is_v
                        row[f"OOS {mc}"] = oos_v
                        if pd.notna(is_v) and pd.notna(oos_v):
                            row[f"Δ {mc}"] = oos_v - is_v
                    comp_rows.append(row)
                comp_df = pd.DataFrame(comp_rows)
                _pct = {"cagr", "max_drawdown", "excess_cagr"}
                comp_fmt = {}
                for col in comp_df.columns:
                    if col == "Config":
                        continue
                    mc = col.split(" ", 1)[-1] if " " in col else col
                    comp_fmt[col] = "{:.1%}" if mc in _pct else "{:.2f}"
                st.dataframe(
                    comp_df.style.format(comp_fmt, na_rep="—"),
                    hide_index=True, use_container_width=True,
                )
            else:
                st.info("No paired IS/OOS data available.")

        # ── IS vs OOS distribution ─────────────────────────────────────────────
        if not paired.empty:
            is_col = f"{scatter_metric}_is"
            oos_col = f"{scatter_metric}_oos"
            if is_col in paired.columns and oos_col in paired.columns:
                st.caption(f"IS vs OOS **{scatter_metric}** distribution across configs")
                _is_vals = paired[is_col].dropna()
                _oos_vals = paired[oos_col].dropna()
                _is_pct = scatter_metric in {"cagr", "max_drawdown", "excess_cagr"}
                if not _is_vals.empty and not _oos_vals.empty:
                    _is_med = float(_is_vals.median())
                    _oos_med = float(_oos_vals.median())
                    _fmt = "{:.1%}" if _is_pct else "{:.2f}"
                    _delta = _oos_med - _is_med
                    _delta_fmt = _fmt.format(_delta)
                    st.caption(
                        f"IS median: **{_fmt.format(_is_med)}** · "
                        f"OOS median: **{_fmt.format(_oos_med)}** · "
                        f"OOS − IS: **{_delta_fmt}**"
                    )
                st.plotly_chart(
                    is_oos_histogram_chart(_is_vals, _oos_vals, scatter_metric, is_pct=_is_pct),
                    use_container_width=True,
                )

    # ── Visual comparison ──────────────────────────────────────────────────────
    if filtered.empty or "run_dir" not in filtered.columns:
        return

    label_to_dir = {
        _run_label(row): row.run_dir
        for row in filtered.itertuples()
        if pd.notna(row.run_dir)
    }
    all_labels = list(label_to_dir.keys())
    default_labels = all_labels[:5]

    selected_labels = st.multiselect(
        "Select runs to compare",
        options=all_labels,
        default=default_labels,
    )

    if not selected_labels:
        return

    eq_runs: dict = {}
    to_runs: dict = {}
    for label in selected_labels:
        ret_df = load_run_returns(label_to_dir[label])
        if ret_df is None:
            continue
        if "portfolio_returns_net" in ret_df.columns:
            eq_runs[label] = ret_df["portfolio_returns_net"]
        if "turnover" in ret_df.columns:
            to_runs[label] = ret_df["turnover"]

    if eq_runs:
        col_eq, col_to = st.columns(2)
        with col_eq:
            st.subheader("Equity Curves")
            st.plotly_chart(multi_equity_curves(eq_runs), use_container_width=True)
        with col_to:
            st.subheader("Turnover Over Time")
            if to_runs:
                st.plotly_chart(multi_turnover_chart(to_runs), use_container_width=True)
            else:
                st.info("Turnover data not available.")



def _render_signal(data: dict) -> None:
    ic_series = data.get("ic_series")
    ic_decay = data.get("ic_decay")

    if ic_series is None:
        st.info("Signal analysis not available for this run. Re-run the pipeline to generate IC artifacts.")
        return

    metrics = data["metrics"]
    mean_ic   = metrics.get("MeanIC")
    icir      = metrics.get("ICIR")
    hit_rate  = metrics.get("ICHitRate")
    t_stat    = metrics.get("ICTStat")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean IC",   f"{mean_ic:.4f}"  if mean_ic  is not None else "—")
    c2.metric("ICIR",      f"{icir:.3f}"     if icir     is not None else "—",
              help="IC Information Ratio = Mean IC / Std(IC). Higher = more consistent signal.")
    c3.metric("IC Hit Rate", f"{hit_rate:.1%}" if hit_rate is not None else "—",
              help="Fraction of months where IC > 0.")
    c4.metric("IC t-stat", f"{t_stat:.2f}"   if t_stat   is not None else "—",
              help="t-statistic testing Mean IC ≠ 0. |t| > 2 suggests statistically significant predictive power.")

    st.subheader("IC Over Time")
    st.plotly_chart(ic_timeseries_chart(ic_series), use_container_width=True)

    if ic_decay is not None:
        st.subheader("IC Decay")
        st.caption("How far ahead does the signal predict? A fast decay suggests shorter holding periods are appropriate.")
        st.plotly_chart(ic_decay_chart(ic_decay), use_container_width=True)


# ── My Portfolio ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def _cached_current_prices(tickers: tuple[str, ...]) -> pd.Series:
    """Hourly-cached wrapper around fetch_current_prices (tuple for hashability)."""
    return fetch_current_prices(list(tickers))


_T212_SAVE_PATH = Path(__file__).resolve().parents[2] / "data" / "t212_upload.csv"


def _load_saved_t212() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Return (positions, transactions) parsed from the saved CSV, or None."""
    if not _T212_SAVE_PATH.exists():
        return None
    import io as _io
    raw = _T212_SAVE_PATH.read_bytes()
    return (
        parse_t212_csv(_io.BytesIO(raw)),
        parse_t212_transactions(_io.BytesIO(raw)),
    )


def _render_my_portfolio(db_path: str) -> None:
    """Actual portfolio tracker: T212 CSV → positions, P&L, rebalancing guidance."""

    # ── Upload ─────────────────────────────────────────────────────────────────
    with st.expander("How to export from Trading212", expanded=False):
        st.markdown(
            "1. Open the Trading212 app (web or mobile)\n"
            "2. Go to **Invest** → **History**\n"
            "3. Tap the menu icon (top-right) → **Export CSV**\n"
            "4. Choose **All time** and download\n"
            "5. Upload the file below"
        )

    uploaded = st.file_uploader("Upload Trading212 export CSV", type="csv", key="t212_upload")
    if uploaded is not None:
        try:
            raw_bytes = uploaded.read()
            import io as _io
            positions = parse_t212_csv(_io.BytesIO(raw_bytes))
            transactions = parse_t212_transactions(_io.BytesIO(raw_bytes))
            st.session_state["t212_positions"] = positions
            st.session_state["t212_transactions"] = transactions
            # Persist raw bytes so a browser refresh doesn't require re-upload.
            _T212_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
            _T212_SAVE_PATH.write_bytes(raw_bytes)
        except ValueError as e:
            st.error(f"Could not parse CSV: {e}")
            return

    # If nothing in session but a saved copy exists on disk, reload it.
    if "t212_positions" not in st.session_state and _T212_SAVE_PATH.exists():
        try:
            loaded = _load_saved_t212()
            if loaded is not None:
                st.session_state["t212_positions"], st.session_state["t212_transactions"] = loaded
        except ValueError as e:
            st.warning(f"Saved T212 CSV could not be parsed: {e}. Please re-upload.")

    # Status line: show what's currently loaded and offer a clear-saved option.
    if _T212_SAVE_PATH.exists():
        import datetime as _dt
        _mtime = _dt.datetime.fromtimestamp(_T212_SAVE_PATH.stat().st_mtime)
        _c1, _c2 = st.columns([4, 1])
        _c1.caption(f"Using saved upload from **{_mtime:%Y-%m-%d %H:%M}** · re-upload above to replace.")
        if _c2.button("Clear saved", key="t212_clear"):
            _T212_SAVE_PATH.unlink(missing_ok=True)
            st.session_state.pop("t212_positions", None)
            st.session_state.pop("t212_transactions", None)
            st.rerun()

    positions: pd.DataFrame | None = st.session_state.get("t212_positions")

    if positions is None or positions.empty:
        st.info("Upload your Trading212 export CSV above to get started.")
        return

    tickers = list(positions.index)

    # ── Live prices ────────────────────────────────────────────────────────────
    prices = _cached_current_prices(tuple(tickers))

    # ── Current Positions table ────────────────────────────────────────────────
    st.subheader("Current Positions")

    ticker_info = _get_ticker_info(tickers)

    pos_rows = []
    for t in tickers:
        shares = positions.loc[t, "shares"]
        avg_cost = positions.loc[t, "avg_cost"]
        price = float(prices.get(t, float("nan")))
        market_value = shares * price if not pd.isna(price) else float("nan")
        invested = positions.loc[t, "total_invested"]
        pnl_gbp = market_value - invested if not pd.isna(market_value) else float("nan")
        pnl_pct = pnl_gbp / invested if (not pd.isna(pnl_gbp) and invested > 0) else float("nan")
        name = (
            ticker_info.loc[t, "name"]
            if not ticker_info.empty and t in ticker_info.index and "name" in ticker_info.columns
            else t
        )
        pos_rows.append({
            "Ticker": t,
            "Name": name,
            "Shares": round(shares, 4),
            "Avg Cost": avg_cost,
            "Current Price": price,
            "Market Value (£)": market_value,
            "P&L (£)": pnl_gbp,
            "P&L (%)": pnl_pct,
        })

    pos_df = pd.DataFrame(pos_rows)
    total_value = pos_df["Market Value (£)"].sum()
    total_pnl = pos_df["P&L (£)"].sum()

    st.dataframe(
        pos_df.style.format({
            "Avg Cost": "{:.2f}",
            "Current Price": "{:.2f}",
            "Market Value (£)": "£{:,.2f}",
            "P&L (£)": "£{:,.2f}",
            "P&L (%)": "{:.1%}",
        }, na_rep="—"),
        hide_index=True,
        use_container_width=True,
    )
    c1, c2 = st.columns(2)
    c1.metric("Total Portfolio Value", f"£{total_value:,.2f}" if not pd.isna(total_value) else "—")
    c2.metric("Total P&L", f"£{total_pnl:,.2f}" if not pd.isna(total_pnl) else "—")

    # ── Rebalancing Guidance ───────────────────────────────────────────────────
    st.divider()
    st.subheader("Rebalancing Guidance")

    runs = list_runs(db_path)
    if runs.empty or "run_dir" not in runs.columns:
        st.info("No model runs in database. Run a strategy first.")
        return

    dir_map = {
        _run_label(row): row.run_dir
        for row in _runs_newest_first(runs).itertuples()
        if pd.notna(getattr(row, "run_dir", None))
    }
    if not dir_map:
        st.info("No runs with saved artifacts found.")
        return

    col_sel, col_thresh = st.columns([3, 1])
    with col_sel:
        selected_label = st.selectbox(
            "Compare against model run", list(dir_map.keys()), key="t212_model_run",
            help="Most recent run first.",
        )
    with col_thresh:
        threshold_pct = st.slider("Rebalancing threshold", 0.5, 5.0, 2.0, step=0.5, key="t212_threshold") / 100

    model_run_dir = dir_map[selected_label]
    try:
        model_data = load_run_data(model_run_dir)
    except FileNotFoundError:
        st.error("Run artifacts not found for selected model. Re-run the pipeline.")
        return

    weights_df = model_data["weights"]
    # Last row with any non-zero weight = most recent rebalance
    nonzero_rows = weights_df[(weights_df.fillna(0) > 0).any(axis=1)]
    if nonzero_rows.empty:
        st.warning("No non-zero weights found in selected model run.")
        return
    last_weights = nonzero_rows.iloc[-1].fillna(0)
    model_weights = {t: float(w) for t, w in last_weights.items() if w > 0}

    # Actual weights
    portfolio_total = float(total_value) if not pd.isna(total_value) and total_value > 0 else None
    if portfolio_total is None:
        st.warning("Could not compute portfolio total — some prices may be missing.")
        return

    actual_weights: dict[str, float] = {}
    for t in tickers:
        price = float(prices.get(t, float("nan")))
        if not pd.isna(price):
            actual_weights[t] = (positions.loc[t, "shares"] * price) / portfolio_total

    all_tickers = sorted(set(model_weights) | set(actual_weights))

    action_rows = []
    for t in all_tickers:
        in_model = t in model_weights
        in_actual = t in actual_weights
        mw = model_weights.get(t, 0.0)
        aw = actual_weights.get(t, 0.0)
        price = float(prices.get(t, float("nan")))
        drift = mw - aw

        if in_model and not in_actual:
            action = "Buy"
            target_value = mw * portfolio_total
            shares_to_trade = target_value / price if not pd.isna(price) and price > 0 else float("nan")
            est_value = target_value
        elif in_actual and not in_model:
            action = "Exit"
            shares_to_trade = -positions.loc[t, "shares"] if t in positions.index else float("nan")
            est_value = aw * portfolio_total
        elif drift > threshold_pct:
            action = "Add"
            delta_value = drift * portfolio_total
            shares_to_trade = delta_value / price if not pd.isna(price) and price > 0 else float("nan")
            est_value = delta_value
        elif drift < -threshold_pct:
            action = "Trim"
            delta_value = abs(drift) * portfolio_total
            shares_to_trade = -delta_value / price if not pd.isna(price) and price > 0 else float("nan")
            est_value = delta_value
        else:
            action = "Hold"
            shares_to_trade = float("nan")
            est_value = float("nan")

        name = (
            ticker_info.loc[t, "name"]
            if not ticker_info.empty and t in ticker_info.index and "name" in ticker_info.columns
            else t
        )
        action_rows.append({
            "Action": action,
            "Ticker": t,
            "Name": name,
            "Actual Wt": aw,
            "Model Wt": mw,
            "Shares to Trade": round(shares_to_trade, 4) if not pd.isna(shares_to_trade) else float("nan"),
            "Est. Value (£)": round(est_value, 2) if not pd.isna(est_value) else float("nan"),
        })

    action_df = pd.DataFrame(action_rows)

    trades_needed = int((action_df["Action"] != "Hold").sum())
    matching = int((action_df["Action"] == "Hold").sum())
    model_n = len(model_weights)
    largest_drift = float(
        (action_df["Actual Wt"] - action_df["Model Wt"]).abs().max()
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Portfolio Value", f"£{portfolio_total:,.0f}")
    m2.metric("Matching model", f"{matching} / {model_n}")
    m3.metric("Largest drift", f"{largest_drift:.1%}")
    m4.metric("Trades needed", str(trades_needed))

    _ACTION_COLORS = {
        "Buy":  "background-color: #d4edda",
        "Add":  "background-color: #d4edda",
        "Exit": "background-color: #f8d7da",
        "Trim": "background-color: #f8d7da",
        "Hold": "",
    }

    def _color_row(row):
        color = _ACTION_COLORS.get(row["Action"], "")
        return [color] * len(row)

    styled = (
        action_df.style
        .apply(_color_row, axis=1)
        .format({
            "Actual Wt": "{:.1%}",
            "Model Wt": "{:.1%}",
            "Est. Value (£)": "£{:,.0f}",
        }, na_rep="—")
    )
    st.dataframe(styled, hide_index=True, use_container_width=True)

    # ── Rank Migration ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Rank Migration")
    st.caption(
        "How your actual holdings, or any past model portfolio, have moved through "
        "the signal ranking of the run selected above."
    )
    _render_rank_migration(
        model_data,
        extra_cohorts={"My actual holdings": list(positions.index)},
        key_prefix="t212_rank",
    )

    # ── Holdings Overlap ───────────────────────────────────────────────────────
    st.divider()
    st.subheader("Holdings Overlap")

    in_both = sorted(set(model_weights) & set(actual_weights))
    model_only = sorted(set(model_weights) - set(actual_weights))
    actual_only = sorted(set(actual_weights) - set(model_weights))

    ov1, ov2, ov3 = st.columns(3)
    with ov1:
        st.caption(f"In both ({len(in_both)})")
        for t in in_both:
            st.write(t)
    with ov2:
        st.caption(f"Model only — not yet bought ({len(model_only)})")
        for t in model_only:
            st.write(t)
    with ov3:
        st.caption(f"Actual only — not in model ({len(actual_only)})")
        for t in actual_only:
            st.write(t)

    # ── Realised Correlation ───────────────────────────────────────────────────
    st.divider()
    st.subheader("Realised Correlation")

    if len(tickers) < 2:
        st.info("At least 2 holdings required for correlation analysis.")
    else:
        import plotly.graph_objects as _go_corr
        import numpy as _np

        _window_opts = {"1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252}
        _win_label = st.selectbox(
            "Lookback window", list(_window_opts.keys()), index=1, key="corr_window",
        )
        _win_days = _window_opts[_win_label]

        # Fetch enough history for both the heatmap window and the rolling series.
        _corr_start = (
            pd.Timestamp.today() - pd.Timedelta(days=max(_win_days * 3, 400))
        ).strftime("%Y-%m-%d")
        with st.spinner("Fetching price history for correlation…"):
            _corr_prices = _cached_prices_since(tuple(sorted(tickers)), _corr_start)

        if _corr_prices.empty:
            st.info("Could not fetch price history for correlation analysis.")
        else:
            _corr_rets = _corr_prices.pct_change().dropna(how="all")

            # Correlation matrix over the selected window
            _recent = _corr_rets.tail(_win_days).dropna(axis=1, how="any")

            if _recent.shape[1] >= 2 and len(_recent) >= 5:
                _corr_mat = _recent.corr()

                _col_cm, _col_ts = st.columns(2)

                with _col_cm:
                    st.caption(f"Correlation matrix — last {_win_label}")
                    _hm = _go_corr.Figure(_go_corr.Heatmap(
                        z=_corr_mat.values,
                        x=_corr_mat.columns.tolist(),
                        y=_corr_mat.index.tolist(),
                        zmin=-1, zmax=1,
                        colorscale="RdBu",
                        text=[[f"{v:.2f}" for v in row] for row in _corr_mat.values],
                        texttemplate="%{text}",
                        textfont=dict(size=10),
                        hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>",
                    ))
                    _hm.update_layout(
                        height=max(300, len(_corr_mat) * 42 + 60),
                        margin=dict(l=60, r=20, t=20, b=60),
                        template="plotly_white",
                    )
                    st.plotly_chart(_hm, use_container_width=True)

                with _col_ts:
                    st.caption(f"Average pairwise correlation — rolling {_win_label}")
                    _roll_corr: list[float] = []
                    _roll_dates: list = []
                    _valid_cols = _corr_rets.dropna(axis=1, how="all").columns
                    _r = _corr_rets[_valid_cols]
                    for _i in range(_win_days - 1, len(_r)):
                        _w = _r.iloc[_i - _win_days + 1: _i + 1].dropna(axis=1)
                        if _w.shape[1] < 2:
                            continue
                        _cm = _w.corr().values
                        _iu = _np.triu_indices(_cm.shape[0], k=1)
                        _roll_corr.append(float(_np.mean(_cm[_iu])))
                        _roll_dates.append(_r.index[_i])

                    if _roll_corr:
                        _ac_fig = _go_corr.Figure(_go_corr.Scatter(
                            x=_roll_dates, y=_roll_corr,
                            mode="lines",
                            line=dict(color="#4C72B0", width=1.5),
                            hovertemplate="Avg corr: %{y:.2f}<extra></extra>",
                        ))
                        _ac_fig.add_hline(y=0, line_color="#cccccc", line_width=0.8)
                        _ac_fig.update_layout(
                            height=max(300, len(_corr_mat) * 42 + 60),
                            yaxis_title="Avg pairwise correlation",
                            yaxis_range=[-1, 1],
                            margin=dict(l=60, r=20, t=20, b=40),
                            template="plotly_white",
                            hovermode="x unified",
                        )
                        st.plotly_chart(_ac_fig, use_container_width=True)
                    else:
                        st.info("Not enough data for rolling correlation with selected window.")
            else:
                st.info(f"Not enough data for selected window ({_win_label}). Try a shorter period.")

    # ── Live TWR reconstruction (shared by performance + reality-check) ───────
    transactions: pd.DataFrame | None = st.session_state.get("t212_transactions")
    twr: pd.Series | None = None
    inception: pd.Timestamp | None = None
    if transactions is not None and not transactions.empty:
        inception = transactions["date"].min()
        inception_str = inception.strftime("%Y-%m-%d")
        all_tx_tickers = sorted(transactions["ticker"].unique().tolist())
        with st.spinner("Fetching daily prices since inception…"):
            daily_prices_all = _cached_prices_since(tuple(all_tx_tickers), inception_str)
        if not daily_prices_all.empty:
            _, twr_full = compute_portfolio_nav(transactions, daily_prices_all)
            if not twr_full.empty:
                twr = twr_full

    # ── Performance Since Inception ────────────────────────────────────────────
    if twr is not None and inception is not None:
        _render_performance_since_inception(model_run_dir, db_path, twr, inception)

        # ── Backtest Reality Check ─────────────────────────────────────────────
        _render_backtest_reality_check(model_run_dir, twr, inception)


def _render_performance_since_inception(
    model_run_dir: str,
    db_path: str,
    twr: pd.Series,
    inception: pd.Timestamp,
) -> None:
    """
    Plot actual portfolio TWR vs model vs benchmark since the first trade date.

    `twr` is the daily time-weighted return series (1.0 at inception),
    reconstructed by the caller so it can be shared with other sections.
    All series are indexed to 100 at inception for easy comparison.

    Model returns are sourced from the most recent run in the DB whose data
    covers the inception date, so the chart stays current without requiring
    the user to manually select the right run.

    Benchmark is always fetched fresh from yfinance.
    """
    import yaml as _yaml
    import plotly.graph_objects as go
    from pathlib import Path as _Path

    st.divider()
    st.subheader("Performance Since Inception")
    st.caption(f"Inception date (first trade): **{inception.date()}**")

    inception_str = inception.strftime("%Y-%m-%d")
    actual_indexed = (twr * 100).rename("Actual Portfolio")

    # ── Model returns: auto-select most recent run covering inception ───────────
    # Iterates runs newest-first and picks the first whose returns.csv has
    # entries after inception. This means the chart updates automatically
    # whenever a fresh run is generated, without the user changing the dropdown.
    model_series = None
    all_runs = list_runs(db_path)
    recent_runs = all_runs[all_runs["run_dir"].notna()].sort_values("run_id", ascending=False)
    for row in recent_runs.itertuples():
        try:
            candidate = load_run_returns(str(row.run_dir))
            if candidate is None or "portfolio_returns_net" not in candidate.columns:
                continue
            mr_since = candidate["portfolio_returns_net"]
            mr_since = mr_since[mr_since.index >= inception]
            if mr_since.empty:
                continue
            model_cum = (1 + mr_since).cumprod()
            model_series = (model_cum / model_cum.iloc[0] * 100).rename("Model")
            break
        except Exception:
            continue

    if model_series is None:
        st.info(
            "No model run found covering the live period. "
            "Run `python -m src.main config/uk_smallcap_best.yaml` to generate one."
        )

    # ── Benchmark: always fetch fresh from yfinance ────────────────────────────
    # Read benchmark ticker from the selected run's config so it works for any
    # strategy and is always current regardless of when the run was generated.
    bm_series = None
    try:
        run_cfg = _yaml.safe_load((_Path(model_run_dir) / "config.yaml").read_text())
        bm_ticker = run_cfg.get("benchmark", {}).get("ticker")
        bm_name = run_cfg.get("benchmark", {}).get("name", bm_ticker)
    except Exception:
        bm_ticker, bm_name = None, None

    if bm_ticker:
        bm_prices = _cached_prices_since((bm_ticker,), inception_str)
        if not bm_prices.empty:
            bm_col = bm_prices.iloc[:, 0].dropna()
            if len(bm_col) > 1:
                bm_ret = bm_col.pct_change().dropna()
                bm_cum = (1 + bm_ret).cumprod()
                bm_series = (bm_cum / bm_cum.iloc[0] * 100).rename(bm_name or "Benchmark")

    # ── Chart ──────────────────────────────────────────────────────────────────
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=actual_indexed.index, y=actual_indexed.values,
        mode="lines", name="Actual Portfolio",
        line=dict(color="#2196F3", width=2),
    ))
    if model_series is not None:
        fig.add_trace(go.Scatter(
            x=model_series.index, y=model_series.values,
            mode="lines", name="Model",
            line=dict(color="#4CAF50", width=2, dash="dash"),
        ))
    if bm_series is not None:
        fig.add_trace(go.Scatter(
            x=bm_series.index, y=bm_series.values,
            mode="lines", name=bm_series.name,
            line=dict(color="#9E9E9E", width=1.5, dash="dot"),
        ))
    fig.add_hline(y=100, line_color="rgba(0,0,0,0.2)", line_dash="solid", line_width=1)
    fig.update_layout(
        yaxis_title="Indexed return (100 = inception)",
        xaxis_title=None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(t=40, b=20),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Summary metrics ────────────────────────────────────────────────────────
    import numpy as _np_perf

    actual_total = float(twr.iloc[-1] - 1) if len(twr) > 0 else float("nan")
    model_total = float(model_series.iloc[-1] / 100 - 1) if model_series is not None else None
    bm_total = float(bm_series.iloc[-1] / 100 - 1) if bm_series is not None else None

    # Compute risk stats from daily TWR sub-period returns
    daily_twr_rets = twr.pct_change().dropna()
    if len(daily_twr_rets) >= 2:
        ann_vol = float(daily_twr_rets.std() * _np_perf.sqrt(252))
        running_max = twr.cummax()
        max_dd = float((twr / running_max - 1).min())
        sharpe = float(daily_twr_rets.mean() / daily_twr_rets.std() * _np_perf.sqrt(252)) if daily_twr_rets.std() > 0 else float("nan")
    else:
        ann_vol = max_dd = sharpe = float("nan")

    n_days = len(twr)

    # Row 1: return metrics
    n_ret_cols = 1 + (1 if model_total is not None else 0) + (1 if bm_total is not None else 0) + 1
    ret_cols = st.columns(n_ret_cols)
    ret_cols[0].metric(
        "Actual return",
        f"{actual_total:.1%}" if not pd.isna(actual_total) else "—",
    )
    _ci = 1
    if model_total is not None:
        ret_cols[_ci].metric(
            "Model return",
            f"{model_total:.1%}",
            delta=f"{actual_total - model_total:+.1%} vs model" if not pd.isna(actual_total) else None,
        )
        _ci += 1
    if bm_total is not None:
        ret_cols[_ci].metric(
            "Benchmark return",
            f"{bm_total:.1%}",
            delta=f"{actual_total - bm_total:+.1%} vs benchmark" if not pd.isna(actual_total) else None,
        )
        _ci += 1
    ret_cols[_ci].metric("Days tracked", str(n_days))

    # Row 2: risk stats
    r2c1, r2c2, r2c3 = st.columns(3)
    r2c1.metric("Realised vol (ann.)", f"{ann_vol:.1%}" if not pd.isna(ann_vol) else "—")
    r2c2.metric("Max drawdown", f"{max_dd:.1%}" if not pd.isna(max_dd) else "—")
    r2c3.metric("Sharpe (ann.)", f"{sharpe:.2f}" if not pd.isna(sharpe) else "—",
                help="Annualised Sharpe ratio assuming zero risk-free rate.")

    st.caption(
        "Return is time-weighted (TWR) — additional contributions do not inflate or "
        "deflate the return figure. Model and benchmark are compounded from the "
        "first period-end date on or after inception."
    )


def _render_backtest_reality_check(
    model_run_dir: str,
    twr: pd.Series,
    inception: pd.Timestamp,
) -> None:
    """
    Compare live performance against the empirical distribution of same-length
    rolling windows from the selected model backtest.

    Answers "how likely is my realised performance given the backtest?" by
    computing rolling N-month windows from `portfolio_returns_net` and marking
    the live value on each distribution (cumulative return, realised vol, Sharpe).

    Rationale: the model backtest is the null under which we evaluate the live
    quarter. If the live value sits at (say) the 5th percentile of the backtest
    distribution, either the world has changed or the backtest was optimistic —
    both are reasons to re-evaluate trust in the model.
    """
    import numpy as _np
    from src.analytics.distribution import (
        percentile_rank,
        rolling_window_returns,
        rolling_window_stat,
    )

    st.divider()
    st.subheader("Backtest Reality Check")

    model_rets = load_run_returns(model_run_dir)
    if model_rets is None or "portfolio_returns_net" not in model_rets.columns:
        st.info("Selected model run has no returns data.")
        return

    backtest_monthly = model_rets["portfolio_returns_net"].dropna()
    if len(backtest_monthly) < 6:
        st.info("Model backtest too short to form a distribution.")
        return

    live_days = len(twr)
    n_months = max(1, int(round(live_days / 21)))

    # If the live window is longer than the backtest itself, we can't build a
    # distribution — fall back to a warning rather than silently misleading.
    if n_months >= len(backtest_monthly):
        st.warning(
            f"Live period ({live_days} trading days ≈ {n_months} months) is "
            f"longer than the model backtest ({len(backtest_monthly)} months). "
            "Cannot build a rolling-window distribution."
        )
        return

    st.caption(
        f"Comparing your live **{live_days}-day** (~{n_months}-month) performance against "
        f"every rolling {n_months}-month window of the selected model backtest "
        f"({len(backtest_monthly)} monthly observations total)."
    )

    # ── Live scalars over the tracked period ──────────────────────────────────
    live_return = float(twr.iloc[-1] - 1)
    daily_rets = twr.pct_change().dropna()
    if len(daily_rets) >= 2 and daily_rets.std() > 0:
        live_vol = float(daily_rets.std() * _np.sqrt(252))
        live_sharpe = float(daily_rets.mean() / daily_rets.std() * _np.sqrt(252))
    else:
        live_vol = float("nan")
        live_sharpe = float("nan")

    # ── Backtest distributions over rolling N-month windows ───────────────────
    dist_ret = rolling_window_returns(backtest_monthly, n_months)
    dist_vol = (
        rolling_window_stat(backtest_monthly, n_months, "vol", freq="M")
        if n_months > 1 else pd.Series(dtype=float)
    )
    dist_sharpe = (
        rolling_window_stat(backtest_monthly, n_months, "sharpe", freq="M")
        if n_months > 1 else pd.Series(dtype=float)
    )

    # ── Summary metric row ────────────────────────────────────────────────────
    pct_ret = percentile_rank(dist_ret, live_return)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Live return", f"{live_return:.1%}")
    m2.metric("Backtest median", f"{dist_ret.median():.1%}" if not dist_ret.empty else "—")
    m3.metric(
        "Live percentile",
        f"{pct_ret:.0%}" if not pd.isna(pct_ret) else "—",
        help="Fraction of backtest windows with a return ≤ live. Lower = live is more unusual on the downside.",
    )
    m4.metric(
        "Windows sampled",
        str(len(dist_ret)),
        help="Number of overlapping rolling windows drawn from the backtest.",
    )

    # ── Three side-by-side distribution charts ────────────────────────────────
    c_ret, c_vol, c_sh = st.columns(3)
    with c_ret:
        st.caption("Cumulative return")
        st.plotly_chart(
            distribution_with_marker_chart(
                dist_ret, live_return, "Live", "Return", is_pct=True,
            ),
            use_container_width=True,
        )
    with c_vol:
        st.caption("Realised vol (annualised)")
        if not dist_vol.empty and not pd.isna(live_vol):
            st.plotly_chart(
                distribution_with_marker_chart(
                    dist_vol, live_vol, "Live", "Vol", is_pct=True,
                ),
                use_container_width=True,
            )
        else:
            st.info("Not enough data for vol distribution.")
    with c_sh:
        st.caption("Sharpe (annualised)")
        if not dist_sharpe.empty and not pd.isna(live_sharpe):
            st.plotly_chart(
                distribution_with_marker_chart(
                    dist_sharpe, live_sharpe, "Live", "Sharpe", is_pct=False,
                ),
                use_container_width=True,
            )
        else:
            st.info("Not enough data for Sharpe distribution.")

    st.caption(
        "Backtest distributions use overlapping rolling windows, so the samples are not "
        "statistically independent — treat percentiles as descriptive, not a formal p-value. "
        "If your live percentile is very low across all three panels, the backtest may be "
        "over-fit or the market regime has shifted."
    )


_DECISIONS_PATH = Path(__file__).resolve().parents[2] / "data" / "decisions.csv"


def _render_decisions(db_path: str) -> None:
    """
    Record and evaluate discretionary departures from the model portfolio.

    The model is the benchmark. A divergence is recorded as a *group*: names
    kept or added that the model did not hold, against model names skipped or
    sold. Attribution nets across the group, because that is how the decision
    is actually made — "I kept these and skipped those" — rather than forcing
    an artificial one-for-one pairing. Each ticker keeps its own reason and
    rationale, which is what aggregates into a usable pattern.
    """
    from src.analytics.discretion import (
        REASON_CODES, SIDES, attribution_by_reason, book_divergence,
        decision_attribution, empty_decisions, group_summary, load_decisions,
        save_decisions, validate_decisions,
    )

    st.caption(
        "Track the calls you make against the model and what they cost or earned. "
        "Rows sharing a **group** net against each other as one basket."
    )

    runs = list_runs(db_path)
    if runs.empty or "run_dir" not in runs.columns:
        st.info("No model runs in database. Run a strategy first.")
        return

    dir_map = {
        _run_label(row): (row.run_dir, row.run_id)
        for row in _runs_newest_first(runs).itertuples()
        if pd.notna(getattr(row, "run_dir", None))
    }
    if not dir_map:
        st.info("No runs with saved artifacts found.")
        return

    selected_label = st.selectbox(
        "Model run these decisions are measured against",
        list(dir_map.keys()), key="dec_run",
        help="Pins the counterfactual. Most recent run first.",
    )
    run_dir, run_id = dir_map[selected_label]

    try:
        model = load_run_data(run_dir)
    except FileNotFoundError:
        st.error("Run artifacts not found for the selected model.")
        return

    weights, scores = model.get("weights"), model.get("scores")
    if weights is None or weights.empty:
        st.warning("Selected run has no weights.")
        return

    r_dates = rebalance_dates(weights)
    if len(r_dates) == 0:
        st.warning("Selected run has no rebalances.")
        return
    current_rebalance = pd.Timestamp(r_dates[-1])
    model_weights = weights.loc[current_rebalance]
    model_weights = model_weights[model_weights > 0]
    universe = (
        sorted(scores.columns.tolist()) if scores is not None
        else sorted(weights.columns.tolist())
    )

    ledger = load_decisions(_DECISIONS_PATH)

    # -- Editor ------------------------------------------------------------
    st.subheader("Decision ledger")
    n_inc = int((ledger["side"] == "include").sum()) if not ledger.empty else 0
    n_exc = int((ledger["side"] == "exclude").sum()) if not ledger.empty else 0
    implied = max(len(model_weights) - n_exc + n_inc, 1)
    st.caption(
        f"Model holds **{len(model_weights)}** names at {current_rebalance:%d %b %Y}. "
        f"Ledger records {n_inc} include(s) and {n_exc} exclude(s), implying an "
        f"**{implied}**-position book at {1 / implied:.2%} each. "
        "Rows sharing a group id net together; the default group is the rebalance date."
    )

    edited = st.data_editor(
        ledger if not ledger.empty else empty_decisions(),
        num_rows="dynamic", hide_index=True, use_container_width=True,
        key="dec_editor",
        column_config={
            "rebalance_date": st.column_config.TextColumn(
                "Signal date", default=str(current_rebalance.date()), width="small",
                help="The model's rebalance date — pins which portfolio you diverged from."),
            "executed_on": st.column_config.TextColumn(
                "Executed", width="small",
                help="When you actually traded. Blank uses the signal date. Returns are "
                     "measured from here, so a late trade is not credited with the "
                     "price action before it."),
            "run_id": st.column_config.TextColumn("Run", default=run_id, width="small"),
            "group_id": st.column_config.TextColumn(
                "Group", default=f"{current_rebalance.date()}-rebalance", width="small",
                help="Rows with the same group id are attributed as one basket."),
            "side": st.column_config.SelectboxColumn(
                "Side", options=SIDES, default="include", width="small",
                help="include = held against the model; exclude = model name skipped or sold."),
            "ticker": st.column_config.SelectboxColumn(
                "Ticker", options=universe, width="small"),
            "model_rank": st.column_config.NumberColumn("Model rank", width="small"),
            "reason_code": st.column_config.SelectboxColumn(
                "Reason", options=REASON_CODES, width="small"),
            "rationale": st.column_config.TextColumn(
                "Rationale", width="large", required=True),
            "notion_url": st.column_config.LinkColumn("Notion", width="small"),
            "weight": st.column_config.TextColumn(
                "Weight", width="small",
                help=f"Blank = {1 / implied:.2%} (1 / position count)"),
            "recorded_on": st.column_config.TextColumn("Recorded", width="small"),
            "closed_on": st.column_config.TextColumn("Closed", width="small"),
        },
    )

    errors = validate_decisions(edited, universe=universe)
    if errors:
        st.error("Fix these before saving:\n\n" + "\n".join(f"- {e}" for e in errors))

    if st.button("Save ledger", type="primary", disabled=bool(errors), key="dec_save"):
        to_save = edited.copy()
        today = pd.Timestamp.today().strftime("%Y-%m-%d")
        # Stamped on first save and left alone, so it records when a decision
        # was first written rather than when it was last edited.
        to_save["recorded_on"] = [
            r if str(r).strip() else today for r in to_save.get("recorded_on", "")
        ]
        save_decisions(to_save, _DECISIONS_PATH)
        st.success(
            f"Saved {len(to_save)} row(s) to data/decisions.csv — "
            "commit it to timestamp the record."
        )
        st.cache_data.clear()

    # -- Evaluation --------------------------------------------------------
    st.divider()
    st.subheader("Did the calls work?")

    full = load_decisions(_DECISIONS_PATH)
    if full.empty:
        st.info("No decisions recorded yet. Add a row above to start tracking.")
        return

    tickers = sorted(
        {t for t in full["ticker"].astype(str).str.strip() if t} | set(model_weights.index)
    )
    earliest = pd.to_datetime(full["rebalance_date"], errors="coerce").min()
    if pd.isna(earliest):
        st.warning("No valid rebalance dates in the ledger.")
        return

    prices = _cached_prices_since(
        tuple(tickers), (earliest - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    )
    if prices.empty:
        st.warning("Could not fetch prices for the recorded tickers.")
        return

    att = decision_attribution(full, prices, default_weight=1.0 / implied)
    if att.empty:
        st.info("Nothing to evaluate yet.")
        return

    groups = group_summary(att)
    div = book_divergence(model_weights, full, prices, rebalance_date=current_rebalance)

    # The exact book difference is the honest headline: it includes the effect
    # of changing the number of positions, which the basket view cannot see.
    total = float(div["contribution"].sum()) if not div.empty else float("nan")
    scored = att.dropna(subset=["contribution"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Decisions", str(len(att)))
    m2.metric("Book divergence", "-" if pd.isna(total) else f"{total:+.2%}",
              help="Exact: actual book return minus model book return.")
    m3.metric("Hit rate", "-" if scored.empty else f"{(scored['contribution'] > 0).mean():.0%}")
    m4.metric("Unpriced", str(int(att["contribution"].isna().sum())))

    def _colour(col):
        return [
            "" if pd.isna(v) or v == 0
            else ("background-color: #d4edda" if v > 0 else "background-color: #f8d7da")
            for v in col
        ]

    st.markdown(
        "**Per decision** — contribution is the name's return against its group "
        "average, signed by side."
    )
    st.dataframe(
        att[["rebalance_date", "group_id", "side", "ticker", "reason_code",
             "days_held", "asset_return", "weight", "contribution"]]
        .style.apply(_colour, subset=["contribution"])
        .format({"asset_return": "{:+.1%}", "weight": "{:.2%}",
                 "contribution": "{:+.2%}"}, na_rep="-"),
        hide_index=True, use_container_width=True,
    )

    if not groups.empty:
        st.markdown(
            "**By group** — the basket swap: mean include return against mean "
            "exclude return."
        )
        st.dataframe(
            groups.style.apply(_colour, subset=["net_contribution"]).format(
                {"include_return": "{:+.1%}", "exclude_return": "{:+.1%}",
                 "net_contribution": "{:+.2%}"}, na_rep="-"),
            hide_index=True, use_container_width=True,
        )
        if (~groups["balanced"]).any():
            st.caption(
                "Unbalanced group(s): includes and excludes differ in number, so the "
                "position count changed. The basket figure cannot capture the effect "
                "of that — read the exact decomposition below instead."
            )

    if not div.empty:
        st.markdown(
            "**Exact book divergence** — every position's weight change times its "
            "return. Sums to the true difference between your book and the model's, "
            "including the dilution of retained names when the position count changes."
        )
        st.dataframe(
            div.style.apply(_colour, subset=["contribution"]).format(
                {"weight_model": "{:.2%}", "weight_actual": "{:.2%}",
                 "weight_diff": "{:+.2%}", "asset_return": "{:+.1%}",
                 "contribution": "{:+.3%}"}, na_rep="-"),
            hide_index=True, use_container_width=True,
        )
        by_role = div.groupby("role")["contribution"].sum()
        if len(by_role):
            cols = st.columns(len(by_role))
            for col, (role, value) in zip(cols, by_role.items()):
                col.metric(str(role).title(), f"{value:+.2%}")

    by_reason = attribution_by_reason(att)
    if not by_reason.empty:
        st.markdown("**By reason code** — where a pattern will show up first.")
        st.dataframe(
            by_reason.style.format({"hit_rate": "{:.0%}",
                                    "total_contribution": "{:+.2%}"}),
            hide_index=True, use_container_width=True,
        )

    st.warning(
        "**Read these numbers with care.** At a handful of decisions a quarter, "
        "against single-stock dispersion of tens of percent, this cannot separate "
        "skill from luck for years. Its near-term value is the discipline of writing "
        "the reason down before the outcome, and spotting systematic bias — not the "
        "running total."
    )


@st.cache_data(ttl=3600)
def _cached_prices_since(tickers: tuple[str, ...], start_date: str) -> pd.DataFrame:
    """Cached daily price download from start_date to today. Refreshes hourly."""
    return fetch_prices_since(list(tickers), start_date)


# ── Overlay Evaluation ────────────────────────────────────────────────────────

def _render_overlay_eval(db_path: str) -> None:
    from src.experiments.overlay_eval import DEFAULT_OVERLAY_CONFIGS, overlay_summary

    st.markdown(
        "Test whether risk management overlays add value **on average** across your "
        "existing strategies. Select baseline runs below, choose overlay presets, then "
        "run the evaluation. Delta metrics show overlay minus baseline (positive = better "
        "for return/ratio metrics; negative = better for drawdown/vol)."
    )

    runs = list_runs(db_path)
    if runs.empty:
        st.info("No runs in database. Run some strategies first.")
        return

    # Only offer baseline runs (no overlay already applied)
    if "overlay_type" in runs.columns:
        baseline_mask = runs["overlay_type"].isna() | (runs["overlay_type"] == "")
        baseline_runs = runs[baseline_mask]
    else:
        baseline_runs = runs

    if baseline_runs.empty:
        st.info("No baseline runs (without overlay) found in database.")
        return

    # ── Run selector ───────────────────────────────────────────────────────────
    st.subheader("1. Select baseline runs to evaluate")

    dir_map = {
        _run_label(row): row.run_dir
        for row in baseline_runs.itertuples()
        if pd.notna(getattr(row, "run_dir", None))
    }
    all_labels = list(dir_map.keys())
    selected_labels = st.multiselect(
        "Baseline runs",
        options=all_labels,
        default=all_labels[:min(5, len(all_labels))],
        help="Select the strategies you want to test overlays against.",
    )

    # ── Overlay preset selector ────────────────────────────────────────────────
    st.subheader("2. Choose overlay presets")
    st.caption(
        "These parameters are pre-specified by practitioner convention — not tuned to your data. "
        "Comparing across all of them lets you see if any broad category (stop-loss vs MA) "
        "consistently adds value."
    )

    preset_labels = [ov["label"] for ov in DEFAULT_OVERLAY_CONFIGS]
    selected_presets = st.multiselect(
        "Overlay presets",
        options=preset_labels,
        default=preset_labels,
    )
    overlay_configs = [ov for ov in DEFAULT_OVERLAY_CONFIGS if ov["label"] in selected_presets]

    if not selected_labels:
        st.warning("Select at least one baseline run.")
        return
    if not overlay_configs:
        st.warning("Select at least one overlay preset.")
        return

    run_dirs = [dir_map[l] for l in selected_labels]
    n_jobs = len(run_dirs) * len(overlay_configs)
    st.info(
        f"**{len(run_dirs)} baseline runs × {len(overlay_configs)} overlay presets = "
        f"{n_jobs} backtests to run.** Prices are downloaded once per unique universe config."
    )

    # ── Run button ─────────────────────────────────────────────────────────────
    st.subheader("3. Run evaluation")

    if st.button("▶  Run Overlay Evaluation", use_container_width=True, type="primary"):
        log_placeholder = st.empty()
        with st.spinner(f"Running {n_jobs} overlay backtests..."):
            try:
                results_df = _run_overlay_eval(run_dirs, overlay_configs)
                st.session_state["overlay_eval_results"] = results_df
                log_placeholder.empty()
                st.success(f"Done — {len(results_df)} (strategy, overlay) pairs evaluated.")
            except Exception as e:
                st.error(f"Evaluation failed: {e}")
                return

    # ── Results ────────────────────────────────────────────────────────────────
    results_df: pd.DataFrame | None = st.session_state.get("overlay_eval_results")
    if results_df is None or results_df.empty:
        st.info("Results will appear here after running the evaluation.")
        return

    st.divider()
    st.subheader("4. Results")

    summary = overlay_summary(results_df)

    # ── Summary table ──────────────────────────────────────────────────────────
    st.markdown("**Summary across strategies** — median delta and % of strategies improved")

    _KEY_METRICS = ["Sharpe", "Calmar", "MaxDrawdown", "CAGR", "Sortino", "Volatility"]
    summary_display_cols = (
        [f"median_delta_{m}" for m in _KEY_METRICS if f"median_delta_{m}" in summary.columns]
        + [f"pct_improved_{m}" for m in _KEY_METRICS if f"pct_improved_{m}" in summary.columns]
        + ["n_strategies"]
    )
    summary_display = summary[[c for c in summary_display_cols if c in summary.columns]].copy()

    # Friendly column names
    rename = {}
    for m in _KEY_METRICS:
        rename[f"median_delta_{m}"] = f"Δ {m} (median)"
        rename[f"pct_improved_{m}"] = f"% improved {m}"
    rename["n_strategies"] = "N strategies"

    pct_fmt = {rename[c]: "{:.0%}" for c in summary_display.columns if "pct_improved" in c}
    delta_pct = {rename[c]: "{:+.2%}" for c in summary_display.columns
                 if "median_delta" in c and any(m in c for m in ("CAGR", "MaxDrawdown", "Volatility", "ExcessCAGR"))}
    delta_ratio = {rename[c]: "{:+.3f}" for c in summary_display.columns
                   if "median_delta" in c and any(m in c for m in ("Sharpe", "Sortino", "Calmar", "InformationRatio"))}
    fmt = {**pct_fmt, **delta_pct, **delta_ratio}

    st.dataframe(
        summary_display.rename(columns=rename).style.format(fmt, na_rep="—"),
        use_container_width=True,
    )

    # ── Bar chart: median delta-Sharpe and delta-MaxDD across overlay presets ──
    st.divider()
    st.markdown("**Median improvement across strategies by overlay preset**")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        if "median_delta_Sharpe" in summary.columns:
            import plotly.graph_objects as go
            fig = go.Figure(go.Bar(
                x=summary.index.tolist(),
                y=summary["median_delta_Sharpe"].tolist(),
                marker_color=["#2ecc71" if v > 0 else "#e74c3c"
                               for v in summary["median_delta_Sharpe"].fillna(0)],
                text=[f"{v:+.3f}" if pd.notna(v) else "—"
                      for v in summary["median_delta_Sharpe"]],
                textposition="outside",
            ))
            fig.update_layout(
                title="Median Δ Sharpe (overlay − baseline)",
                xaxis_title="Overlay preset",
                yaxis_title="Δ Sharpe",
                xaxis_tickangle=-30,
                height=400,
            )
            fig.add_hline(y=0, line_dash="dash", line_color="grey")
            st.plotly_chart(fig, use_container_width=True)

    with chart_col2:
        if "median_delta_MaxDrawdown" in summary.columns:
            import plotly.graph_objects as go
            fig2 = go.Figure(go.Bar(
                x=summary.index.tolist(),
                y=summary["median_delta_MaxDrawdown"].tolist(),
                marker_color=["#2ecc71" if v < 0 else "#e74c3c"
                               for v in summary["median_delta_MaxDrawdown"].fillna(0)],
                text=[f"{v:+.1%}" if pd.notna(v) else "—"
                      for v in summary["median_delta_MaxDrawdown"]],
                textposition="outside",
            ))
            fig2.update_layout(
                title="Median Δ Max Drawdown (overlay − baseline)",
                xaxis_title="Overlay preset",
                yaxis_title="Δ Max Drawdown",
                xaxis_tickangle=-30,
                height=400,
            )
            fig2.add_hline(y=0, line_dash="dash", line_color="grey")
            st.plotly_chart(fig2, use_container_width=True)

    # ── Detail table: all (strategy × overlay) pairs ───────────────────────────
    st.divider()
    with st.expander("Per-strategy detail"):
        detail_cols = (
            ["baseline_run", "overlay_label"]
            + [f"delta_{m}" for m in _KEY_METRICS if f"delta_{m}" in results_df.columns]
        )
        detail = results_df[[c for c in detail_cols if c in results_df.columns]].copy()
        detail_rename = {f"delta_{m}": f"Δ {m}" for m in _KEY_METRICS}
        d_pct = {f"Δ {m}": "{:+.2%}" for m in ("CAGR", "MaxDrawdown", "Volatility", "ExcessCAGR") if f"Δ {m}" in detail_rename.values()}
        d_ratio = {f"Δ {m}": "{:+.3f}" for m in ("Sharpe", "Sortino", "Calmar", "InformationRatio") if f"Δ {m}" in detail_rename.values()}
        st.dataframe(
            detail.rename(columns=detail_rename).style.format({**d_pct, **d_ratio}, na_rep="—"),
            hide_index=True,
            use_container_width=True,
        )


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(page_title="Quantamental Research Dashboard", layout="wide")
    st.title("Quantamental Research Dashboard")

    db_path, run_dir = _render_sidebar()

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs(
        ["Strategy Comparison", "Overview", "Risk", "Portfolio", "Attribution", "Signal",
         "My Portfolio", "Qualitative Decisions", "Overlay Evaluation"]
    )

    with tab1:
        _render_compare(db_path)

    with tab7:
        _render_my_portfolio(db_path)

    with tab8:
        _render_decisions(db_path)

    with tab9:
        _render_overlay_eval(db_path)

    if not run_dir:
        for tab in (tab2, tab3, tab4, tab5, tab6):
            with tab:
                st.info("Select a run from the sidebar to explore it here.")
        return

    try:
        data = load_run_data(run_dir)
    except FileNotFoundError as e:
        st.error(f"Run artifacts not found: {e}")
        return

    run_name = Path(run_dir).name

    with tab2:
        st.caption(f"Analysing: {run_name}")
        _render_overview(data, run_name)
    with tab3:
        st.caption(f"Analysing: {run_name}")
        _render_risk(data)
    with tab4:
        st.caption(f"Analysing: {run_name}")
        _render_portfolio(data)
    with tab5:
        st.caption(f"Analysing: {run_name}")
        _render_attribution(data)
    with tab6:
        st.caption(f"Analysing: {run_name}")
        _render_signal(data)


# Streamlit executes this script with __name__ == "__main__", so the app still
# starts normally under `streamlit run`. The guard keeps the module importable
# (for tests) without launching the dashboard and its network calls as a side
# effect of the import.
if __name__ == "__main__":
    main()
