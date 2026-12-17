"""
Trading212 CSV export parser.

Trading212 lets users export their full transaction history from:
  Invest tab → History → (menu) → Export CSV

The CSV contains one row per transaction. This module parses it into
a current-positions DataFrame and provides a helper to fetch live prices.
"""
import io

import pandas as pd
import yfinance as yf


# Actions T212 uses for buys and sells
_BUY_ACTIONS = {"market buy", "limit buy", "stop buy"}
_SELL_ACTIONS = {"market sell", "limit sell", "stop sell"}


def parse_t212_csv(
    file_obj,
    ticker_suffix: str = ".L",
) -> pd.DataFrame:
    """
    Parse a Trading212 transaction history CSV export into current positions.

    Parameters
    ----------
    file_obj : file-like object or path
        The CSV exported from Trading212 (History → Export CSV).
    ticker_suffix : str
        Suffix appended to each ticker so it matches yfinance / model format.
        Default ".L" for LSE-listed UK stocks.

    Returns
    -------
    pd.DataFrame
        Indexed by ticker (with suffix), columns:
            shares          : net shares currently held (buys - sells)
            avg_cost        : average buy price per share (account currency)
            total_invested  : total spent on buys (account currency)
        Only rows where net shares > 0 are returned.

    Notes
    -----
    Average cost = total_spent_on_buys / total_shares_bought.
    This matches the "average cost" method shown in the T212 app.
    """
    if isinstance(file_obj, (str, bytes)):
        df = pd.read_csv(file_obj)
    else:
        # Streamlit UploadedFile — read bytes then wrap
        content = file_obj.read()
        df = pd.read_csv(io.BytesIO(content))

    # Normalise column names: strip whitespace, lower for matching
    df.columns = df.columns.str.strip()

    # Identify required columns (T212 uses consistent names)
    _required = ["Action", "Ticker", "No. of shares", "Price / share"]
    missing = [c for c in _required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns in T212 CSV: {missing}. "
            f"Found: {list(df.columns)}"
        )

    df["_action_lower"] = df["Action"].str.strip().str.lower()
    is_buy = df["_action_lower"].isin(_BUY_ACTIONS)
    is_sell = df["_action_lower"].isin(_SELL_ACTIONS)

    # Filter to trade rows only before processing tickers — non-trade rows
    # (interest, dividends, deposits) have NaN tickers which break str methods.
    df = df[is_buy | is_sell].copy()
    is_buy = is_buy.reindex(df.index)
    is_sell = is_sell.reindex(df.index)

    df["_shares"] = pd.to_numeric(df["No. of shares"], errors="coerce").fillna(0)
    df["_price"] = pd.to_numeric(df["Price / share"], errors="coerce").fillna(0)
    df["_ticker"] = df["Ticker"].astype(str).str.strip()

    if ticker_suffix:
        df["_ticker"] = df["_ticker"].apply(
            lambda t: t if t.endswith(ticker_suffix) else t + ticker_suffix
        )

    rows = []
    for ticker, group in df.groupby("_ticker"):
        buys = group[is_buy.reindex(group.index, fill_value=False)]
        sells = group[is_sell.reindex(group.index, fill_value=False)]

        total_bought_shares = buys["_shares"].sum()
        total_sold_shares = sells["_shares"].sum()
        net_shares = total_bought_shares - total_sold_shares

        if net_shares <= 1e-8:
            continue  # position fully closed

        total_invested = (buys["_shares"] * buys["_price"]).sum()
        avg_cost = total_invested / total_bought_shares if total_bought_shares > 0 else 0.0

        rows.append({
            "ticker": ticker,
            "shares": round(net_shares, 6),
            "avg_cost": round(avg_cost, 4),
            "total_invested": round(total_invested, 2),
        })

    if not rows:
        return pd.DataFrame(
            columns=["shares", "avg_cost", "total_invested"],
            index=pd.Index([], name="ticker"),
        )

    result = pd.DataFrame(rows).set_index("ticker")
    return result.sort_index()


def parse_t212_transactions(
    file_obj,
    ticker_suffix: str = ".L",
) -> pd.DataFrame:
    """
    Parse a T212 CSV into a dated transaction log (all buys and sells).

    Returns
    -------
    pd.DataFrame with columns:
        date      : pd.Timestamp  (date of transaction, time stripped)
        ticker    : str           (with suffix applied)
        shares    : float         (+ve = buy, -ve = sell)
        price     : float         (price per share in T212-reported currency)
        value_gbp : float         (cash spent; +ve = buy, -ve = sell proceeds)
    Sorted ascending by date.
    """
    if isinstance(file_obj, bytes):
        df = pd.read_csv(io.BytesIO(file_obj))
    elif isinstance(file_obj, str):
        df = pd.read_csv(file_obj)
    else:
        content = file_obj.read()
        df = pd.read_csv(io.BytesIO(content) if isinstance(content, bytes) else io.StringIO(content))

    df.columns = df.columns.str.strip()

    # T212 exports vary: the time column may be "Time" or "Time (UTC)".
    # Find it by prefix match so we handle both formats.
    time_col = next((c for c in df.columns if c.startswith("Time")), None)
    _required = ["Action", "Ticker", "No. of shares", "Price / share"]
    missing = [c for c in _required if c not in df.columns]
    if time_col is None:
        missing.append("Time / Time (UTC)")
    if missing:
        raise ValueError(
            f"Missing columns in T212 CSV: {missing}. Found: {list(df.columns)}"
        )

    df["_action_lower"] = df["Action"].str.strip().str.lower()
    is_buy = df["_action_lower"].isin(_BUY_ACTIONS)
    is_sell = df["_action_lower"].isin(_SELL_ACTIONS)
    # Filter to trade rows first — non-trade rows (interest, dividends) have
    # NaN tickers which would break subsequent string operations.
    df = df[is_buy | is_sell].copy()
    is_buy = is_buy.reindex(df.index)

    df["_date"] = pd.to_datetime(df[time_col], dayfirst=False, errors="coerce").dt.normalize()
    df["_shares"] = pd.to_numeric(df["No. of shares"], errors="coerce").fillna(0.0)
    df["_price"] = pd.to_numeric(df["Price / share"], errors="coerce").fillna(0.0)
    df["_ticker"] = df["Ticker"].astype(str).str.strip()
    if ticker_suffix:
        df["_ticker"] = df["_ticker"].apply(
            lambda t: t if t.endswith(ticker_suffix) else t + ticker_suffix
        )

    signed_shares = df["_shares"].where(is_buy, -df["_shares"])

    # T212 exports the total as a "Total" column (GBP) — signs: negative for buys.
    # Flip so value_gbp is +ve for cash spent on buys and -ve for sell proceeds.
    # Handle both "Total (GBP)" (older exports) and "Total" + "Currency (Total)".
    total_col = next(
        (c for c in df.columns if c == "Total (GBP)" or c == "Total"), None
    )
    if total_col:
        value_gbp = -pd.to_numeric(df[total_col], errors="coerce").fillna(0.0)
    else:
        value_gbp = signed_shares * df["_price"]

    result = pd.DataFrame({
        "date":      df["_date"].values,
        "ticker":    df["_ticker"].values,
        "shares":    signed_shares.values,
        "price":     df["_price"].values,
        "value_gbp": value_gbp.values,
    }).dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    return result


def positions_on(transactions: pd.DataFrame, as_of) -> pd.Series:
    """
    Net shares held per ticker at the end of `as_of`, from a
    ``parse_t212_transactions`` log.

    Every trade dated on or before `as_of` counts, so trades on that day
    (e.g. a rebalance) are included. Dividend reinvestments are ordinary buys
    in the log and are counted like any other. Closed positions (net shares
    within rounding of zero) are dropped.
    """
    as_of = pd.Timestamp(as_of).normalize()
    upto = transactions[transactions["date"] <= as_of]
    net = upto.groupby("ticker")["shares"].sum()
    return net[net > 1e-6].sort_index().rename("shares")


def fetch_prices_since(tickers: list[str], start_date: str) -> pd.DataFrame:
    """
    Download daily closing prices from start_date to today for the given tickers.

    Returns DataFrame [dates × tickers]. Missing tickers produce NaN columns.
    """
    if not tickers:
        return pd.DataFrame()
    raw = yf.download(tickers, start=start_date, progress=False, auto_adjust=True)
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        return raw["Close"]
    return raw[["Close"]].rename(columns={"Close": tickers[0]})


def compute_portfolio_nav(
    transactions: pd.DataFrame,
    daily_prices: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """
    Reconstruct daily portfolio NAV and cumulative time-weighted return (TWR).

    TWR eliminates distortion from external cash flows (additional contributions,
    withdrawals), so the return reflects investment performance rather than
    the timing of contributions.

    Algorithm: for each trading day, the sub-period return is computed on the
    holdings carried from the previous day at today's prices, *before* applying
    that day's transactions. New cash injected on a transaction day is not
    counted as a return.

    Parameters
    ----------
    transactions  : output of parse_t212_transactions
    daily_prices  : daily prices [dates × tickers], same price units as T212

    Returns
    -------
    nav : pd.Series  — daily portfolio value (same units as daily_prices)
    twr : pd.Series  — cumulative TWR, 1.0 at inception date
    """
    if transactions.empty or daily_prices.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    inception = transactions["date"].min()
    trading_days = daily_prices.index[daily_prices.index >= inception]
    if len(trading_days) == 0:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    tx_by_date: dict = {d: grp for d, grp in transactions.groupby("date")}

    shares_held: dict[str, float] = {}
    nav_vals: list[float] = []
    twr_vals: list[float] = []
    cumulative_twr = 1.0
    prev_nav: float | None = None

    for day in trading_days:
        # Value of yesterday's holdings at today's prices (excludes today's cash flows)
        nav_before = 0.0
        for ticker, sh in shares_held.items():
            if ticker in daily_prices.columns:
                p = daily_prices.at[day, ticker]
                if not pd.isna(p) and sh > 0:
                    nav_before += sh * p

        # Sub-period TWR return: pure price change on existing holdings
        if prev_nav is not None and prev_nav > 0:
            cumulative_twr *= nav_before / prev_nav

        # Apply today's transactions
        day_tx = tx_by_date.get(day)
        if day_tx is not None:
            for _, row in day_tx.iterrows():
                ticker = row["ticker"]
                shares_held[ticker] = shares_held.get(ticker, 0.0) + float(row["shares"])
                if shares_held[ticker] <= 1e-8:
                    shares_held.pop(ticker, None)

        # End-of-day NAV (includes any new positions opened today)
        nav_end = 0.0
        for ticker, sh in shares_held.items():
            if ticker in daily_prices.columns:
                p = daily_prices.at[day, ticker]
                if not pd.isna(p):
                    nav_end += sh * p

        nav_vals.append(nav_end)
        twr_vals.append(cumulative_twr)
        prev_nav = nav_end

    return (
        pd.Series(nav_vals, index=trading_days, name="nav"),
        pd.Series(twr_vals, index=trading_days, name="twr"),
    )


def fetch_current_prices(tickers: list[str]) -> pd.Series:
    """
    Fetch the latest available close price for each ticker via yfinance.

    Uses a 5-day window and takes the last non-NaN value, which handles
    weekends and public holidays without raising errors.

    Returns
    -------
    pd.Series
        Indexed by ticker. NaN for any ticker that could not be fetched.
    """
    if not tickers:
        return pd.Series(dtype=float)

    raw = yf.download(tickers, period="5d", progress=False, auto_adjust=True)

    if raw.empty:
        return pd.Series({t: float("nan") for t in tickers})

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})

    # Last valid price per ticker
    return close.apply(lambda col: col.dropna().iloc[-1] if col.dropna().shape[0] > 0 else float("nan"))
