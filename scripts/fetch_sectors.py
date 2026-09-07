"""
One-off script to populate a 'sector' column in the universe CSV using yfinance.

Usage:
    python scripts/fetch_sectors.py

Reads:  data/universe_uk_smallcap_2026-03.csv
Writes: data/universe_uk_smallcap_2026-03.csv  (adds/overwrites 'sector' column)

After running, review the CSV and manually fix any 'Unknown' entries or
obviously wrong classifications. The CSV is then the authoritative source
for sector assignments used by the backtest.
"""

from pathlib import Path
import time
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "universe_uk_smallcap_2026-03.csv"
TICKER_SUFFIX = ".L"


def fetch_sector(ticker: str) -> str:
    try:
        info = yf.Ticker(ticker).info
        return info.get("sector") or info.get("industryDisp") or "Unknown"
    except Exception:
        return "Unknown"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    tickers_raw = df["ticker"].dropna().str.strip().tolist()
    tickers_full = [t.rstrip(".") + TICKER_SUFFIX for t in tickers_raw]

    print(f"Fetching sectors for {len(tickers_full)} tickers...")
    sectors = []
    for i, (raw, full) in enumerate(zip(tickers_raw, tickers_full)):
        sector = fetch_sector(full)
        sectors.append(sector)
        status = f"[{i+1}/{len(tickers_full)}] {full}: {sector}"
        print(status)
        time.sleep(0.3)  # avoid hammering yfinance

    df["sector"] = sectors
    df.to_csv(CSV_PATH, index=False)
    print(f"\nDone. Saved to {CSV_PATH}")

    unknown = [t for t, s in zip(tickers_full, sectors) if s == "Unknown"]
    if unknown:
        print(f"\n{len(unknown)} tickers returned 'Unknown' — review manually:")
        for t in unknown:
            print(f"  {t}")


if __name__ == "__main__":
    main()
