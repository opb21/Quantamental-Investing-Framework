from pathlib import Path
import pandas as pd


def load_universe(
    csv_path: str | Path,
    ticker_column: str = "ticker",
    ticker_suffix: str = "",
) -> list[str]:
    """Load tickers from a CSV file.

    Parameters
    ----------
    ticker_suffix : str
        Optional suffix appended to every ticker (e.g. ".L" for LSE).
        Trailing dots on the raw ticker are stripped before appending,
        so "TW." + ".L" correctly yields "TW.L" not "TW..L".
    """
    df = pd.read_csv(csv_path)
    tickers = df[ticker_column].dropna().str.strip().tolist()
    if ticker_suffix:
        tickers = [t.rstrip(".") + ticker_suffix for t in tickers]
    return tickers


def load_sector_map(
    csv_path: str | Path,
    ticker_column: str = "ticker",
    sector_column: str = "sector",
    ticker_suffix: str = "",
) -> dict[str, str]:
    """Return {ticker: sector} from a universe CSV with a sector column.

    Returns an empty dict if the sector column is absent or entirely null.
    Applies the same suffix logic as load_universe().
    """
    df = pd.read_csv(csv_path)
    if sector_column not in df.columns:
        return {}
    df = df[[ticker_column, sector_column]].dropna(subset=[ticker_column])
    df[ticker_column] = df[ticker_column].str.strip()
    if ticker_suffix:
        df[ticker_column] = df[ticker_column].str.rstrip(".") + ticker_suffix
    df = df.dropna(subset=[sector_column])
    return dict(zip(df[ticker_column], df[sector_column]))