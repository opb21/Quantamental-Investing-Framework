import pandas as pd
import pytest

from src.io.trading212 import positions_on


def _log() -> pd.DataFrame:
    rows = [
        ("2026-05-14", "AAA.L", 100.0),
        ("2026-05-14", "BBB.L", 50.0),
        ("2026-07-24", "AAA.L", 0.5),     # dividend reinvestment
        ("2026-09-29", "BBB.L", -50.0),   # sold out at the rebalance
        ("2026-09-29", "CCC.L", 20.0),    # bought at the rebalance
        ("2026-11-06", "CCC.L", 0.1),
    ]
    return pd.DataFrame(
        [{"date": pd.Timestamp(d), "ticker": t, "shares": s, "price": 1.0, "value_gbp": 0.0}
         for d, t, s in rows]
    )


def test_includes_trades_on_the_as_of_day():
    pos = positions_on(_log(), "2026-09-29")
    assert pos.to_dict() == {"AAA.L": pytest.approx(100.5), "CCC.L": pytest.approx(20.0)}


def test_excludes_later_trades():
    pos = positions_on(_log(), "2026-09-28")
    assert pos.to_dict() == {"AAA.L": pytest.approx(100.5), "BBB.L": pytest.approx(50.0)}


def test_time_of_day_in_as_of_is_ignored():
    assert positions_on(_log(), "2026-09-29 08:00").index.tolist() == ["AAA.L", "CCC.L"]


def test_before_first_trade_is_empty():
    assert positions_on(_log(), "2026-01-01").empty
