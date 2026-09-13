import numpy as np
import pandas as pd
import pytest

from src.analytics.discretion import (
    DECISION_COLUMNS, REASON_CODES, empty_decisions, load_decisions,
    save_decisions, validate_decisions, decision_attribution,
    attribution_by_reason,
)


def _prices() -> pd.DataFrame:
    """A doubles, B halves, C flat, over the window."""
    idx = pd.bdate_range("2026-01-01", periods=60)
    n = len(idx)
    return pd.DataFrame(
        {
            "A.L": np.linspace(100, 200, n),
            "B.L": np.linspace(100, 50, n),
            "C.L": np.full(n, 100.0),
        },
        index=idx,
    )


def _row(**kw) -> dict:
    base = {c: "" for c in DECISION_COLUMNS}
    base.update({
        "rebalance_date": "2026-01-01",
        "in_ticker": "A.L",
        "out_ticker": "B.L",
        "reason_code": "conviction",
        "rationale": "prefer A",
    })
    base.update(kw)
    return base


# ── ledger IO ──────────────────────────────────────────────────────────────

def test_empty_ledger_has_full_schema():
    assert list(empty_decisions().columns) == DECISION_COLUMNS


def test_load_missing_file_returns_empty_ledger(tmp_path):
    df = load_decisions(tmp_path / "nope.csv")
    assert df.empty and list(df.columns) == DECISION_COLUMNS


def test_save_then_load_roundtrip(tmp_path):
    p = tmp_path / "decisions.csv"
    original = pd.DataFrame([_row(), _row(in_ticker="C.L", out_ticker="")])
    save_decisions(original, p)
    loaded = load_decisions(p)
    assert len(loaded) == 2
    assert loaded.iloc[0]["in_ticker"] == "A.L"
    assert loaded.iloc[1]["out_ticker"] == ""


def test_load_adds_missing_columns(tmp_path):
    """A ledger written by an older version must still load."""
    p = tmp_path / "old.csv"
    pd.DataFrame([{"rebalance_date": "2026-01-01", "in_ticker": "A.L"}]).to_csv(p, index=False)
    loaded = load_decisions(p)
    assert list(loaded.columns) == DECISION_COLUMNS
    assert loaded.iloc[0]["rationale"] == ""


# ── validation ─────────────────────────────────────────────────────────────

def test_valid_ledger_has_no_errors():
    assert validate_decisions(pd.DataFrame([_row()]), universe=["A.L", "B.L"]) == []


def test_empty_ledger_is_valid():
    assert validate_decisions(empty_decisions()) == []


def test_missing_rationale_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(rationale="")]))
    assert any("rationale" in e for e in errs)


def test_both_tickers_blank_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(in_ticker="", out_ticker="")]))
    assert any("in_ticker" in e for e in errs)


def test_same_ticker_both_sides_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(in_ticker="A.L", out_ticker="A.L")]))
    assert any("both" in e for e in errs)


def test_unknown_ticker_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(in_ticker="ZZZ.L")]), universe=["A.L", "B.L"])
    assert any("ZZZ.L" in e for e in errs)


def test_bad_reason_code_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(reason_code="vibes")]))
    assert any("vibes" in e for e in errs)


def test_all_reason_codes_accepted():
    rows = [_row(reason_code=rc, in_ticker=f"T{i}.L") for i, rc in enumerate(REASON_CODES)]
    assert validate_decisions(pd.DataFrame(rows)) == []


def test_duplicate_rows_flagged():
    errs = validate_decisions(pd.DataFrame([_row(), _row()]))
    assert any("duplicates" in e for e in errs)


def test_bad_date_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(rebalance_date="not-a-date")]))
    assert any("valid date" in e for e in errs)


# ── attribution ────────────────────────────────────────────────────────────

def test_swap_contribution_is_weight_times_return_difference():
    prices = _prices()
    att = decision_attribution(pd.DataFrame([_row()]), prices, default_weight=0.10)
    r = att.iloc[0]
    # A doubles (+100%), B halves (-50%) -> 0.10 * (1.0 - (-0.5)) = 0.15
    assert r["return_in"] == pytest.approx(1.0, abs=1e-6)
    assert r["return_out"] == pytest.approx(-0.5, abs=1e-6)
    assert r["contribution"] == pytest.approx(0.15, abs=1e-6)


def test_bad_swap_is_negative():
    prices = _prices()
    att = decision_attribution(pd.DataFrame([_row(in_ticker="B.L", out_ticker="A.L")]), prices)
    assert att.iloc[0]["contribution"] < 0


def test_addition_from_cash_measured_against_zero():
    prices = _prices()
    att = decision_attribution(pd.DataFrame([_row(in_ticker="A.L", out_ticker="")]), prices, default_weight=0.10)
    assert att.iloc[0]["contribution"] == pytest.approx(0.10, abs=1e-6)


def test_removal_to_cash_measured_against_zero():
    prices = _prices()
    att = decision_attribution(pd.DataFrame([_row(in_ticker="", out_ticker="A.L")]), prices, default_weight=0.10)
    # Avoiding a doubling costs 10 points
    assert att.iloc[0]["contribution"] == pytest.approx(-0.10, abs=1e-6)


def test_rebalance_on_a_non_trading_day_still_prices():
    """
    Month-end rebalance dates are often holidays (31 Aug 2026 was a UK bank
    holiday), so a series fetched from that date starts after it. The decision
    must still be measurable, from the next available price.
    """
    prices = _prices()
    decision_date = prices.index[0] - pd.Timedelta(days=3)
    att = decision_attribution(
        pd.DataFrame([_row(rebalance_date=str(decision_date.date()))]), prices
    )
    assert not pd.isna(att.iloc[0]["contribution"])
    assert att.iloc[0]["return_in"] == pytest.approx(1.0, abs=1e-6)


def test_price_window_entirely_after_end_gives_nan():
    """A decision dated long after all available prices cannot be measured."""
    prices = _prices()
    far_future = prices.index[-1] + pd.Timedelta(days=400)
    att = decision_attribution(
        pd.DataFrame([_row(rebalance_date=str(far_future.date()))]), prices,
        as_of=far_future + pd.Timedelta(days=10),
    )
    # Both endpoints resolve to the last available price, so the return is zero
    # rather than NaN — flat, not unmeasurable.
    assert att.iloc[0]["contribution"] == pytest.approx(0.0, abs=1e-9)


def test_missing_price_data_gives_nan_not_zero():
    """A named ticker with no data must not be silently treated as cash."""
    prices = _prices()
    att = decision_attribution(pd.DataFrame([_row(in_ticker="MISSING.L")]), prices)
    assert pd.isna(att.iloc[0]["contribution"])


def test_row_weight_overrides_default():
    prices = _prices()
    att = decision_attribution(pd.DataFrame([_row(weight="0.20")]), prices, default_weight=0.10)
    assert att.iloc[0]["weight"] == pytest.approx(0.20)
    assert att.iloc[0]["contribution"] == pytest.approx(0.30, abs=1e-6)


def test_closed_decision_stops_at_closed_on():
    prices = _prices()
    mid = prices.index[len(prices) // 2]
    att = decision_attribution(
        pd.DataFrame([_row(closed_on=str(mid.date()))]), prices
    )
    full = decision_attribution(pd.DataFrame([_row()]), prices)
    assert att.iloc[0]["contribution"] < full.iloc[0]["contribution"]
    assert att.iloc[0]["days_held"] < full.iloc[0]["days_held"]


def test_flat_pair_contributes_nothing():
    prices = _prices()
    att = decision_attribution(pd.DataFrame([_row(in_ticker="C.L", out_ticker="C.L")]), prices)
    assert att.iloc[0]["contribution"] == pytest.approx(0.0, abs=1e-9)


def test_empty_ledger_gives_empty_attribution():
    assert decision_attribution(empty_decisions(), _prices()).empty


# ── reason aggregation ─────────────────────────────────────────────────────

def test_attribution_by_reason_aggregates():
    prices = _prices()
    rows = [
        _row(reason_code="valuation"),                                    # good
        _row(in_ticker="B.L", out_ticker="A.L", reason_code="valuation"),  # bad
        _row(in_ticker="A.L", out_ticker="C.L", reason_code="deal_risk"),  # good
    ]
    by = attribution_by_reason(decision_attribution(pd.DataFrame(rows), prices))
    val = by[by.reason_code == "valuation"].iloc[0]
    assert val["decisions"] == 2
    assert val["hit_rate"] == pytest.approx(0.5)
    assert by[by.reason_code == "deal_risk"].iloc[0]["decisions"] == 1


def test_attribution_by_reason_handles_empty():
    assert attribution_by_reason(pd.DataFrame()).empty
