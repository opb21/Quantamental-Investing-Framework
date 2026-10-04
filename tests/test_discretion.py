import numpy as np
import pandas as pd
import pytest

from src.analytics.discretion import (
    DECISION_COLUMNS, REASON_CODES, SIDES, empty_decisions, load_decisions,
    save_decisions, validate_decisions, decision_attribution, group_summary,
    book_divergence, attribution_by_reason, measurement_start,
)


def _prices() -> pd.DataFrame:
    """A doubles, B halves, C flat, D up 20%, E down 20%."""
    idx = pd.bdate_range("2026-01-01", periods=60)
    n = len(idx)
    return pd.DataFrame(
        {
            "A.L": np.linspace(100, 200, n),
            "B.L": np.linspace(100, 50, n),
            "C.L": np.full(n, 100.0),
            "D.L": np.linspace(100, 120, n),
            "E.L": np.linspace(100, 80, n),
        },
        index=idx,
    )


def _row(**kw) -> dict:
    base = {c: "" for c in DECISION_COLUMNS}
    base.update({
        "rebalance_date": "2026-01-01",
        "group_id": "g1",
        "side": "include",
        "ticker": "A.L",
        "reason_code": "conviction",
        "rationale": "because",
    })
    base.update(kw)
    return base


def _pair() -> pd.DataFrame:
    """One-for-one swap: hold A (doubles) instead of B (halves)."""
    return pd.DataFrame([
        _row(side="include", ticker="A.L"),
        _row(side="exclude", ticker="B.L"),
    ])


# ── ledger IO ──────────────────────────────────────────────────────────────

def test_empty_ledger_has_full_schema():
    assert list(empty_decisions().columns) == DECISION_COLUMNS


def test_load_missing_file_returns_empty_ledger(tmp_path):
    df = load_decisions(tmp_path / "nope.csv")
    assert df.empty and list(df.columns) == DECISION_COLUMNS


def test_save_then_load_roundtrip(tmp_path):
    p = tmp_path / "decisions.csv"
    save_decisions(_pair(), p)
    loaded = load_decisions(p)
    assert len(loaded) == 2
    assert set(loaded["ticker"]) == {"A.L", "B.L"}
    assert set(loaded["side"]) == {"include", "exclude"}


def test_load_migrates_old_pairwise_schema(tmp_path):
    """A ledger in the superseded in_ticker/out_ticker layout still loads."""
    p = tmp_path / "old.csv"
    pd.DataFrame([{
        "rebalance_date": "2026-01-01", "in_ticker": "A.L", "out_ticker": "B.L",
        "reason_code": "conviction", "rationale": "legacy row",
    }]).to_csv(p, index=False)

    loaded = load_decisions(p)
    assert list(loaded.columns) == DECISION_COLUMNS
    assert len(loaded) == 2, "the swap should expand into one row per ticker"
    assert loaded["group_id"].nunique() == 1, "both sides must share a group"
    assert set(loaded["side"]) == {"include", "exclude"}


# ── validation ─────────────────────────────────────────────────────────────

def test_valid_ledger_has_no_errors():
    assert validate_decisions(_pair(), universe=["A.L", "B.L"]) == []


def test_empty_ledger_is_valid():
    assert validate_decisions(empty_decisions()) == []


def test_missing_rationale_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(rationale="")]))
    assert any("rationale" in e for e in errs)


def test_missing_ticker_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(ticker="")]))
    assert any("ticker is required" in e for e in errs)


def test_bad_side_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(side="maybe")]))
    assert any("side must be" in e for e in errs)


def test_all_sides_accepted():
    rows = [_row(side=s, ticker=f"T{i}.L") for i, s in enumerate(SIDES)]
    assert validate_decisions(pd.DataFrame(rows)) == []


def test_unknown_ticker_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(ticker="ZZZ.L")]), universe=["A.L"])
    assert any("ZZZ.L" in e for e in errs)


def test_bad_reason_code_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(reason_code="vibes")]))
    assert any("vibes" in e for e in errs)


def test_all_reason_codes_accepted():
    rows = [_row(reason_code=rc, ticker=f"T{i}.L") for i, rc in enumerate(REASON_CODES)]
    assert validate_decisions(pd.DataFrame(rows)) == []


def test_duplicate_ticker_in_group_flagged():
    errs = validate_decisions(pd.DataFrame([_row(), _row()]))
    assert any("twice" in e for e in errs)


def test_ticker_on_both_sides_of_group_flagged():
    rows = pd.DataFrame([
        _row(side="include", ticker="A.L"),
        _row(side="exclude", ticker="A.L"),
    ])
    errs = validate_decisions(rows)
    assert any("both an include and an exclude" in e for e in errs)


def test_same_ticker_in_different_groups_is_fine():
    rows = pd.DataFrame([
        _row(group_id="g1", side="include", ticker="A.L"),
        _row(group_id="g2", side="exclude", ticker="A.L"),
    ])
    assert validate_decisions(rows) == []


def test_bad_date_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(rebalance_date="not-a-date")]))
    assert any("valid date" in e for e in errs)


# ── pairwise behaviour is preserved ────────────────────────────────────────

def test_pair_nets_to_weight_times_return_difference():
    att = decision_attribution(_pair(), _prices(), default_weight=0.10)
    summary = group_summary(att)
    # A doubles (+100%), B halves (-50%) -> 0.10 * (1.0 - (-0.5)) = 0.15
    assert summary.iloc[0]["net_contribution"] == pytest.approx(0.15, abs=1e-6)


def test_pair_per_ticker_contributions_sum_to_group_total():
    att = decision_attribution(_pair(), _prices(), default_weight=0.10)
    total = group_summary(att).iloc[0]["net_contribution"]
    assert att["contribution"].sum() == pytest.approx(total, abs=1e-6)


def test_bad_pair_is_negative():
    rows = pd.DataFrame([
        _row(side="include", ticker="B.L"),
        _row(side="exclude", ticker="A.L"),
    ])
    assert group_summary(decision_attribution(rows, _prices())).iloc[0]["net_contribution"] < 0


# ── group behaviour ────────────────────────────────────────────────────────

def _group_3v3() -> pd.DataFrame:
    """Keep A (+100%), D (+20%), C (flat) against B (-50%), E (-20%), C-like."""
    return pd.DataFrame([
        _row(side="include", ticker="A.L", reason_code="macro"),
        _row(side="include", ticker="D.L", reason_code="fundamentals"),
        _row(side="include", ticker="C.L", reason_code="turnover"),
        _row(side="exclude", ticker="B.L", reason_code="governance"),
        _row(side="exclude", ticker="E.L", reason_code="valuation"),
        _row(side="exclude", ticker="C.L", reason_code="concentration"),
    ])


def test_group_net_is_basket_difference():
    rows = _group_3v3()
    # C appears on both sides of one group, which validation rejects; use a
    # clean 3v2 variant for the arithmetic check instead.
    rows = rows[rows["ticker"] != "C.L"]
    att = decision_attribution(rows, _prices(), default_weight=0.10)
    s = group_summary(att).iloc[0]
    # includes A (+1.0) and D (+0.2); excludes B (-0.5) and E (-0.2)
    assert s["net_contribution"] == pytest.approx(0.10 * (1.2 - (-0.7)), abs=1e-6)
    assert s["n_include"] == 2 and s["n_exclude"] == 2
    assert bool(s["balanced"])


def test_balanced_group_contributions_sum_to_net():
    rows = pd.DataFrame([
        _row(side="include", ticker="A.L"),
        _row(side="include", ticker="D.L"),
        _row(side="exclude", ticker="B.L"),
        _row(side="exclude", ticker="E.L"),
    ])
    att = decision_attribution(rows, _prices(), default_weight=0.10)
    net = group_summary(att).iloc[0]["net_contribution"]
    assert att["contribution"].sum() == pytest.approx(net, abs=1e-6)


def test_include_beating_group_average_is_positive():
    rows = pd.DataFrame([
        _row(side="include", ticker="A.L"),   # +100%, best in group
        _row(side="exclude", ticker="B.L"),
    ])
    att = decision_attribution(rows, _prices())
    assert att.set_index("ticker").loc["A.L", "contribution"] > 0


def test_exclude_that_outperformed_is_negative():
    """Skipping a name that went on to beat the group should score badly."""
    rows = pd.DataFrame([
        _row(side="include", ticker="E.L"),   # -20%
        _row(side="exclude", ticker="A.L"),   # +100%, should have been held
    ])
    att = decision_attribution(rows, _prices())
    assert att.set_index("ticker").loc["A.L", "contribution"] < 0


def test_unbalanced_group_is_flagged():
    rows = pd.DataFrame([
        _row(side="include", ticker="A.L"),
        _row(side="include", ticker="D.L"),
        _row(side="exclude", ticker="B.L"),
    ])
    s = group_summary(decision_attribution(rows, _prices())).iloc[0]
    assert not bool(s["balanced"])
    assert s["n_include"] == 2 and s["n_exclude"] == 1


def test_include_only_group_measured_against_cash():
    rows = pd.DataFrame([_row(side="include", ticker="A.L")])
    s = group_summary(decision_attribution(rows, _prices(), default_weight=0.10)).iloc[0]
    assert s["net_contribution"] == pytest.approx(0.10, abs=1e-6)


def test_exclude_only_group_measured_against_cash():
    rows = pd.DataFrame([_row(side="exclude", ticker="A.L")])
    s = group_summary(decision_attribution(rows, _prices(), default_weight=0.10)).iloc[0]
    # Avoiding a doubling costs 10 points
    assert s["net_contribution"] == pytest.approx(-0.10, abs=1e-6)


def test_separate_groups_are_attributed_separately():
    rows = pd.DataFrame([
        _row(group_id="g1", side="include", ticker="A.L"),
        _row(group_id="g1", side="exclude", ticker="B.L"),
        _row(group_id="g2", side="include", ticker="E.L"),
        _row(group_id="g2", side="exclude", ticker="D.L"),
    ])
    s = group_summary(decision_attribution(rows, _prices())).set_index("group_id")
    assert len(s) == 2
    assert s.loc["g1", "net_contribution"] > 0
    assert s.loc["g2", "net_contribution"] < 0


# ── data gaps and weights ──────────────────────────────────────────────────

def test_missing_price_gives_nan_for_whole_group():
    """A gap makes the group mean unreliable, so no row in it is scored."""
    rows = pd.DataFrame([
        _row(side="include", ticker="MISSING.L"),
        _row(side="exclude", ticker="B.L"),
    ])
    att = decision_attribution(rows, _prices())
    assert att["contribution"].isna().all()
    assert pd.isna(group_summary(att).iloc[0]["net_contribution"])


def test_row_weight_overrides_default():
    rows = _pair().copy()
    rows["weight"] = "0.20"
    s = group_summary(decision_attribution(rows, _prices(), default_weight=0.10)).iloc[0]
    assert s["net_contribution"] == pytest.approx(0.30, abs=1e-6)


def test_closed_decision_stops_at_closed_on():
    prices = _prices()
    mid = prices.index[len(prices) // 2]
    closed = _pair().copy()
    closed["closed_on"] = str(mid.date())
    a = group_summary(decision_attribution(closed, prices)).iloc[0]["net_contribution"]
    b = group_summary(decision_attribution(_pair(), prices)).iloc[0]["net_contribution"]
    assert a < b


def test_rebalance_on_a_non_trading_day_still_prices():
    """
    Month-end rebalance dates are often holidays (31 Aug 2026 was a UK bank
    holiday), so a series fetched from that date starts after it.
    """
    prices = _prices()
    before = prices.index[0] - pd.Timedelta(days=3)
    rows = _pair().copy()
    rows["rebalance_date"] = str(before.date())
    att = decision_attribution(rows, prices)
    assert not att["contribution"].isna().any()


def test_empty_ledger_gives_empty_attribution():
    assert decision_attribution(empty_decisions(), _prices()).empty
    assert group_summary(pd.DataFrame()).empty


# ── execution date vs signal date ──────────────────────────────────────────

def test_measurement_start_prefers_executed_on():
    row = {"rebalance_date": "2026-08-31", "executed_on": "2026-09-29"}
    assert measurement_start(row) == pd.Timestamp("2026-09-29")


def test_measurement_start_falls_back_to_rebalance_date():
    assert measurement_start({"rebalance_date": "2026-08-31", "executed_on": ""}) == pd.Timestamp("2026-08-31")


def test_measurement_start_none_when_both_missing():
    assert measurement_start({"rebalance_date": "", "executed_on": ""}) is None


def test_attribution_measures_from_execution_not_signal():
    """
    A trade done a month after the signal must not be credited with the
    month of price action it did not participate in.
    """
    prices = _prices()
    signal = prices.index[0]
    executed = prices.index[40]

    at_signal = _pair().copy()
    at_signal["rebalance_date"] = str(signal.date())

    at_exec = at_signal.copy()
    at_exec["executed_on"] = str(executed.date())

    full = group_summary(decision_attribution(at_signal, prices)).iloc[0]["net_contribution"]
    late = group_summary(decision_attribution(at_exec, prices)).iloc[0]["net_contribution"]

    assert late < full, "a later start must capture less of the move"
    assert decision_attribution(at_exec, prices)["days_held"].iloc[0] < \
        decision_attribution(at_signal, prices)["days_held"].iloc[0]


def test_book_divergence_uses_execution_date():
    prices = _prices()
    model = _model_weights(["A.L", "B.L"], 0.5)
    rows = pd.DataFrame([
        _row(side="include", ticker="D.L", executed_on=str(prices.index[40].date())),
        _row(side="exclude", ticker="B.L", executed_on=str(prices.index[40].date())),
    ])
    rows["rebalance_date"] = str(prices.index[0].date())
    late = book_divergence(model, rows, prices)["contribution"].sum()

    rows_early = rows.copy()
    rows_early["executed_on"] = ""
    early = book_divergence(model, rows_early, prices)["contribution"].sum()

    assert abs(late) < abs(early), "measuring from execution should capture less"


def test_executed_before_signal_is_an_error():
    errs = validate_decisions(pd.DataFrame([
        _row(rebalance_date="2026-09-29", executed_on="2026-08-31")
    ]))
    assert any("before the signal date" in e for e in errs)


def test_executed_on_bad_date_is_an_error():
    errs = validate_decisions(pd.DataFrame([_row(executed_on="whenever")]))
    assert any("not a valid date" in e for e in errs)


# ── book divergence (exact, handles position-count changes) ────────────────

def _model_weights(tickers, weight=0.25) -> pd.Series:
    return pd.Series({t: weight for t in tickers})


def test_book_divergence_matches_hand_calculation():
    """Even swap, same position count: no dilution, pure basket effect."""
    prices = _prices()
    model = _model_weights(["A.L", "B.L", "C.L", "D.L"], 0.25)
    rows = pd.DataFrame([
        _row(side="include", ticker="E.L"),   # -20%
        _row(side="exclude", ticker="A.L"),   # +100%
    ])
    div = book_divergence(model, rows, prices, rebalance_date=prices.index[0])
    # 4 positions before and after, so weights stay at 25%
    assert div.set_index("ticker").loc["E.L", "weight_actual"] == pytest.approx(0.25)
    # Swapping a doubling for a -20% should cost 0.25 * (−0.2 − 1.0) = −0.30
    assert div["contribution"].sum() == pytest.approx(-0.30, abs=1e-6)


def test_book_divergence_retained_names_are_diluted_when_scaling_up():
    """
    Adding a position without dropping one dilutes every retained holding.
    That is a real cost and must appear explicitly.
    """
    prices = _prices()
    model = _model_weights(["A.L", "B.L", "C.L"], 1 / 3)
    rows = pd.DataFrame([_row(side="include", ticker="D.L")])
    div = book_divergence(model, rows, prices, rebalance_date=prices.index[0]).set_index("ticker")

    assert div.loc["D.L", "weight_actual"] == pytest.approx(0.25)
    for t in ("A.L", "B.L", "C.L"):
        assert div.loc[t, "role"] == "retained"
        assert div.loc[t, "weight_diff"] < 0, "retained names must show dilution"
        assert div.loc[t, "weight_actual"] == pytest.approx(0.25)


def test_book_divergence_dilution_can_dominate_a_good_addition():
    """
    Adding a modest performer while diluting a strong retained book can be
    net negative — the effect the basket view alone would miss.
    """
    prices = _prices()
    # Retained book is A (+100%); adding D (+20%) dilutes it
    model = _model_weights(["A.L"], 1.0)
    rows = pd.DataFrame([_row(side="include", ticker="D.L")])
    div = book_divergence(model, rows, prices, rebalance_date=prices.index[0])
    # A: (0.5 − 1.0) × 1.0 = −0.50 ; D: 0.5 × 0.2 = +0.10 -> net −0.40
    assert div["contribution"].sum() == pytest.approx(-0.40, abs=1e-6)


def test_book_divergence_sums_weights_to_one():
    prices = _prices()
    model = _model_weights(["A.L", "B.L", "C.L"], 1 / 3)
    rows = pd.DataFrame([
        _row(side="include", ticker="D.L"),
        _row(side="exclude", ticker="B.L"),
    ])
    div = book_divergence(model, rows, prices, rebalance_date=prices.index[0])
    assert div["weight_actual"].sum() == pytest.approx(1.0, abs=1e-9)
    assert div["weight_model"].sum() == pytest.approx(1.0, abs=1e-9)


def test_book_divergence_roles_are_labelled():
    prices = _prices()
    model = _model_weights(["A.L", "B.L"], 0.5)
    rows = pd.DataFrame([
        _row(side="include", ticker="D.L"),
        _row(side="exclude", ticker="B.L"),
    ])
    div = book_divergence(model, rows, prices, rebalance_date=prices.index[0]).set_index("ticker")
    assert div.loc["D.L", "role"] == "include"
    assert div.loc["B.L", "role"] == "exclude"
    assert div.loc["A.L", "role"] == "retained"
    assert div.loc["B.L", "weight_actual"] == 0.0


def test_book_divergence_empty_inputs():
    assert book_divergence(pd.Series(dtype=float), _pair(), _prices()).empty
    assert book_divergence(_model_weights(["A.L"]), empty_decisions(), _prices()).empty


# ── reason aggregation ─────────────────────────────────────────────────────

def test_attribution_by_reason_aggregates():
    rows = pd.DataFrame([
        _row(side="include", ticker="A.L", reason_code="macro"),
        _row(side="include", ticker="D.L", reason_code="macro"),
        _row(side="exclude", ticker="B.L", reason_code="governance"),
        _row(side="exclude", ticker="E.L", reason_code="governance"),
    ])
    by = attribution_by_reason(decision_attribution(rows, _prices()))
    assert set(by["reason_code"]) == {"macro", "governance"}
    assert by[by.reason_code == "macro"].iloc[0]["decisions"] == 2


def test_attribution_by_reason_handles_empty():
    assert attribution_by_reason(pd.DataFrame()).empty
