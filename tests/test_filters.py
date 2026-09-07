import numpy as np
import pandas as pd

from src.data.filters import (
    liquidity_mask, under_offer_mask, eligibility_mask,
)


def _daily_index(n_days: int = 400, start: str = "2020-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n_days)


def _month_ends(daily: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.date_range(daily[0], daily[-1], freq="ME")


# ── liquidity ──────────────────────────────────────────────────────────────

def test_liquidity_passes_continuously_traded_ticker():
    idx = _daily_index()
    volume = pd.DataFrame({"A": 1000.0}, index=idx)
    mask = liquidity_mask(volume, _month_ends(idx), min_traded_frac=0.90)
    assert mask["A"].all()


def test_liquidity_excludes_suspended_ticker():
    # Trades for the first 100 days, then suspended (zero volume) thereafter
    idx = _daily_index()
    vol = np.where(np.arange(len(idx)) < 100, 1000.0, 0.0)
    volume = pd.DataFrame({"A": vol}, index=idx)
    mask = liquidity_mask(volume, _month_ends(idx), min_traded_frac=0.90, window_months=6)
    # Early dates pass, late dates (long after suspension) fail
    assert bool(mask["A"].iloc[0])
    assert not bool(mask["A"].iloc[-1])


def test_liquidity_treats_nan_volume_as_untraded():
    idx = _daily_index()
    volume = pd.DataFrame({"A": np.nan}, index=idx)
    mask = liquidity_mask(volume, _month_ends(idx), min_traded_frac=0.90)
    assert not mask["A"].any()


def test_liquidity_threshold_boundary():
    # Trades on exactly 50% of days — passes a 0.5 threshold, fails 0.9
    idx = _daily_index()
    vol = np.where(np.arange(len(idx)) % 2 == 0, 1000.0, 0.0)
    volume = pd.DataFrame({"A": vol}, index=idx)
    targets = _month_ends(idx)
    assert liquidity_mask(volume, targets, min_traded_frac=0.50).iloc[-1]["A"]
    assert not liquidity_mask(volume, targets, min_traded_frac=0.90).iloc[-1]["A"]


# ── under offer ────────────────────────────────────────────────────────────

def test_under_offer_flags_pinned_price():
    # Jumps on a bid, then pinned in a very tight range around the offer
    idx = _daily_index(n_days=300)
    rng = np.random.default_rng(0)
    pre = 100 * (1 + rng.normal(0, 0.02, 150)).cumprod()
    pinned = 140 + rng.normal(0, 0.05, 150)  # ~0.03% daily noise
    prices = pd.DataFrame({"A": np.concatenate([pre, pinned])}, index=idx)
    mask = under_offer_mask(prices, _month_ends(idx), max_realised_vol=0.07)
    assert bool(mask["A"].iloc[-1]), "pinned price should be flagged"


def test_under_offer_ignores_normally_volatile_stock():
    idx = _daily_index(n_days=300)
    rng = np.random.default_rng(1)
    prices = pd.DataFrame(
        {"A": 100 * (1 + rng.normal(0, 0.02, len(idx))).cumprod()}, index=idx
    )
    mask = under_offer_mask(prices, _month_ends(idx), max_realised_vol=0.07)
    assert not mask["A"].any(), "a ~32% vol stock must never be flagged as pinned"


def test_under_offer_does_not_flag_insufficient_history():
    # All NaN prices give NaN vol, which must not count as pinned
    idx = _daily_index(n_days=100)
    prices = pd.DataFrame({"A": np.nan}, index=idx)
    mask = under_offer_mask(prices, _month_ends(idx), max_realised_vol=0.07)
    assert not mask["A"].any()


# ── composition ────────────────────────────────────────────────────────────

def _scores_for(idx: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    return pd.DataFrame(1.0, index=_month_ends(idx), columns=list(tickers))


def test_eligibility_no_config_keeps_everything():
    idx = _daily_index()
    scores = _scores_for(idx, ["A", "B"])
    assert eligibility_mask(scores, {}).all().all()


def test_eligibility_disabled_filters_keep_everything():
    idx = _daily_index()
    scores = _scores_for(idx, ["A"])
    volume = pd.DataFrame({"A": 0.0}, index=idx)  # would fail if enabled
    cfg = {"liquidity": {"enabled": False, "min_traded_frac": 0.9}}
    assert eligibility_mask(scores, cfg, volume=volume).all().all()


def test_eligibility_combines_both_filters():
    idx = _daily_index(n_days=300)
    rng = np.random.default_rng(2)
    targets = _month_ends(idx)

    # A: healthy.  B: suspended.  C: pinned near an offer.
    healthy = 100 * (1 + rng.normal(0, 0.02, len(idx))).cumprod()
    prices = pd.DataFrame(
        {"A": healthy, "B": healthy, "C": np.concatenate([healthy[:150], 140 + rng.normal(0, 0.05, len(idx) - 150)])},
        index=idx,
    )
    volume = pd.DataFrame(
        {"A": 1000.0, "B": np.where(np.arange(len(idx)) < 50, 1000.0, 0.0), "C": 1000.0},
        index=idx,
    )
    scores = pd.DataFrame(1.0, index=targets, columns=["A", "B", "C"])
    cfg = {
        "liquidity": {"enabled": True, "min_traded_frac": 0.90, "window_months": 6},
        "under_offer": {"enabled": True, "max_realised_vol": 0.07, "window_days": 42},
    }
    mask = eligibility_mask(scores, cfg, prices_daily=prices, volume=volume)
    assert bool(mask["A"].iloc[-1]), "healthy ticker should stay eligible"
    assert not bool(mask["B"].iloc[-1]), "suspended ticker should be excluded"
    assert not bool(mask["C"].iloc[-1]), "pinned ticker should be excluded"


def test_eligibility_mask_shape_matches_scores():
    idx = _daily_index()
    scores = _scores_for(idx, ["A", "B", "C"])
    volume = pd.DataFrame({"A": 1000.0}, index=idx)  # only one ticker present
    cfg = {"liquidity": {"enabled": True, "min_traded_frac": 0.90}}
    mask = eligibility_mask(scores, cfg, volume=volume)
    assert mask.shape == scores.shape
    assert list(mask.columns) == ["A", "B", "C"]
    # Tickers absent from the volume data fail the liquidity screen
    assert not mask["B"].any() and not mask["C"].any()
