"""
Run pickers key {label: run_dir} maps on _run_label(), so a label that is not
unique per run silently resolves to the wrong run. These guard that.
"""
import pandas as pd

from src.dashboard.app import _run_label, _run_timestamp, _runs_newest_first


def _runs() -> pd.DataFrame:
    """Two runs of the identical config, minutes apart — the normal case."""
    return pd.DataFrame(
        [
            {"run_id": "20260907_223444", "run_name": "cfg_A", "strategy_name": "no_vol_adj",
             "rebalance": "QE-AUG", "n_positions": 10, "blend_lookbacks": "3,6,12",
             "weighting": "equal", "n_tranches": 1, "vol_method": "rolling", "vol_adjust": 0,
             "run_dir": "/runs/a"},
            {"run_id": "20260907_225024", "run_name": "cfg_A", "strategy_name": "no_vol_adj",
             "rebalance": "QE-AUG", "n_positions": 10, "blend_lookbacks": "3,6,12",
             "weighting": "equal", "n_tranches": 1, "vol_method": "rolling", "vol_adjust": 0,
             "run_dir": "/runs/b"},
        ]
    )


def test_labels_are_unique_for_identical_configs():
    labels = [_run_label(r) for r in _runs().itertuples()]
    assert len(set(labels)) == 2, f"identical configs must not share a label: {labels}"


def test_dir_map_keeps_every_run():
    runs = _runs()
    dir_map = {_run_label(r): r.run_dir for r in runs.itertuples()}
    assert len(dir_map) == len(runs), "a collision would drop a run from the picker"
    assert set(dir_map.values()) == {"/runs/a", "/runs/b"}


def test_newest_first_ordering():
    ordered = _runs_newest_first(_runs())
    assert ordered.iloc[0].run_id == "20260907_225024"


def test_newest_first_handles_empty():
    assert _runs_newest_first(pd.DataFrame()).empty


def test_timestamp_is_readable():
    row = next(_runs().itertuples())
    assert _run_timestamp(row) == "07 Sep 26 22:34:44"


def test_labels_unique_for_runs_in_the_same_minute():
    """Sweep variants land seconds apart; minute precision would collide."""
    runs = pd.DataFrame(
        [
            {"run_id": "20260503_175203", "run_name": "cfg", "strategy_name": "s",
             "rebalance": "Q", "n_positions": 20, "run_dir": "/a"},
            {"run_id": "20260503_175214", "run_name": "cfg", "strategy_name": "s",
             "rebalance": "Q", "n_positions": 20, "run_dir": "/b"},
        ]
    )
    labels = [_run_label(r) for r in runs.itertuples()]
    assert len(set(labels)) == 2, labels


def test_timestamp_tolerates_bad_run_id():
    row = next(pd.DataFrame([{"run_id": "not-a-timestamp"}]).itertuples())
    assert _run_timestamp(row) == "not-a-timestamp"
