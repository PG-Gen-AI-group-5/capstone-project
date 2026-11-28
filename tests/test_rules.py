from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.rules import apply_v2, vix_cut_points
from src.config import Config

D1, D2, D3 = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-02"), pd.Timestamp("2025-07-03")

# One feature row a day, at the values `setups.detect` needs. Defaults are a momentum setup.
BASE = {
    "dist_52w_high": -0.10, "logvol_z20": 0.0, "ret_5": 0.0, "ema200_gap": 0.05, "ema50_gap": 0.02,
    "ema20_50": 0.02, "ema20_gap": 0.01, "rsi14": 0.60, "rs_nifty_20": 0.08, "bb_pctb": 0.50,
    "atr14_pct": 0.03, "nifty_ema200_gap": 0.03, "vix": 0.15, "ready": True,
}


def features(rows: list[dict]) -> pd.DataFrame:
    out = []
    for i, over in enumerate(rows):
        out.append({"symbol": f"S{i}", "trade_date": D1, **BASE, **over})
    return pd.DataFrame(out)


def signals(rows: list[dict]) -> pd.DataFrame:
    out = []
    for i, over in enumerate(rows):
        base = {"plan_id": f"p{i}", "symbol": f"S{i}", "signal_date": D1, "side": "long",
                "stop_pct": 0.03, "target_pct": 0.06, "max_hold_days": 5, "source": "test",
                "confidence": 0.6}
        out.append({**base, **over})
    return pd.DataFrame(out)


def test_rule1_exit_geometry_and_clipping():
    f = features([{"atr14_pct": 0.03}, {"atr14_pct": 0.06}, {"atr14_pct": 0.004}])
    s = signals([{"setup": "momentum"}] * 3)
    got = apply_v2(s, f, Config.load(), vix_cuts=[15.0, 20.0])
    assert np.allclose(got["stop_pct"], [0.06, 0.08, 0.01])      # 2 x ATR, clipped to 1-8%
    assert np.allclose(got["target_pct"], [0.045, 0.09, 0.006])  # 1.5 x ATR, not clipped
    assert list(got["max_hold_days"]) == [5, 5, 5]               # holding period unchanged


def test_rule2_breakouts_are_dropped():
    f = features([{}, {}])
    s = signals([{"setup": "breakout"}, {"setup": "momentum"}])
    got = apply_v2(s, f, Config.load(), vix_cuts=[15.0, 20.0])
    assert list(got["plan_id"]) == ["p1"]


def test_rule3_oversold_only_above_the_200_day_ema():
    f = features([{"nifty_ema200_gap": -0.01}, {"nifty_ema200_gap": 0.01},
                  {"nifty_ema200_gap": -0.01}, {"nifty_ema200_gap": np.nan}])
    s = signals([{"setup": "oversold_bounce"}] * 3 + [{"setup": "momentum"}])
    got = apply_v2(s, f, Config.load(), vix_cuts=[15.0, 20.0])
    assert list(got["plan_id"]) == ["p1", "p3"]                  # p2 is momentum, p3 has no EMA gap


def test_rule4_no_pullbacks_in_the_top_vix_tercile():
    # features vix is a fraction; the cut-points are VIX points, so 0.22 compares as 22 >= 20
    f = features([{"vix": 0.22}, {"vix": 0.18}, {"vix": 0.22}])
    s = signals([{"setup": "pullback_uptrend"}, {"setup": "pullback_uptrend"}, {"setup": "momentum"}])
    got = apply_v2(s, f, Config.load(), vix_cuts=[15.0, 20.0])
    assert list(got["plan_id"]) == ["p1", "p2"]                  # only the low-VIX pullback and momentum


@pytest.mark.parametrize("row,kept", [
    ({}, 1),                                                     # momentum
    ({"dist_52w_high": -0.01, "logvol_z20": 1.5, "ret_5": 0.02}, 0),   # breakout -> rule 2
    ({"rsi14": 0.25, "bb_pctb": 0.02, "ema200_gap": 0.0, "nifty_ema200_gap": -0.01}, 0),  # rule 3
    ({"rsi14": 0.25, "bb_pctb": 0.02, "ema200_gap": 0.0, "nifty_ema200_gap": 0.03}, None),  # kept, rule 1
])
def test_setup_falls_back_to_the_detector_when_the_plan_has_none(row, kept):
    got = apply_v2(signals([{}]), features([row]), Config.load(), vix_cuts=[15.0, 20.0])
    if kept is None:
        assert len(got) == 1 and got["stop_pct"].iloc[0] == pytest.approx(0.06)
    else:
        assert len(got) == kept


def test_detected_pullback_in_high_vix_is_dropped():
    pullback = {"ema20_gap": -0.01, "rsi14": 0.50, "ema20_50": 0.02}
    got = apply_v2(signals([{}]), features([{**pullback, "vix": 0.25}]), Config.load(),
                   vix_cuts=[15.0, 20.0])
    assert got.empty
    got = apply_v2(signals([{}]), features([{**pullback, "vix": 0.12}]), Config.load(),
                   vix_cuts=[15.0, 20.0])
    assert len(got) == 1


def test_columns_are_preserved_and_rows_without_atr_are_dropped():
    f = features([{}, {"atr14_pct": np.nan}])
    s = signals([{"setup": "momentum"}, {"setup": "momentum"}])
    got = apply_v2(s, f, Config.load(), vix_cuts=[15.0, 20.0])
    assert list(got.columns) == list(s.columns)
    assert len(got) == 1 and got["signal_date"].dtype.kind == "M"


def test_vix_cut_points_come_from_the_index_and_config(monkeypatch):
    index = pd.DataFrame({"index_name": ["India VIX"] * 300,
                          "trade_date": pd.bdate_range("2016-01-01", periods=300),
                          "close": np.linspace(10.0, 20.0, 300)})
    monkeypatch.setattr("src.backtest.rules.read_table", lambda *a, **k: index)
    cfg = Config.load()
    cfg.raw["regime"]["vix_band_period"] = ["2016-01-01", "2016-12-31"]
    cuts = vix_cut_points(cfg)
    assert len(cuts) == 2 and cuts[0] < cuts[1]
    assert 10.0 < cuts[0] < 20.0
