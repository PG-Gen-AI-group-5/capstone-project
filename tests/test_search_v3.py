from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation import search_v3
from src.evaluation.search_v3 import (
    END_DATE,
    EXITS,
    HOLDS,
    REGIMES,
    SETUP_SETS,
    Rule,
    candidates,
    evaluate,
    select,
    signals_for,
)

D1 = pd.Timestamp("2024-03-01")

# One feature row, at the values `setups.detect` needs. Defaults are a momentum setup.
BASE = {
    "dist_52w_high": -0.10, "logvol_z20": 0.0, "ret_5": 0.0, "ema200_gap": 0.05, "ema50_gap": 0.02,
    "ema20_50": 0.02, "ema20_gap": 0.01, "rsi14": 0.60, "rs_nifty_20": 0.08, "bb_pctb": 0.50,
    "atr14_pct": 0.03, "nifty_ema200_gap": 0.03, "vix": 0.15, "ready": True,
}


def features(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"symbol": f"S{i}", "trade_date": D1, **BASE, **over}
                         for i, over in enumerate(rows)])


def test_grid_has_96_unique_rules():
    rules = candidates()
    assert len(rules) == 4 * 3 * 4 * 2 == 96
    assert len({r.name for r in rules}) == 96
    assert {r.setups for r in rules} == set(SETUP_SETS)
    assert {r.regime for r in rules} == set(REGIMES)
    assert {(r.stop_atr, r.target_atr) for r in rules} == set(EXITS)
    assert {r.hold for r in rules} == set(HOLDS)


@pytest.mark.parametrize("end", ["2025-07-01", "2026-01-01"])
def test_search_refuses_an_end_date_after_the_cutoff(end, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("evaluate read data before checking the end date")

    monkeypatch.setattr(search_v3, "load_data", boom)
    with pytest.raises(ValueError, match="may not use data after 2025-06-30"):
        evaluate(candidates()[0], "2016-01-01", end)


def test_signals_filter_setup_regime_and_exit_geometry():
    pullback = {"ema20_gap": -0.01, "rsi14": 0.50}
    oversold = {"rsi14": 0.25, "bb_pctb": 0.02, "ema200_gap": 0.0}
    breakout = {"dist_52w_high": -0.01, "logvol_z20": 1.5, "ret_5": 0.02}
    momentum_below_ema = {"nifty_ema200_gap": -0.01}
    f = features([{}, breakout, pullback, oversold, momentum_below_ema])
    days = [D1]

    momentum = signals_for(Rule("C", "none", 2.0, 2.0, 5), f, days)
    assert list(momentum["symbol"]) == ["S0", "S4"]
    assert momentum["stop_pct"].iloc[0] == pytest.approx(0.06)     # 2.0 x ATR
    assert momentum["target_pct"].iloc[0] == pytest.approx(0.06)   # 2.0 x ATR
    assert set(momentum["max_hold_days"]) == {5}

    no_breakout = signals_for(Rule("A", "none", 1.5, 3.0, 10), f, days)
    assert set(no_breakout["symbol"]) == {"S0", "S2", "S3"}        # S1 is the breakout
    assert set(no_breakout["max_hold_days"]) == {10}

    above_ema = signals_for(Rule("C", "ema200", 2.0, 2.0, 5), f, days)
    assert list(above_ema["symbol"]) == ["S0"]                     # S4 is momentum below the Nifty EMA


def test_cutoff_is_the_end_of_june_2025():
    assert END_DATE == pd.Timestamp("2025-06-30")


def test_selection_needs_all_three_train_conditions_and_takes_the_best_sharpe():
    table = pd.DataFrame([
        {"rule": "highest_sharpe_but_loses", "n_trades": 500, "win_rate": 0.55,
         "total_return": -0.01, "sharpe": 1.0},
        {"rule": "too_few_trades", "n_trades": 199, "win_rate": 0.60, "total_return": 0.20, "sharpe": 2.0},
        {"rule": "low_win_rate", "n_trades": 500, "win_rate": 0.50, "total_return": 0.20, "sharpe": 3.0},
        {"rule": "eligible", "n_trades": 500, "win_rate": 0.53, "total_return": 0.05, "sharpe": 0.4},
        {"rule": "eligible_better_sharpe", "n_trades": 500, "win_rate": 0.54, "total_return": 0.10,
         "sharpe": 0.9},
    ])
    assert select(table)["rule"] == "eligible_better_sharpe"
    assert select(table[table["rule"] == "low_win_rate"]) is None


def test_relaxed_selection_drops_the_train_win_rate_condition():
    table = pd.DataFrame([
        {"rule": "high_sharpe_low_win_rate", "n_trades": 500, "win_rate": 0.50,
         "total_return": 0.20, "sharpe": 3.0},
        {"rule": "too_few_trades", "n_trades": 199, "win_rate": 0.60, "total_return": 0.30, "sharpe": 4.0},
        {"rule": "loses_money", "n_trades": 500, "win_rate": 0.60, "total_return": -0.01, "sharpe": 5.0},
    ])
    assert select(table, relaxed=True)["rule"] == "high_sharpe_low_win_rate"
    assert select(table) is None                                 # strict protocol unchanged


def test_vix_filter_keeps_rows_with_an_unknown_vix():
    rule = Rule("C", "ema200_vix", 2.0, 2.0, 5)
    unknown = signals_for(rule, features([{"vix": float("nan")}]), [D1], vix_cuts=[0.15, 0.20])
    assert list(unknown["symbol"]) == ["S0"]                     # NaN is not in the top VIX tercile
    high = signals_for(rule, features([{"vix": 0.25}]), [D1], vix_cuts=[0.15, 0.20])
    assert high.empty
