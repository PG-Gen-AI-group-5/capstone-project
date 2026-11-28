from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.evaluation.stats import (
    cost_sensitivity,
    critic_effect,
    paired_sharpe_diff,
    wilson_interval,
    win_rate_test,
)


def trades(net):
    return pd.DataFrame({"net_pnl": net, "status": ["filled"] * len(net)})


def equity(returns, start="2025-07-01"):
    days = pd.bdate_range(start, periods=len(returns) + 1)
    values = 1_000_000 * np.cumprod([1.0, *[1 + r for r in returns]])
    return pd.DataFrame({"trade_date": days, "equity": values})


def test_win_rate_test_is_an_exact_one_sided_binomial():
    got = win_rate_test(trades([1, 2, 3, -1, -2, 4, -3, 5, -4, 6]))
    assert got["n_trades"] == 10 and got["wins"] == 6
    assert got["win_rate"] == 0.6
    assert got["p_value"] == pytest.approx(386 / 1024)          # P(X >= 6 | n=10, p=0.5)
    assert got["ci_low"] < 0.6 < got["ci_high"]
    assert win_rate_test(trades([1, 1, 1, 1, 1]))["p_value"] == pytest.approx(1 / 32)


def test_win_rate_test_ignores_unfilled_trades():
    t = trades([1, -1, 1])
    t.loc[0, "status"] = "skipped_size"
    got = win_rate_test(t)
    assert got["n_trades"] == 2 and got["wins"] == 1


def test_wilson_interval_bounds_and_empty():
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and 0 < high < 0.35
    low, high = wilson_interval(10, 10)
    assert high == pytest.approx(1.0) and 0.65 < low < 1.0
    assert np.isnan(wilson_interval(0, 0)).all()


def test_paired_sharpe_diff_detects_a_higher_curve():
    rng = np.random.default_rng(1)
    base = rng.normal(0, 0.01, 400)
    a = equity(base + 0.0005)                                    # same risk, higher mean return
    b = equity(base)
    got = paired_sharpe_diff(a, b, n=500)
    assert got["n_days"] == 400
    assert got["sharpe_a"] > got["sharpe_b"]
    assert got["diff"] > 0
    assert got["ci_low"] > 0                                     # paired bootstrap keeps the edge
    assert got["share_a_gt_b"] > 0.95
    again = paired_sharpe_diff(a, b, n=500)                      # same seed, same answer
    assert again["ci_low"] == got["ci_low"] == got["ci_low"]


def test_paired_sharpe_diff_of_a_curve_with_itself_is_zero():
    got = paired_sharpe_diff(equity([0.01, -0.02, 0.005]), equity([0.01, -0.02, 0.005]), n=100)
    assert got["diff"] == 0
    assert got["share_a_gt_b"] == 0
    assert got["ci_low"] <= 0 <= got["ci_high"]


def test_cost_sensitivity_scales_costs_and_finds_break_even():
    t = pd.DataFrame({"gross_pnl": [100.0, -50.0], "costs": [10.0, 10.0], "status": ["filled"] * 2})
    got = cost_sensitivity(t, Config.load(), multipliers=(0.0, 1.0, 2.0))
    table = got["table"].set_index("multiplier")
    assert table.loc[0.0, "total_net_pnl"] == 50 and table.loc[0.0, "profit_factor"] == 2.0
    assert table.loc[1.0, "total_net_pnl"] == 30
    assert table.loc[2.0, "total_net_pnl"] == 10
    assert table.loc[1.0, "win_rate"] == 0.5
    assert got["breakeven_multiplier"] == pytest.approx(2.5)    # 50 gross / 20 costs


def test_cost_sensitivity_break_even_is_nan_when_gross_loses_money():
    t = pd.DataFrame({"gross_pnl": [-10.0, -20.0], "costs": [5.0, 5.0], "status": ["filled"] * 2})
    assert np.isnan(cost_sensitivity(t, Config.load())["breakeven_multiplier"])


def test_critic_effect_compares_accepted_and_rejected_plans():
    plans = pd.DataFrame({
        "plan_id": ["a", "b", "c", "d"], "symbol": ["AAA", "BBB", "CCC", "DDD"],
        "trade_date": pd.to_datetime(["2025-07-01"] * 4), "holding_days": [5, 5, 5, 5],
        "take_trade": [True, True, True, False], "verdict": ["accept", "accept", "reject", "accept"],
    })
    labels = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC", "DDD"],
                           "trade_date": pd.to_datetime(["2025-07-01"] * 4),
                           "fwd_ret_5": [0.04, 0.02, -0.03, 0.50]})
    got = critic_effect(plans, labels, n=500)
    assert got["n_accepted"] == 2 and got["n_rejected"] == 1     # take_trade=False is excluded
    assert got["mean_ret_accepted"] == pytest.approx(0.03)
    assert got["mean_ret_rejected"] == pytest.approx(-0.03)
    assert got["diff"] == pytest.approx(0.06)
    assert got["up_rate_accepted"] == 1.0 and got["up_rate_rejected"] == 0.0
    assert got["ci_low"] <= got["diff"] <= got["ci_high"]
