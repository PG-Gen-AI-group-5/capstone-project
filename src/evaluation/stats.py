"""Statistical tests behind the evaluation tables (tasks 18.2-18.4).

- `win_rate_test`: one-sided exact binomial test of "the win rate beats a coin flip" plus a Wilson
  95% interval (the exact test is the right one for the small, discrete trade counts we have).
- `paired_sharpe_diff`: block-bootstrap interval for the difference of two annualised Sharpe ratios
  on common days, resampling one shared set of day indices per draw, and the share of draws where A
  beats B.
- `cost_sensitivity`: the same trades at scaled costs, with the cost multiplier where net P&L is 0.
- `critic_effect`: realised plan-horizon return of Critic-accepted vs Critic-rejected plans.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.config import Config
from src.evaluation.trading import _sharpe, _win_pf

ALPHA = 0.05
Z = float(stats.norm.ppf(1 - ALPHA / 2))


def _filled(trades: pd.DataFrame) -> pd.DataFrame:
    return trades[trades["status"] == "filled"] if "status" in trades.columns else trades


def wilson_interval(wins: int, n: int, z: float = Z) -> tuple[float, float]:
    """Wilson score interval for a binomial share (better than normal-approx at small n)."""
    if n == 0:
        return np.nan, np.nan
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def win_rate_test(trades: pd.DataFrame) -> dict:
    """One-sided exact binomial p-value for H1: win rate > 50%, and the Wilson 95% interval."""
    net = _filled(trades)["net_pnl"].to_numpy(float)
    net = net[np.isfinite(net)]
    n, wins = len(net), int((net > 0).sum())
    p_value = float(stats.binomtest(wins, n, 0.5, alternative="greater").pvalue) if n else np.nan
    low, high = wilson_interval(wins, n)
    return {"n_trades": n, "wins": wins, "win_rate": wins / n if n else np.nan,
            "p_value": p_value, "ci_low": low, "ci_high": high}


def _daily_returns(equity: pd.DataFrame) -> pd.Series:
    e = (equity.assign(trade_date=pd.to_datetime(equity["trade_date"]))
         .drop_duplicates("trade_date").set_index("trade_date")["equity"].sort_index())
    return e.pct_change().dropna()


def paired_sharpe_diff(eq_a: pd.DataFrame, eq_b: pd.DataFrame, n: int = 2000, block: int = 20,
                       seed: int = 42) -> dict:
    """Sharpe(A) - Sharpe(B) on common days, block-bootstrapped over shared day indices.

    Each draw resamples one set of circular blocks of trading-day positions and applies the same
    indices to both return series, so the paired structure of A and B is preserved.
    """
    ra, rb = _daily_returns(eq_a), _daily_returns(eq_b)
    days = ra.index.intersection(rb.index)
    a, b = ra.reindex(days).to_numpy(float), rb.reindex(days).to_numpy(float)
    sharpe_a, sharpe_b = _sharpe(a), _sharpe(b)
    out = {"n_days": len(a), "sharpe_a": sharpe_a, "sharpe_b": sharpe_b,
           "diff": sharpe_a - sharpe_b, "ci_low": np.nan, "ci_high": np.nan, "share_a_gt_b": np.nan}
    if len(a) < 2:
        return out
    m = len(a)
    n_blocks = int(np.ceil(m / block))
    rng = np.random.default_rng(seed)
    boot = np.empty(n, dtype=float)
    for i in range(n):
        idx = np.concatenate([np.arange(s, s + block)
                              for s in rng.integers(0, m, n_blocks)]) % m
        boot[i] = _sharpe(a[idx[:m]]) - _sharpe(b[idx[:m]])
    boot = boot[np.isfinite(boot)]
    if len(boot):
        out["ci_low"], out["ci_high"] = (float(v) for v in np.percentile(boot, [100 * ALPHA / 2,
                                                                                100 * (1 - ALPHA / 2)]))
        out["share_a_gt_b"] = float((boot > 0).mean())
    return out


def cost_sensitivity(trades: pd.DataFrame, cfg: Config,
                     multipliers=(0.0, 0.5, 1.0, 1.5)) -> dict:
    """Net P&L at scaled costs, plus the cost multiplier where total net P&L is zero.

    A multiplier of 1 is the backtest's own cost. Break-even = gross P&L / total cost, undefined when
    the gross P&L is not positive.
    """
    t = _filled(trades)
    gross = t["gross_pnl"].to_numpy(float)
    costs = t["costs"].to_numpy(float)
    capital = float(cfg["backtest"]["capital"])
    rows = []
    for m in multipliers:
        net = gross - m * costs
        win_rate, pf = _win_pf(net)
        rows.append({"multiplier": float(m), "win_rate": win_rate, "profit_factor": pf,
                     "total_net_pnl": float(net.sum()), "total_return": float(net.sum()) / capital})
    total_costs = float(costs.sum())
    breakeven = (float(gross.sum()) / total_costs
                 if total_costs > 0 and gross.sum() > 0 else np.nan)
    return {"table": pd.DataFrame(rows), "breakeven_multiplier": breakeven}


def _plan_returns(plans: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Plans with take_trade, joined to fwd_ret at each plan's own holding_days (entry at the open)."""
    p = plans[plans["take_trade"].fillna(False).astype(bool)].copy()
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    lab = labels.drop_duplicates(["symbol", "trade_date"]).set_index(["symbol", "trade_date"])
    keys = pd.MultiIndex.from_arrays([p["symbol"].astype(str), p["trade_date"]])
    h = pd.to_numeric(p["holding_days"], errors="coerce")
    ret = pd.Series(np.nan, index=p.index, dtype=float)
    for hh in sorted(h.dropna().unique()):
        col = f"fwd_ret_{int(hh)}"
        if col in lab.columns:
            ret[h == hh] = lab[col].reindex(keys[h == hh]).to_numpy()
    p["fwd_ret"] = ret
    return p.dropna(subset=["fwd_ret"])


def critic_effect(plans: pd.DataFrame, labels: pd.DataFrame, n: int = 2000, seed: int = 42) -> dict:
    """Mean plan-horizon return and up rate for accepted vs rejected plans, and their difference."""
    p = _plan_returns(plans, labels)
    acc = p.loc[p["verdict"].eq("accept"), "fwd_ret"].to_numpy(float)
    rej = p.loc[p["verdict"].eq("reject"), "fwd_ret"].to_numpy(float)
    out = {"n_accepted": len(acc), "n_rejected": len(rej),
           "mean_ret_accepted": float(acc.mean()) if len(acc) else np.nan,
           "mean_ret_rejected": float(rej.mean()) if len(rej) else np.nan,
           "up_rate_accepted": float((acc > 0).mean()) if len(acc) else np.nan,
           "up_rate_rejected": float((rej > 0).mean()) if len(rej) else np.nan,
           "diff": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    if not len(acc) or not len(rej):
        return out
    out["diff"] = out["mean_ret_accepted"] - out["mean_ret_rejected"]
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(acc, len(acc)).mean() - rng.choice(rej, len(rej)).mean()
                     for _ in range(n)])
    out["ci_low"], out["ci_high"] = (float(v) for v in np.percentile(boot, [100 * ALPHA / 2,
                                                                             100 * (1 - ALPHA / 2)]))
    return out
