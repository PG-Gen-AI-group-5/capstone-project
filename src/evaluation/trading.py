"""Trading metrics from a trade journal and a daily equity curve (task 18.2), with block-bootstrap
intervals over trading days (task 18.3 style)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _returns(equity: pd.DataFrame, capital: float | None) -> np.ndarray:
    e = equity["equity"].to_numpy(float)
    base = np.concatenate([[capital if capital is not None else e[0]], e[:-1]])
    r = e / base - 1
    return r if capital is not None else r[1:]


def _sharpe(r: np.ndarray) -> float:
    return float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if len(r) > 1 and r.std(ddof=1) > 0 else np.nan


def _win_pf(net: np.ndarray) -> tuple[float, float]:
    if not len(net):
        return np.nan, np.nan
    loss = -net[net < 0].sum()
    return float((net > 0).mean()), float(net[net > 0].sum() / loss) if loss > 0 else np.inf


def trading_metrics(trades: pd.DataFrame, equity: pd.DataFrame, capital: float | None = None) -> dict:
    """Metrics of filled trades and the equity curve. Sharpe: daily equity returns, sqrt(252), rf 0.
    Pass `capital` (starting cash) to count the first day's return; otherwise returns start on day 2."""
    t = trades[trades["status"] == "filled"]
    net = t["net_pnl"].to_numpy(float)
    e = equity["equity"].to_numpy(float)
    start = capital if capital is not None else e[0]
    total = e[-1] / start - 1
    win_rate, pf = _win_pf(net)
    return {
        "n_trades": len(t), "win_rate": win_rate, "avg_ret": float(t["ret_net"].mean()) if len(t) else np.nan,
        "profit_factor": pf, "total_return": float(total),
        "cagr": float((1 + total) ** (252 / len(e)) - 1),
        "sharpe": _sharpe(_returns(equity, capital)),
        "max_drawdown": float((e / np.maximum.accumulate(np.concatenate([[start], e]))[1:] - 1).min()),
        "exposure": float((equity["n_open"] > 0).mean()),
        "avg_hold_days": float(t["hold_days"].mean()) if len(t) else np.nan,
        "total_costs": float(t["costs"].sum()),
    }


def bootstrap_trading(trades: pd.DataFrame, equity: pd.DataFrame, n: int = 500, block: int = 20,
                      seed: int = 42, alpha: float = 0.05) -> dict[str, tuple[float, float]]:
    """(low, high) intervals for win_rate, profit_factor and sharpe. Trading days are resampled in
    blocks; a trade goes with the day it exits, and Sharpe uses the resampled daily returns."""
    days = pd.to_datetime(equity["trade_date"])
    r = np.concatenate([[np.nan], _returns(equity, None)])          # no return on the first day
    t = trades[trades["status"] == "filled"]
    net = t["net_pnl"].to_numpy(float)
    groups = pd.Series(np.arange(len(t)), index=pd.to_datetime(t["exit_date"])).groupby(level=0).indices
    by_pos = [groups.get(d) for d in days]
    starts = np.arange(0, max(len(days) - block + 1, 1))
    n_blocks = int(np.ceil(len(days) / block))
    rng = np.random.default_rng(seed)
    values = {"win_rate": [], "profit_factor": [], "sharpe": []}
    for _ in range(n):
        picked = np.concatenate([np.arange(s, min(s + block, len(days))) for s in rng.choice(starts, n_blocks)])
        idx = [by_pos[p] for p in picked if by_pos[p] is not None]
        w, pf = _win_pf(net[np.concatenate(idx)] if idx else np.array([]))
        values["win_rate"].append(w)
        values["profit_factor"].append(pf)
        rp = r[picked]
        values["sharpe"].append(_sharpe(rp[~np.isnan(rp)]))
    return {m: (float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2))))
            for m, v in values.items()}
