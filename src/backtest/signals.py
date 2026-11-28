"""Turn baseline forecasts into signals the backtester accepts (task 16.8)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.engine import load_prices, run_backtest
from src.config import Config


def forecast_signals(forecasts: pd.DataFrame, features: pd.DataFrame, cfg: Config, threshold: float,
                     horizon: int = 5) -> pd.DataFrame:
    """Long when p_up > threshold (or direction == 1 for models without p_up). Stop and target are
    multiples of atr14_pct from `features` (symbol, trade_date, atr14_pct); rows without it are dropped."""
    rules = cfg["backtest"]["signals"]
    f = forecasts[forecasts["horizon_days"] == horizon]
    f = f[(f["p_up"] > threshold) | (f["p_up"].isna() & (f["direction"] == 1))]
    atr = features[["symbol", "trade_date", "atr14_pct"]].assign(trade_date=lambda x: pd.to_datetime(x["trade_date"]))
    f = f.assign(trade_date=pd.to_datetime(f["trade_date"])).merge(atr, on=["symbol", "trade_date"], how="inner")
    f = f[f["atr14_pct"] > 0]
    return pd.DataFrame({
        "plan_id": f["model"] + ":" + f["symbol"] + ":" + f["trade_date"].dt.strftime("%Y-%m-%d"),
        "symbol": f["symbol"], "signal_date": f["trade_date"], "side": "long",
        "stop_pct": rules["stop_atr"] * f["atr14_pct"], "target_pct": rules["target_atr"] * f["atr14_pct"],
        "max_hold_days": int(rules["max_hold_days"]), "source": f["model"], "confidence": f["p_up"],
    }).reset_index(drop=True)


def tune_threshold(validation_forecasts: pd.DataFrame, features: pd.DataFrame, cfg: Config, grid,
                   prices: pd.DataFrame | None = None) -> float:
    """Threshold from `grid` with the highest Sharpe on the validation period, among thresholds giving
    at least `backtest.signals.min_trades` filled trades. Only validation dates are used."""
    rules = cfg["backtest"]["signals"]
    start, end = cfg.period("validation")
    if prices is None:
        prices = load_prices(cfg, validation_forecasts["symbol"].unique())
    best, best_sharpe = None, -np.inf
    for t in grid:
        sig = forecast_signals(validation_forecasts, features, cfg, t, rules["horizon"])
        trades, eq = run_backtest(sig, cfg, prices=prices, start=start, end=end)
        r = eq["equity"].pct_change().dropna()
        sharpe = r.mean() / r.std() * np.sqrt(252) if len(r) > 1 and r.std() > 0 else np.nan
        if (trades["status"] == "filled").sum() >= rules["min_trades"] and sharpe > best_sharpe:
            best, best_sharpe = float(t), sharpe
    if best is None:
        raise ValueError(f"no threshold in {list(grid)} gives {rules['min_trades']} trades on validation")
    return best
