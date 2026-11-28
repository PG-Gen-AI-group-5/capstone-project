"""Strategy v2 execution rules (docs/STRATEGY_V2.md): rules 1-4 applied to signals after the agents
and before the backtest, so v1 and v2 go through the same portfolio simulation.

1. Exit geometry: stop = 2.0 x ATR14 clipped to 1-8% of entry, target = 1.5 x ATR14. The holding
   period is unchanged (the plan's `holding_days` for the agents, 5 days for the baselines).
2. Drop `breakout` setups.
3. Keep `oversold_bounce` only when the Nifty 50 is above its 200-day EMA (`nifty_ema200_gap > 0`).
4. Drop `pullback_uptrend` when India VIX is in the top tercile, cut-points fitted on
   `regime.vix_band_period` with `regime.vix_quantiles`.

Units. `features_daily["vix"]` is the India VIX close divided by 100 and shifted one day (known at
08:30 IST); `features_daily["nifty_ema200_gap"]` is shifted the same way. The tercile cut-points are
computed on the VIX index in points, so the feature is compared as `vix * 100`.

The setup comes from the plan's `setup` column when the signals carry one; otherwise it is computed
with `src.features.setups.detect` on `features`. Signals without a usable ATR14 cannot get the v2
exit geometry and are dropped.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.backtest.engine import load_prices, run_backtest
from src.config import Config
from src.evaluation.trading import bootstrap_trading, trading_metrics
from src.features.regime import vix_bands
from src.features.setups import detect
from src.store.db import read_table

VIX_INDEX = "India VIX"


def vix_cut_points(cfg: Config) -> list[float]:
    """India VIX tercile cut-points in VIX points, fitted on `regime.vix_band_period` only."""
    regime = cfg["regime"]
    index = read_table(cfg, "index_daily", columns=["index_name", "trade_date", "close"])
    index["trade_date"] = pd.to_datetime(index["trade_date"])
    vix = (index[index["index_name"] == VIX_INDEX].drop_duplicates("trade_date")
           .set_index("trade_date")["close"].sort_index())
    return vix_bands(vix, *regime["vix_band_period"], regime.get("vix_quantiles", (1 / 3, 2 / 3)))


def _feature_days(features: pd.DataFrame) -> pd.DataFrame:
    """One row per (symbol, day): setup (detected if absent), ATR14, Nifty EMA200 gap and VIX."""
    f = features.copy()
    f["trade_date"] = pd.to_datetime(f["trade_date"])
    f = f.drop_duplicates(["symbol", "trade_date"])
    if "setup" not in f.columns:
        f["setup"] = detect(f)
    cols = ["symbol", "trade_date", "setup", "atr14_pct", "nifty_ema200_gap", "vix"]
    return f[cols].rename(columns={"trade_date": "signal_date", "setup": "setup_detected"})


def apply_v2(signals: pd.DataFrame, features: pd.DataFrame, cfg: Config,
             vix_cuts: list[float] | None = None) -> pd.DataFrame:
    """Rules 1-4 of docs/STRATEGY_V2.md on `signals`; returns the same columns, filtered and restyled."""
    rules = cfg["strategy_v2"]
    cols = list(signals.columns)
    s = signals.copy()
    s["signal_date"] = pd.to_datetime(s["signal_date"])
    if "setup" not in s:
        s["setup"] = None
    s = s.merge(_feature_days(features), on=["symbol", "signal_date"], how="left")
    s["setup"] = s["setup"].where(s["setup"].notna(), s["setup_detected"])     # the plan wins
    atr = pd.to_numeric(s["atr14_pct"], errors="coerce")
    vix = pd.to_numeric(s["vix"], errors="coerce") * 100                       # fraction -> points

    # Rule 1: exit geometry, holding period untouched.
    lo, hi = rules["stop_bounds"]
    s["stop_pct"] = np.clip(rules["stop_atr"] * atr.to_numpy(float), lo, hi)
    s["target_pct"] = rules["target_atr"] * atr.to_numpy(float)

    # Rules 2-4: setup filters.
    drop = s["setup"].isin(rules["drop_setups"])
    if rules.get("oversold_requires_uptrend", True):
        drop |= s["setup"].eq("oversold_bounce") & ~(pd.to_numeric(s["nifty_ema200_gap"]) > 0)
    if rules.get("drop_pullback_in_high_vix", True):
        cuts = vix_cut_points(cfg) if vix_cuts is None else vix_cuts
        drop |= s["setup"].eq("pullback_uptrend") & (vix >= cuts[-1])
    keep = ~drop.to_numpy(bool) & atr.gt(0).to_numpy(bool)
    return s.loc[keep, cols].reset_index(drop=True)


def run_v2(cfg: Config, run_id: str, out_id: str, features: pd.DataFrame | None = None,
           prices: pd.DataFrame | None = None) -> dict:
    """Apply v2 to a run's accepted-plan signals and write `data/runs/<out_id>/`.

    The Exit Monitor's `exit_open_day` is kept as it is in the run's signals.parquet: a plan that was
    never filled under v1 was never sent to the monitor, so a new fill under v2 has NaN there.
    """
    src_dir = cfg.data_dir / "runs" / run_id
    sig = pd.read_parquet(src_dir / "signals.parquet")
    plans = pd.read_parquet(src_dir / "plans.parquet")
    if "setup" not in sig:
        sig = sig.merge(plans[["plan_id", "setup"]], on="plan_id", how="left")
    features = read_table(cfg, "features_daily", layer="derived") if features is None else features
    prices = load_prices(cfg, sig["symbol"].unique()) if prices is None else prices
    v2 = apply_v2(sig, features, cfg)
    start = pd.to_datetime(plans["trade_date"]).min()
    trades, equity = run_backtest(v2, cfg, prices=prices, start=start, end=None)

    v1_filled = set(pd.read_parquet(src_dir / "trades.parquet").query("status == 'filled'")["plan_id"])
    new_fills = set(trades.loc[trades["status"] == "filled", "plan_id"]) - v1_filled
    m = trading_metrics(trades, equity, capital=float(cfg["backtest"]["capital"]))
    m["intervals"] = bootstrap_trading(trades, equity)
    m.update({"run": out_id, "source_run": run_id, "rules": "strategy_v2",
              "plans": len(plans), "signals": len(v2), "filled": int((trades["status"] == "filled").sum()),
              "monitor_unseen_fills": len(new_fills),
              "monitor_note": "exit_open_day kept from the v1 signals; fills the v1 run never had were "
                              "never checked by the Exit Monitor"})

    out = cfg.data_dir / "runs" / out_id
    out.mkdir(parents=True, exist_ok=True)
    for key, frame in (("signals", v2), ("trades", trades), ("equity", equity)):
        frame.to_parquet(out / f"{key}.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(m, indent=2, default=float), encoding="utf-8")
    return m
