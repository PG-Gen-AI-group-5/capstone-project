"""Swing-setup detector and code-made price levels (tasks 10.3, 10.4).

Works on the feature row for day d (values as of the d-1 close). Stops and targets are fractions of the
entry price in ATR multiples; the LLM only chooses between these options, it never invents a price.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SETUPS = ["breakout", "pullback_uptrend", "momentum", "oversold_bounce"]   # priority order

STOP_ATR = {"tight": 1.0, "normal": 1.5, "wide": 2.0}
TARGET_ATR = {"near": 2.0, "normal": 3.0, "far": 4.0}
STOP_BOUNDS = (0.01, 0.08)            # never risk less than 1% or more than 8% of entry


def detect(f: pd.DataFrame) -> pd.Series:
    """Setup name (or None) for each feature row; the first matching rule in SETUPS order wins."""
    rules = {
        "breakout": (f["dist_52w_high"] >= -0.02) & (f["logvol_z20"] > 1.0) & (f["ret_5"] > 0),
        "pullback_uptrend": (f["ema200_gap"] > 0) & (f["ema50_gap"] > 0) & (f["ema20_50"] > 0.01)
                            & f["ema20_gap"].between(-0.02, 0.0) & f["rsi14"].between(0.40, 0.55),
        "momentum": (f["rs_nifty_20"] > 0.05) & (f["ema20_50"] > 0) & f["rsi14"].between(0.55, 0.72),
        "oversold_bounce": (f["rsi14"] < 0.30) & (f["bb_pctb"] < 0.05) & (f["ema200_gap"] > -0.10),
    }
    out = pd.Series(None, index=f.index, dtype="object")
    for name in reversed(SETUPS):                       # earlier rules overwrite later ones
        out[rules[name].fillna(False).to_numpy()] = name
    return out


def levels(atr_pct: float, stop: str = "normal", target: str = "normal") -> tuple[float, float]:
    """(stop_pct, target_pct) as fractions of entry."""
    atr = float(atr_pct) if np.isfinite(atr_pct) and atr_pct > 0 else 0.02
    stop_pct = float(np.clip(STOP_ATR[stop] * atr, *STOP_BOUNDS))
    target_pct = TARGET_ATR[target] * atr
    return stop_pct, float(max(target_pct, stop_pct))


def options(atr_pct: float) -> dict:
    """Every stop/target choice the Forecaster may pick, for the prompt."""
    return {"stop": {k: round(levels(atr_pct, stop=k)[0], 4) for k in STOP_ATR},
            "target": {k: round(levels(atr_pct, target=k)[1], 4) for k in TARGET_ATR}}


def combos(atr_pct: float) -> list[dict]:
    """All 9 (stop, target) pairs with their levels and reward-to-risk, for the Forecaster prompt."""
    out = []
    for stop in STOP_ATR:
        for target in TARGET_ATR:
            stop_pct, target_pct = levels(atr_pct, stop, target)
            out.append({"stop_option": stop, "target_option": target, "stop_pct": round(stop_pct, 4),
                        "target_pct": round(target_pct, 4), "reward_risk": round(target_pct / stop_pct, 2)})
    return out


def candidates(features: pd.DataFrame) -> pd.DataFrame:
    """Rows of one day's feature table that have a setup, with the default levels."""
    f = features[features["ready"]].copy()
    f["setup"] = detect(f)
    f = f[f["setup"].notna()].copy()
    lv = [levels(a) for a in f["atr14_pct"]]
    f["stop_pct"] = [s for s, _ in lv]
    f["target_pct"] = [t for _, t in lv]
    return f
