"""Strategy v3 rule search on pre-test data only (Task C).

    python -m src.evaluation.search_v3              # strict protocol
    python -m src.evaluation.search_v3 --relaxed    # disclosed relaxation, no win-rate condition

A price-only rule with the `setups_top3` mechanics (every 2nd trading day, at most
`agents.max_picks_per_day` setups a day by 20-day strength vs Nifty, long only, real costs) is chosen
from a fixed grid of 96 candidates: setup set x regime filter x (stop, target) ATR multiple x hold.
Nothing is chosen or added after seeing these numbers.

The search uses 2016-2022 only. Validation (2023) and the calibration window (1 Feb - 30 Jun 2025) are
used once to confirm the chosen rule and to show the top 5 train rules; they do not re-select. No data
after 2025-06-30 is read: the cutoff is pushed into the Parquet read itself and every backtest ends at
or before it. The agents' calibration run (`agents_calib`, before the test window) is the only run
read, and only to apply the chosen rule to its accepted plans as a filter plus exit rule.

Writes report/figures/eval/v3_search.csv (96 train rows) and v3_confirm.csv.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.config import Config
from src.evaluation.compare import cap_per_day, decision_days
from src.evaluation.trading import trading_metrics
from src.features.regime import vix_bands
from src.features.setups import STOP_BOUNDS
from src.features.setups import candidates as setup_candidates
from src.store.db import read_table

END_DATE = pd.Timestamp("2025-06-30")          # the last date any read or backtest may reach
TRAIN = ("2016-01-01", "2022-12-31")
VALIDATION = ("2023-01-01", "2023-12-31")
CALIBRATION = ("2025-02-01", "2025-06-30")
VIX_INDEX = "India VIX"

SETUP_SETS = {
    "A": ("pullback_uptrend", "momentum", "oversold_bounce"),              # all except breakout
    "B": ("pullback_uptrend", "oversold_bounce"),
    "C": ("momentum",),
    "D": ("breakout", "pullback_uptrend", "momentum", "oversold_bounce"),  # all four
}
REGIMES = ("none", "ema200", "ema200_vix")
EXITS = ((1.5, 3.0), (2.0, 1.5), (2.0, 2.0), (2.5, 2.5))
HOLDS = (5, 10)
METRICS = ("n_trades", "win_rate", "profit_factor", "total_return", "cagr", "sharpe", "max_drawdown")
CONFIRM = ["rule", "train_rank", "window", "source", "n_trades", "win_rate", "profit_factor",
           "total_return", "cagr", "sharpe", "max_drawdown", "passed", "note"]


@dataclass(frozen=True)
class Rule:
    """One grid candidate. `setups` is the letter of SETUP_SETS; `regime` one of REGIMES."""
    setups: str
    regime: str
    stop_atr: float
    target_atr: float
    hold: int

    @property
    def name(self) -> str:
        return f"{self.setups}|{self.regime}|{self.stop_atr:g}x{self.target_atr:g}|{self.hold}"


def candidates() -> list[Rule]:
    """The fixed 96-candidate grid, in a stable order."""
    return [Rule(s, r, stop, target, hold) for s in SETUP_SETS for r in REGIMES
            for stop, target in EXITS for hold in HOLDS]


def check_end(end) -> pd.Timestamp:
    """`end` as a Timestamp, refusing anything after END_DATE (the search is closed after it)."""
    ts = pd.Timestamp(end)
    if ts > END_DATE:
        raise ValueError(f"search_v3 may not use data after {END_DATE:%Y-%m-%d}: end={ts:%Y-%m-%d}")
    return ts


@lru_cache(maxsize=1)
def _max_picks() -> int:
    return int(Config.load()["agents"]["max_picks_per_day"])


@lru_cache(maxsize=1)
def vix_cut_points() -> list[float]:
    """India VIX tercile cut-points in VIX points, fitted on `regime.vix_band_period` only."""
    cfg = Config.load()
    regime = cfg["regime"]
    index = read_table(cfg, "index_daily", columns=["index_name", "trade_date", "close"],
                       where=f"index_name = '{VIX_INDEX}' AND trade_date <= '{END_DATE:%Y-%m-%d}'")
    index["trade_date"] = pd.to_datetime(index["trade_date"])
    vix = index.drop_duplicates("trade_date").set_index("trade_date")["close"].sort_index()
    return vix_bands(vix, *regime["vix_band_period"], regime.get("vix_quantiles", (1 / 3, 2 / 3)))


_DATA: tuple | None = None


def load_data(cfg: Config | None = None) -> tuple[Config, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """(cfg, features, prices, decision days), loaded once, with the cutoff applied by the reader."""
    global _DATA
    if _DATA is None:
        cfg = cfg or Config.load()
        cutoff = f"{END_DATE:%Y-%m-%d}"
        feats = read_table(cfg, "features_daily", layer="derived", where=f"trade_date <= '{cutoff}'")
        feats["trade_date"] = pd.to_datetime(feats["trade_date"])
        assert feats["trade_date"].max() <= END_DATE, "features after the cutoff were read"
        prices = read_table(cfg, "prices_adj", layer="derived", where=f"trade_date <= '{cutoff}'")
        prices["trade_date"] = pd.to_datetime(prices["trade_date"])
        assert prices["trade_date"].max() <= END_DATE, "prices after the cutoff were read"
        n = int(cfg["agents"]["every_nth_day"])
        _DATA = (cfg, feats, prices, decision_days(prices, TRAIN[0], n, end=END_DATE))
    return _DATA


def signals_for(rule: Rule, features: pd.DataFrame, days, vix_cuts: list[float] | None = None
                ) -> pd.DataFrame:
    """One candidate's signals on `days`: setup and regime filters, per-day cap, rule exits."""
    f = features[features["trade_date"].isin(pd.DatetimeIndex(days))]
    c = setup_candidates(f)
    c = c[c["setup"].isin(SETUP_SETS[rule.setups])]
    if rule.regime != "none":
        c = c[pd.to_numeric(c["nifty_ema200_gap"]) > 0]
    if rule.regime == "ema200_vix":
        cuts = vix_cut_points() if vix_cuts is None else vix_cuts
        vix = pd.to_numeric(c["vix"]) * 100                      # vix is a fraction of the index
        c = c[~(vix >= cuts[-1])]                                # keep a row with unknown VIX (like v2)
    atr = pd.to_numeric(c["atr14_pct"], errors="coerce")
    c, atr = c[atr.gt(0).to_numpy(bool)], atr[atr.gt(0).to_numpy(bool)]
    c = cap_per_day(c, _max_picks())
    atr = pd.to_numeric(c["atr14_pct"], errors="coerce").to_numpy(float)
    return pd.DataFrame({
        "plan_id": "v3:" + c["symbol"] + ":" + c["trade_date"].dt.strftime("%Y-%m-%d"),
        "symbol": c["symbol"].to_numpy(), "signal_date": c["trade_date"].to_numpy(),
        "side": "long", "stop_pct": np.clip(rule.stop_atr * atr, *STOP_BOUNDS),
        "target_pct": rule.target_atr * atr, "max_hold_days": rule.hold,
        "source": "v3", "confidence": c["rs_nifty_20"].to_numpy(),
    })


def evaluate(rule: Rule, start, end, data=None) -> dict:
    """Metrics of one candidate on [start, end]; refuses an end date after END_DATE."""
    end = check_end(end)
    cfg, features, prices, grid = data or load_data()
    start = pd.Timestamp(start)
    days = grid[(grid >= start) & (grid <= end)]
    sig = signals_for(rule, features, days)
    trades, equity = run_backtest(sig, cfg, prices=prices, start=start, end=end)
    if equity.empty:
        return {k: (0.0 if k == "n_trades" else np.nan) for k in METRICS}
    return trading_metrics(trades, equity, capital=float(cfg["backtest"]["capital"]))


def apply_to_agents(rule: Rule, cfg: Config, features: pd.DataFrame, prices: pd.DataFrame) -> dict:
    """The chosen rule as a setup+regime filter and exit rule on agents_calib's accepted plans."""
    folder = cfg.data_dir / "runs" / "agents_calib"
    sig = pd.read_parquet(folder / "signals.parquet")
    plans = pd.read_parquet(folder / "plans.parquet")[["plan_id", "setup"]]
    sig["signal_date"] = pd.to_datetime(sig["signal_date"])
    sig = sig[sig["signal_date"] <= END_DATE]
    f = features[["symbol", "trade_date", "atr14_pct", "nifty_ema200_gap", "vix"]]
    s = sig.merge(plans, on="plan_id", how="left").merge(
        f.rename(columns={"trade_date": "signal_date"}), on=["symbol", "signal_date"], how="left")
    keep = s["setup"].isin(SETUP_SETS[rule.setups])
    if rule.regime != "none":
        keep &= pd.to_numeric(s["nifty_ema200_gap"]) > 0
    if rule.regime == "ema200_vix":                              # keep a row with unknown VIX (like v2)
        keep &= ~(pd.to_numeric(s["vix"]) * 100 >= vix_cut_points()[-1])
    keep &= pd.to_numeric(s["atr14_pct"], errors="coerce").gt(0).to_numpy(bool)
    s = s[keep].copy()
    atr = pd.to_numeric(s["atr14_pct"], errors="coerce").to_numpy(float)
    s["stop_pct"] = np.clip(rule.stop_atr * atr, *STOP_BOUNDS)
    s["target_pct"] = rule.target_atr * atr
    s["max_hold_days"] = rule.hold
    trades, equity = run_backtest(s, cfg, prices=prices, start=CALIBRATION[0], end=END_DATE)
    m = trading_metrics(trades, equity, capital=float(cfg["backtest"]["capital"]))
    return {**m, "plans": len(sig), "plans_kept": len(s)}


def _row(rule: Rule, window: str, source: str, m: dict, rank=None, passed=None,
         note: str = "") -> dict:
    return {"rule": rule.name, "train_rank": rank, "window": window, "source": source,
            **{k: m.get(k) for k in METRICS}, "passed": passed, "note": note}


def _confirmed(m: dict) -> bool:
    """One confirmation window: total return > 0 and win rate > 50%."""
    return bool(m["total_return"] > 0 and m["win_rate"] > 0.50)


def select(table: pd.DataFrame, relaxed: bool = False) -> pd.Series | None:
    """Best train Sharpe among the candidates eligible on train, or None if there is no v3.

    Strict: total_return > 0, win_rate > 0.52 and n_trades >= 200. Relaxed (the change disclosed in
    docs/STRATEGY_V3.md): the win-rate condition is dropped, so total_return > 0 and n_trades >= 200.
    """
    eligible = table["total_return"].gt(0) & table["n_trades"].ge(200)
    if not relaxed:
        eligible &= table["win_rate"].gt(0.52)
    eligible = table[eligible]
    return None if eligible.empty else eligible.sort_values("sharpe", ascending=False).iloc[0]


def main(cfg: Config | None = None, relaxed: bool = False) -> None:
    data = load_data(cfg)
    cfg, features, prices = data[0], data[1], data[2]
    out = cfg.root / "report" / "figures" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    print(f"v3 search on {TRAIN[0]}..{END_DATE:%Y-%m-%d} data only: {len(candidates())} candidates")

    rules = candidates()
    table = pd.DataFrame([{"rule": r.name, "setups": r.setups, "setup_names": ",".join(SETUP_SETS[r.setups]),
                           "regime": r.regime, "stop_atr": r.stop_atr, "target_atr": r.target_atr,
                           "hold_days": r.hold, **{k: evaluate(r, *TRAIN, data=data)[k] for k in METRICS}}
                          for r in rules])
    table = table.sort_values("sharpe", ascending=False, na_position="last").reset_index(drop=True)
    table.insert(0, "train_rank", np.arange(1, len(table) + 1))
    table.to_csv(out / "v3_search.csv", index=False)
    print(f"train rows -> {out / 'v3_search.csv'}")
    print(table.head(10).round(4).to_string(index=False))

    best = select(table, relaxed=relaxed)
    if best is None:
        criteria = "total_return > 0 and n_trades >= 200" if relaxed else \
            "total_return > 0, win_rate > 0.52 and n_trades >= 200"
        print(f"\nno v3: no candidate has {criteria} on train")
        return
    chosen = next(r for r in rules if r.name == best["rule"])
    rank = int(best["train_rank"])
    mode = "relaxed" if relaxed else "strict"
    print(f"\nchosen ({mode}): {chosen.name} (train rank {rank}, Sharpe {best['sharpe']:.3f})")

    train_m = evaluate(chosen, *TRAIN, data=data)
    val_m = evaluate(chosen, *VALIDATION, data=data)
    cal_m = evaluate(chosen, *CALIBRATION, data=data)
    ag_m = apply_to_agents(chosen, cfg, features, prices)
    val_ok, cal_ok = _confirmed(val_m), _confirmed(cal_m)
    passed = val_ok and cal_ok
    note = "selected; confirmation " + ("PASS" if passed else "FAIL")
    rows = [_row(chosen, "train 2016-2022", "price_only", train_m, rank, None,
                 "chosen rule, search window"),
            _row(chosen, "validation 2023", "price_only", val_m, rank, val_ok, note),
            _row(chosen, "calibration 2025-02-01..06-30", "price_only", cal_m, rank, cal_ok, note),
            _row(chosen, "calibration 2025-02-01..06-30", "agents_calib", ag_m, rank, None,
                 f"accepted plans kept: {ag_m['plans_kept']}/{ag_m['plans']}; filter + exit rule")]
    top5 = table.head(5)
    for row in top5.itertuples(index=False):
        rule = next(r for r in rules if r.name == row.rule)
        for window, span in (("validation 2023", VALIDATION),
                             ("calibration 2025-02-01..06-30", CALIBRATION)):
            m = evaluate(rule, *span, data=data)
            rows.append(_row(rule, window, "price_only", m, row.train_rank, _confirmed(m),
                             "top 5 on train, shown for transparency"))
    confirm = pd.DataFrame(rows)[CONFIRM]
    confirm.to_csv(out / "v3_confirm.csv", index=False)

    print(confirm.round(4).to_string(index=False))
    print(f"\nconfirmation: {'PASS' if passed else 'FAIL'} -> {out / 'v3_confirm.csv'}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--relaxed", action="store_true",
                    help="drop the train win-rate condition (total_return > 0 and n_trades >= 200 only)")
    main(relaxed=ap.parse_args().relaxed)
