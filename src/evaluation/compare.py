"""Baseline backtests and direction metrics on the agents' test window (tasks 16.8, 16.9, 18.2).

    python -m src.evaluation.compare

Each price model is tuned on 2023 only, then traded on the agents' decision days in the test
window, so baselines and agents buy on the same days. Writes data/runs/baseline_<name>/ and the
tables report/figures/eval/{baselines_test,direction_test}.csv.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.backtest.engine import EQUITY_COLUMNS, TRADE_COLUMNS, buy_and_hold, load_prices, run_backtest
from src.backtest.rules import apply_v2
from src.backtest.signals import forecast_signals, tune_threshold
from src.config import Config
from src.evaluation.bootstrap import metrics_with_intervals
from src.evaluation.metrics import evaluate, join_labels
from src.evaluation.trading import bootstrap_trading, trading_metrics
from src.features.setups import candidates
from src.models.data import label_frame, load_panel
from src.models.walkforward import load_forecasts
from src.store.db import read_table

MODELS = ("base_rate", "ma_crossover", "arima", "lstm", "tft")
GRID = np.round(np.arange(0.50, 0.7001, 0.01), 2)
SUMMARY = ("n_trades", "win_rate", "profit_factor", "sharpe", "sharpe_low", "sharpe_high",
           "max_drawdown", "cagr", "total_return", "total_costs", "threshold")


def decision_days(prices: pd.DataFrame, start, n: int, end=None) -> pd.DatetimeIndex:
    """Trading days of `prices` in [start, end], taking positions 0, n, 2n, ... (the agents' grid)."""
    days = np.sort(pd.to_datetime(prices["trade_date"]).unique())
    days = days[days >= pd.Timestamp(start)]
    if end is not None:
        days = days[days <= pd.Timestamp(end)]
    return pd.DatetimeIndex(days[::n])


def _metrics(cfg: Config, trades: pd.DataFrame, equity: pd.DataFrame, threshold=np.nan,
             tuned: bool = False) -> dict:
    m = trading_metrics(trades, equity, capital=float(cfg["backtest"]["capital"]))
    if (trades["status"] == "filled").any():
        ci = bootstrap_trading(trades, equity)
        m.update({f"{k}_{side}": ci[k][i] for k in ci for i, side in enumerate(("low", "high"))})
    return {**m, "threshold": float(threshold), "tuned": tuned}


def _save(cfg: Config, name: str, metrics: dict, signals=None, trades=None, equity=None) -> dict:
    folder = cfg.data_dir / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    for key, frame in (("signals", signals), ("trades", trades), ("equity", equity)):
        if frame is not None:
            frame.to_parquet(folder / f"{key}.parquet", index=False)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    return {"strategy": name.removeprefix("baseline_"), **{k: metrics.get(k) for k in SUMMARY}}


def _model(cfg: Config, model: str, feats: pd.DataFrame, prices: pd.DataFrame, days: pd.DatetimeIndex,
           start, end) -> dict:
    rules = cfg["backtest"]["signals"]
    validation = load_forecasts(cfg, "validation", models=[model])
    test = load_forecasts(cfg, "test", models=[model])
    if model == "ma_crossover":                       # no p_up: direction == 1, no tuning
        threshold, tuned = np.nan, False
        test = test.assign(p_up=np.nan)               # so forecast_signals uses the direction rule
    else:
        try:
            threshold, tuned = tune_threshold(validation, feats, cfg, GRID, prices=prices), True
        except ValueError:
            threshold, tuned = 0.5, False
    sig = forecast_signals(test, feats, cfg, threshold, rules["horizon"])
    sig = sig[sig["signal_date"].isin(days)].reset_index(drop=True)
    trades, equity = run_backtest(sig, cfg, prices=prices, start=start, end=end)
    return _save(cfg, f"baseline_{model}", _metrics(cfg, trades, equity, threshold, tuned),
                 sig, trades, equity)


def cap_per_day(c: pd.DataFrame, k: int) -> pd.DataFrame:
    """At most k setups per decision day, highest 20-day strength vs Nifty first (the agents' cap)."""
    return (c.sort_values(["trade_date", "rs_nifty_20"], ascending=[True, False])
             .groupby("trade_date", sort=False).head(k)
             .sort_values(["trade_date", "symbol"]).reset_index(drop=True))


def _setups(cfg: Config, feats: pd.DataFrame, prices: pd.DataFrame, days: pd.DatetimeIndex,
            start, end, top_n: int | None = None, name: str = "setups_only") -> dict:
    c = candidates(feats[feats["trade_date"].isin(days)])
    if top_n:
        c = cap_per_day(c, top_n)
    sig = pd.DataFrame({
        "plan_id": f"{name}:" + c["symbol"] + ":" + c["trade_date"].dt.strftime("%Y-%m-%d"),
        "symbol": c["symbol"], "signal_date": c["trade_date"], "side": "long",
        "stop_pct": c["stop_pct"], "target_pct": c["target_pct"],
        "max_hold_days": int(cfg["backtest"]["signals"]["max_hold_days"]),
        "source": name, "confidence": c["rs_nifty_20"],
    }).reset_index(drop=True)
    trades, equity = run_backtest(sig, cfg, prices=prices, start=start, end=end)
    return _save(cfg, f"baseline_{name}", _metrics(cfg, trades, equity), sig, trades, equity)


def _benchmarks(cfg: Config, prices: pd.DataFrame, start, end) -> list[dict]:
    end = pd.Timestamp(end) if end is not None else pd.to_datetime(prices["trade_date"]).max()
    bh = buy_and_hold(cfg, start, end, prices=prices)
    empty = pd.DataFrame(columns=TRADE_COLUMNS)
    equal = bh[EQUITY_COLUMNS]
    nifty = pd.DataFrame({"trade_date": bh["trade_date"], "equity": bh["nifty50"], "n_open": 1})
    return [_save(cfg, "baseline_buy_hold", _metrics(cfg, empty, equal), equity=equal),
            _save(cfg, "baseline_nifty50", _metrics(cfg, empty, nifty), equity=nifty)]


def _direction(cfg: Config, start) -> pd.DataFrame:
    fc = load_forecasts(cfg, "test", models=list(MODELS))
    fc = fc[(pd.to_datetime(fc["trade_date"]) >= pd.Timestamp(start)) & fc["horizon_days"].isin([1, 5])]
    labels = label_frame(load_panel(cfg))
    labels = labels[labels["trade_date"] >= pd.Timestamp(start)]
    table = evaluate(fc, labels)
    ci = metrics_with_intervals(join_labels(fc, labels), metrics=("accuracy", "f1_up", "brier"))
    return table.merge(ci.drop(columns=["n", "accuracy", "f1_up", "brier"]), on=["model", "horizon_days"])


def test_inputs(cfg: Config):
    """Features, prices and the agents' decision days for the test window (shared by the baselines)."""
    start, end = cfg["agents"]["windows"]["test"]
    n = int(cfg["agents"]["every_nth_day"])
    feats = read_table(cfg, "features_daily", layer="derived")
    feats["trade_date"] = pd.to_datetime(feats["trade_date"])
    feats = feats[feats["trade_date"] >= pd.Timestamp(cfg.period("validation")[0])]
    prices = load_prices(cfg, feats["symbol"].unique())
    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    days = decision_days(prices, start, n, end)
    return feats, prices, days, start, end


def setups_top3_v2(cfg: Config, feats: pd.DataFrame | None = None, prices: pd.DataFrame | None = None,
                   days: pd.DatetimeIndex | None = None, start=None, end=None) -> dict | None:
    """Strategy v2 rules on the v1 setups_top3 signals, so the baseline comparison stays like for like."""
    path = cfg.data_dir / "runs" / "baseline_setups_top3" / "signals.parquet"
    if not path.exists():
        print(f"skip setups_top3 v2: {path} is missing (run python -m src.evaluation.compare)")
        return None
    if feats is None:
        feats, prices, days, start, end = test_inputs(cfg)
    sig = pd.read_parquet(path)
    sig["signal_date"] = pd.to_datetime(sig["signal_date"])
    if days is not None:
        sig = sig[sig["signal_date"].isin(days)].reset_index(drop=True)
    v2 = apply_v2(sig, feats, cfg)
    trades, equity = run_backtest(v2, cfg, prices=prices, start=start, end=end)
    return _save(cfg, "baseline_setups_top3_v2", _metrics(cfg, trades, equity), v2, trades, equity)


def main(cfg: Config | None = None) -> None:
    cfg = cfg or Config.load()
    start, end = cfg["agents"]["windows"]["test"]
    n = int(cfg["agents"]["every_nth_day"])
    feats, prices, days, start, end = test_inputs(cfg)
    print(f"test window {start}..{end or 'latest'}: {len(days)} decision days, every {n} trading days")

    rows = [_model(cfg, m, feats, prices, days, start, end) for m in MODELS]
    rows.append(_setups(cfg, feats, prices, days, start, end))
    rows.append(_setups(cfg, feats, prices, days, start, end,
                        top_n=int(cfg["agents"]["max_picks_per_day"]), name="setups_top3"))
    rows.append(setups_top3_v2(cfg, feats, prices, days, start, end))
    rows = [r for r in rows if r is not None]
    rows += _benchmarks(cfg, prices, start, end)
    table = pd.DataFrame(rows, columns=["strategy", *SUMMARY])

    direction = _direction(cfg, start)
    out = cfg.root / "report" / "figures" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "baselines_test.csv", index=False)
    direction.to_csv(out / "direction_test.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(direction.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
