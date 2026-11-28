from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.backtest.costs import trade_costs
from src.backtest.engine import buy_and_hold, run_backtest
from src.backtest.signals import forecast_signals
from src.config import Config
from src.evaluation.trading import bootstrap_trading, trading_metrics

DAYS = pd.bdate_range("2023-01-02", periods=8)
QUIET = (100, 101, 99, 100)


def config(**bt) -> Config:
    cfg = Config.load()
    raw = copy.deepcopy(cfg.raw)
    raw["backtest"].update(bt)
    return Config(raw, cfg.root)


def bars(symbol: str, rows, adj=None) -> pd.DataFrame:
    """Raw (open, high, low, close) bars from DAYS[0]; adj = adj_factor per bar (adjusted = raw * adj)."""
    raw = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    f = np.ones(len(raw)) if adj is None else np.asarray(adj, float)
    df = raw.mul(f, axis=0)
    df["raw_open"], df["raw_close"], df["adj_factor"] = raw["open"], raw["close"], f
    df.insert(0, "trade_date", DAYS[:len(raw)])
    df.insert(0, "symbol", symbol)
    return df


def signal(symbol="AAA", day=0, stop=0.03, target=0.06, hold=5, conf=np.nan, side="long"):
    return {"plan_id": f"{symbol}-{day}", "symbol": symbol, "signal_date": DAYS[day], "side": side,
            "stop_pct": stop, "target_pct": target, "max_hold_days": hold, "source": "test", "confidence": conf}


def run(rows, sigs=None, adj=None, cfg=None):
    prices = bars("AAA", rows, adj)
    trades, eq = run_backtest(pd.DataFrame(sigs or [signal()]), cfg or config(), prices=prices)
    return trades.iloc[0], trades, eq


def test_stop_hit():
    t, _, _ = run([QUIET, (100, 100.5, 96, 97), QUIET])
    assert (t.exit_reason, t.exit_price, t.hold_days, t.exit_date) == ("stop", 97, 2, DAYS[1])


def test_target_hit():
    t, _, _ = run([QUIET, (101, 107, 100, 106.5), QUIET])
    assert (t.exit_reason, t.exit_price) == ("target", 106)


def test_stop_and_target_same_bar_stop_first():
    t, _, _ = run([QUIET, (100, 107, 96, 100)])
    assert (t.exit_reason, t.exit_price) == ("stop", 97)


def test_gap_through_stop_fills_at_open():
    t, _, _ = run([QUIET, (95, 96, 94, 95.5)])
    assert (t.exit_reason, t.exit_price) == ("stop", 95)


def test_gap_above_target_fills_at_open():
    t, _, _ = run([QUIET, (110, 111, 108, 109)])
    assert (t.exit_reason, t.exit_price) == ("target", 110)


def test_time_exit_and_open_at_end():
    t, _, _ = run([QUIET, QUIET, (100, 101, 99, 100.7), QUIET], [signal(hold=3)])
    assert (t.exit_reason, t.exit_price, t.hold_days, t.exit_date) == ("time", 100.7, 3, DAYS[2])
    t, _, _ = run([QUIET, (100, 101, 99, 100.4)], [signal(hold=5)])
    assert (t.exit_reason, t.exit_price) == ("open_at_end", 100.4)


def test_exit_monitor_exits_at_open_of_day_k():
    sig = {**signal(hold=5), "exit_open_day": 3}
    t, _, _ = run([QUIET, QUIET, (100.5, 101, 99, 100), QUIET], [sig])
    assert (t.exit_reason, t.exit_price, t.exit_date, t.hold_days) == ("monitor", 100.5, DAYS[2], 3)
    t, _, _ = run([QUIET, (100, 100.5, 96, 97), QUIET], [sig])               # stop before day k still applies
    assert t.exit_reason == "stop"


def test_locked_entry_day_is_not_filled():
    t, _, eq = run([(105, 105, 105, 105), QUIET])
    assert t.status == "no_fill_locked" and t.qty == 0
    assert (eq["equity"] == 1_000_000).all()


def test_split_during_hold_gives_raw_pnl():
    # 2:1 split before day 1: raw prices halve; adjusted (factor 0.5 before) stays continuous
    t, _, eq = run([QUIET, (50.4, 50.6, 50.2, 50.5)], [signal(hold=2)], adj=[0.5, 1.0])
    assert (t.exit_reason, t.entry_price, t.exit_price) == ("time", 100, 101)
    assert t.gross_pnl == pytest.approx(t.qty * 1.0)
    assert eq["equity"].iloc[-1] == pytest.approx(1_000_000 + t.net_pnl)


def test_costs_hand_calculation():
    c = trade_costs(100_000, 110_000, config()["backtest"]["costs"])
    # brokerage 20+20, STT 0.1% of 210000, NSE 0.00297%, SEBI 10/crore, stamp 0.015% of buy,
    # GST 18% of (brokerage + NSE + SEBI), DP 15.93 per sell
    assert c["brokerage"] == 40
    assert c["stt"] == pytest.approx(210)
    assert c["exchange_txn"] == pytest.approx(6.237)
    assert c["sebi_fee"] == pytest.approx(0.21)
    assert c["stamp_duty"] == pytest.approx(15)
    assert c["gst"] == pytest.approx(0.18 * 46.447)
    assert c["total"] == pytest.approx(295.73746)
    assert trade_costs(10_000, 0, config()["backtest"]["costs"])["brokerage"] == 10   # 0.1% cap


def test_position_size_rule():
    t, _, _ = run([QUIET, QUIET], [signal(stop=0.03, hold=1)])
    assert t.qty == 2000                              # 20% cap: 200000 / 100 (risk rule allows 3333)
    t, _, _ = run([QUIET, QUIET], [signal(stop=0.10, hold=1)])
    assert t.qty == 1000                              # risk rule: 10000 / (100 * 0.10)


def test_position_limit_duplicate_and_order():
    prices = pd.concat([bars(s, [QUIET] * 3) for s in ("AAA", "BBB", "CCC")])
    sigs = pd.DataFrame([signal("AAA", conf=0.6), signal("BBB", conf=0.9), signal("CCC", conf=np.nan),
                         signal("BBB", day=1, conf=0.99)])
    trades, _ = run_backtest(sigs, config(max_positions=2), prices=prices)
    status = trades.set_index("plan_id")["status"]
    assert status["BBB-0"] == "filled" and status["AAA-0"] == "filled"
    assert status["CCC-0"] == "skipped_max_positions"
    assert status["BBB-1"] == "skipped_duplicate"
    assert list(trades["plan_id"][:3]) == ["BBB-0", "AAA-0", "CCC-0"]          # confidence, NaN last


def test_no_price_and_short_ignored():
    prices = bars("AAA", [QUIET] * 3)
    sigs = pd.DataFrame([signal("ZZZ"), signal("AAA", side="short")])
    trades, _ = run_backtest(sigs, config(), prices=prices)
    assert dict(zip(trades["symbol"], trades["status"])) == {"ZZZ": "no_price", "AAA": "skipped_side"}


def test_equity_reconciles_with_trades():
    rng = np.random.default_rng(1)
    frames = []
    for s in ("AAA", "BBB", "CCC"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(DAYS))))
        o = c * np.exp(rng.normal(0, 0.005, len(DAYS)))
        frames.append(bars(s, np.c_[o, np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99, c]))
    sigs = pd.DataFrame([signal(s, day=d, hold=2) for s in ("AAA", "BBB", "CCC") for d in (0, 2, 4)])
    trades, eq = run_backtest(sigs, config(), prices=pd.concat(frames))
    filled = trades[trades["status"] == "filled"]
    assert len(filled) >= 6 and eq["n_open"].iloc[-1] == 0
    assert eq["equity"].iloc[-1] == pytest.approx(1_000_000 + filled["net_pnl"].sum())
    assert filled["net_pnl"].sum() == pytest.approx((filled["gross_pnl"] - filled["costs"]).sum())


def test_trading_metrics_known_series():
    eq = pd.DataFrame({"trade_date": DAYS[:4], "equity": [100.0, 110.0, 99.0, 108.9], "n_open": [1, 1, 0, 0]})
    trades = pd.DataFrame({"status": ["filled"] * 3, "net_pnl": [10.0, -5.0, 5.0], "ret_net": [0.1, -0.05, 0.05],
                           "hold_days": [2, 3, 4], "costs": [1.0, 1.0, 1.0]})
    m = trading_metrics(trades, eq, capital=100)
    r = np.array([0.0, 0.1, -0.1, 0.1])
    assert m["n_trades"] == 3 and m["win_rate"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx(3.0) and m["avg_ret"] == pytest.approx(0.1 / 3)
    assert m["total_return"] == pytest.approx(0.089)
    assert m["max_drawdown"] == pytest.approx(-0.1)
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert m["exposure"] == 0.5 and m["avg_hold_days"] == 3 and m["total_costs"] == 3
    assert m["cagr"] == pytest.approx(1.089 ** 63 - 1)


def test_bootstrap_trading_intervals():
    days = pd.bdate_range("2023-01-02", periods=120)
    rng = np.random.default_rng(0)
    eq = pd.DataFrame({"trade_date": days, "equity": 1e6 * np.cumprod(1 + rng.normal(0.001, 0.01, 120)),
                       "n_open": 1})
    trades = pd.DataFrame({"status": "filled", "exit_date": days[::3], "net_pnl": rng.normal(100, 1000, 40)})
    ci = bootstrap_trading(trades, eq, n=100, block=10)
    assert set(ci) == {"win_rate", "profit_factor", "sharpe"}
    assert all(lo <= hi for lo, hi in ci.values())


def test_buy_and_hold_and_index():
    prices = pd.concat([bars("AAA", [QUIET, (100, 111, 99, 110)]), bars("BBB", [QUIET, (100, 101, 89, 90)])])
    index = pd.DataFrame({"index_name": "Nifty 50", "trade_date": DAYS[:2], "open": [200.0, 201], "close": [202.0, 210]})
    cfg = config()
    eq = buy_and_hold(cfg, DAYS[0], DAYS[1], symbols=["AAA", "BBB"], prices=prices, index=index)
    c = cfg["backtest"]["costs"]
    qty = int((500_000 - trade_costs(500_000, 0, c)["total"]) // 100)     # cash cut for buy costs
    assert eq["n_open"].iloc[0] == 2 and qty < 5000
    spent = 2 * (qty * 100 + trade_costs(qty * 100, 0, c)["total"])
    assert eq["equity"].iloc[-1] == pytest.approx(1_000_000 - spent + qty * 110 + qty * 90)
    assert eq["nifty50"].iloc[-1] == pytest.approx(1_000_000 * 210 / 200)


def test_forecast_signals_rules():
    cfg = config()
    fc = pd.DataFrame({"model": ["m", "m", "m", "ma"], "symbol": ["AAA", "BBB", "AAA", "CCC"],
                       "trade_date": [DAYS[0]] * 2 + [DAYS[1], DAYS[0]], "horizon_days": [5, 5, 1, 5],
                       "p_up": [0.7, 0.5, 0.9, np.nan], "direction": [1, 1, 1, 1]})
    feats = pd.DataFrame({"symbol": ["AAA", "BBB", "AAA", "CCC"], "trade_date": [DAYS[0]] * 2 + [DAYS[1], DAYS[0]],
                          "atr14_pct": [0.02, 0.02, 0.02, 0.01]})
    sig = forecast_signals(fc, feats, cfg, threshold=0.6)
    assert list(sig["symbol"]) == ["AAA", "CCC"]
    assert sig["stop_pct"].tolist() == pytest.approx([0.03, 0.015])
    assert sig["target_pct"].tolist() == pytest.approx([0.06, 0.03])
    assert (sig["max_hold_days"] == 5).all() and (sig["side"] == "long").all()
