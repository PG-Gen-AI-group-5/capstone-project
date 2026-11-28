"""Walk-forward trade backtest (tasks 17.1, 17.3-17.5): a trade journal and a daily equity curve.

Prices. Stops and targets are tested on the adjusted series (`prices_adj`) rescaled so that the
entry day's adjusted open equals the raw open: scale = raw_open / open on the entry day. A split or
bonus during the hold then does not look like a crash, while the entry price, the position size and
the P&L are in rupees as traded on the entry day: `qty` is the number of shares bought, and a later
rescaled price is the value of one entry-day share.

Timing. Signals for day d enter at the open of d. Sizing uses the equity at the close of d-1 and
the cash left after earlier entries; positions that exit during d still count as open at the open
of d, and their cash is available from d+1.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.backtest.costs import trade_costs
from src.config import Config
from src.store.db import read_table, universe

SIGNAL_COLUMNS = ["plan_id", "symbol", "signal_date", "side", "stop_pct", "target_pct", "max_hold_days",
                  "source", "confidence", "exit_open_day"]
TRADE_COLUMNS = ["plan_id", "symbol", "source", "signal_date", "entry_date", "entry_price", "exit_date",
                 "exit_price", "exit_reason", "qty", "gross_pnl", "costs", "net_pnl", "ret_net", "hold_days",
                 "status"]
EQUITY_COLUMNS = ["trade_date", "cash", "positions_value", "equity", "n_open"]


def load_prices(cfg: Config, symbols) -> pd.DataFrame:
    names = ", ".join(f"'{s}'" for s in sorted(set(symbols)))
    return read_table(cfg, "prices_adj", layer="derived", where=f"symbol IN ({names})")


def _arrays(prices: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for symbol, g in prices.sort_values("trade_date").groupby("symbol", sort=False):
        out[symbol] = {c: g[c].to_numpy(float) for c in ("open", "high", "low", "close", "raw_open")}
        out[symbol]["dates"] = g["trade_date"].to_numpy("datetime64[ns]")
    return out


def _path(a: dict, i: int, stop_pct: float, target_pct: float, hold: int, exit_open_day=np.nan) -> dict:
    """Exit of a long entered at the open of bar i. Gaps through a level fill at the open; if the stop
    and the target are both inside one bar, the stop is assumed to come first. `exit_open_day` k >= 2
    (entry day = 1) is an Exit Monitor decision made at 08:30 IST: exit at the open of the k-th day."""
    scale = a["raw_open"][i] / a["open"][i]
    entry = a["raw_open"][i]
    stop, target = entry * (1 - stop_pct), entry * (1 + target_pct)   # NaN target = no target
    last = min(i + hold, len(a["dates"])) - 1
    exit_idx, price, reason = last, a["close"][last] * scale, "time" if i + hold <= len(a["dates"]) else "open_at_end"
    for j in range(i, last + 1):
        o, h, lo = a["open"][j] * scale, a["high"][j] * scale, a["low"][j] * scale
        if j - i + 1 == exit_open_day and j > i:
            exit_idx, price, reason = j, o, "monitor"
            break
        if o <= stop or o >= target:
            exit_idx, price, reason = j, o, "stop" if o <= stop else "target"
            break
        if lo <= stop:
            exit_idx, price, reason = j, stop, "stop"
            break
        if h >= target:
            exit_idx, price, reason = j, target, "target"
            break
    return {"i": i, "scale": scale, "entry_date": a["dates"][i], "entry_price": entry, "exit_idx": exit_idx,
            "exit_date": a["dates"][exit_idx], "exit_price": price, "exit_reason": reason,
            "hold_days": exit_idx - i + 1}


def _order(signals: pd.DataFrame) -> pd.DataFrame:
    s = signals.copy()
    s["signal_date"] = pd.to_datetime(s["signal_date"])
    for c in ("confidence", "exit_open_day"):
        if c not in s:
            s[c] = np.nan
    s["_conf"] = s["confidence"].fillna(-np.inf)
    s = s.sort_values(["signal_date", "_conf", "symbol"], ascending=[True, False, True], kind="stable")
    return s.drop(columns="_conf").reset_index(drop=True)


def _buy_qty(budget_qty: float, entry: float, cash: float, costs: dict) -> int:
    """Shares to buy: the sizing limit, cut once so that shares plus buy costs fit in the cash."""
    qty = max(math.floor(budget_qty), 0)
    if qty and qty * entry + trade_costs(qty * entry, 0, costs)["total"] > cash:
        qty = max(math.floor((cash - trade_costs(qty * entry, 0, costs)["total"]) / entry), 0)
    return qty


def run_backtest(signals: pd.DataFrame, cfg: Config, prices: pd.DataFrame | None = None,
                 start=None, end=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate a long-only portfolio from signals. Returns (trades, equity); see module docstring."""
    bt, costs = cfg["backtest"], cfg["backtest"]["costs"]
    sig = _order(signals)
    if start is not None:
        sig = sig[sig["signal_date"] >= pd.Timestamp(start)]
    if end is not None:
        sig = sig[sig["signal_date"] <= pd.Timestamp(end)]
    sig = sig.reset_index(drop=True)
    if prices is None:
        prices = load_prices(cfg, sig["symbol"])
    prices = prices.assign(trade_date=pd.to_datetime(prices["trade_date"]))
    if end is not None:
        prices = prices[prices["trade_date"] <= pd.Timestamp(end)]       # nothing after `end` is seen
    arrays = _arrays(prices)

    # 1. Each signal's exit depends only on prices, so work it out first.
    rows = []
    for s in sig.itertuples(index=False):
        row = {c: getattr(s, c) for c in ("plan_id", "symbol", "source", "signal_date")}
        a = arrays.get(s.symbol)
        i = np.searchsorted(a["dates"], np.datetime64(s.signal_date, "ns")) if a is not None else -1
        if s.side != "long":
            row["status"] = "skipped_side"
        elif a is None or i >= len(a["dates"]) or a["dates"][i] != np.datetime64(s.signal_date, "ns") \
                or not np.isfinite(a["raw_open"][i]) or not a["open"][i] > 0:
            row["status"] = "no_price"
        elif a["high"][i] == a["low"][i]:
            row["status"] = "no_fill_locked"
        elif not (np.isfinite(s.stop_pct) and 0 < s.stop_pct < 1):
            row["status"] = "skipped_size"
        else:
            row["_path"] = _path(a, i, s.stop_pct, s.target_pct, int(s.max_hold_days), s.exit_open_day)
        rows.append(row)

    # 2. Walk the calendar: entries at the open, exits during the day, mark at the close.
    paths = [r["_path"] for r in rows if "_path" in r]
    first = pd.Timestamp(start) if start is not None else sig["signal_date"].min()
    last = max([pd.Timestamp(p["exit_date"]) for p in paths] + [sig["signal_date"].max()]) \
        if len(sig) else first
    days = np.sort(prices.loc[prices["trade_date"].between(first, last), "trade_date"].unique())
    by_day = {d: list(g) for d, g in pd.Series(range(len(rows)), index=sig["signal_date"]).groupby(level=0)}
    cash, equity_prev, open_pos, curve = float(bt["capital"]), float(bt["capital"]), [], []
    for d in days:
        d = pd.Timestamp(d)
        for k in by_day.get(d, []):
            row = rows[k]
            if "_path" not in row:
                continue
            p = row.pop("_path")
            entry = p["entry_price"]
            if any(pos["symbol"] == row["symbol"] for pos in open_pos):
                row["status"] = "skipped_duplicate"
            elif len(open_pos) >= bt["max_positions"]:
                row["status"] = "skipped_max_positions"
            else:
                stop_pct = sig.at[k, "stop_pct"]
                limit = min(equity_prev * bt["risk_per_trade"] / (entry * stop_pct),
                            equity_prev * bt["max_position_pct"] / entry, cash / entry)
                qty = _buy_qty(limit, entry, cash, costs)
                if qty < 1:
                    row["status"] = "skipped_size"
                    continue
                buy_cost = trade_costs(qty * entry, 0, costs)["total"]
                cash -= qty * entry + buy_cost
                row.update(status="filled", qty=qty, _buy_cost=buy_cost, **p)
                open_pos.append(row)
        for pos in [p for p in open_pos if pd.Timestamp(p["exit_date"]) == d]:
            sell_cost = trade_costs(0, pos["qty"] * pos["exit_price"], costs)["total"]
            cash += pos["qty"] * pos["exit_price"] - sell_cost
            pos["gross_pnl"] = pos["qty"] * (pos["exit_price"] - pos["entry_price"])
            pos["costs"] = pos.pop("_buy_cost") + sell_cost
            pos["net_pnl"] = pos["gross_pnl"] - pos["costs"]
            pos["ret_net"] = pos["net_pnl"] / (pos["entry_price"] * pos["qty"])
            open_pos.remove(pos)
        value = 0.0
        for pos in open_pos:
            a = arrays[pos["symbol"]]
            j = np.searchsorted(a["dates"], np.datetime64(d, "ns"), side="right") - 1   # last close up to d
            value += pos["qty"] * a["close"][j] * pos["scale"]
        equity_prev = cash + value
        curve.append({"trade_date": d, "cash": cash, "positions_value": value, "equity": equity_prev,
                      "n_open": len(open_pos)})

    trades = pd.DataFrame(rows).reindex(columns=TRADE_COLUMNS)
    for c in ("entry_date", "exit_date"):
        trades[c] = pd.to_datetime(trades[c])
    trades["qty"] = trades["qty"].fillna(0).astype(int)
    return trades, pd.DataFrame(curve, columns=EQUITY_COLUMNS)


def buy_and_hold(cfg: Config, start, end, symbols=None, prices: pd.DataFrame | None = None,
                 index: pd.DataFrame | None = None) -> pd.DataFrame:
    """Equal-weight buy-and-hold bought at the first day's open (buy costs, no sell), plus the Nifty 50
    index scaled to the same capital (no costs). Columns: EQUITY_COLUMNS + nifty50.

    The default stock list is today's Nifty 50 tier, so this benchmark has survivorship bias."""
    capital, costs = float(cfg["backtest"]["capital"]), cfg["backtest"]["costs"]
    symbols = list(universe(cfg, "nifty50")["symbol"]) if symbols is None else list(symbols)
    prices = load_prices(cfg, symbols) if prices is None else prices[prices["symbol"].isin(symbols)]
    prices = prices.assign(trade_date=pd.to_datetime(prices["trade_date"]))
    prices = prices[prices["trade_date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    days = np.sort(prices["trade_date"].unique())
    day0 = prices[prices["trade_date"] == days[0]].set_index("symbol")
    alloc, cash, qty, scale = capital / len(day0), capital, {}, {}
    for s, r in day0.iterrows():                      # stocks without a price on day 1 are left out
        scale[s] = r["raw_open"] / r["open"]
        qty[s] = _buy_qty(alloc / r["raw_open"], r["raw_open"], alloc, costs)
        cash -= qty[s] * r["raw_open"] + trade_costs(qty[s] * r["raw_open"], 0, costs)["total"]
    close = prices.pivot(index="trade_date", columns="symbol", values="close").reindex(days).ffill()[list(qty)]
    value = (close * pd.Series(scale) * pd.Series(qty)).sum(axis=1)
    out = pd.DataFrame({"trade_date": days, "cash": cash, "positions_value": value.to_numpy(),
                        "equity": cash + value.to_numpy(), "n_open": sum(q > 0 for q in qty.values())})
    if index is None:
        index = read_table(cfg, "index_daily", where="index_name = 'Nifty 50'")
    nifty = index[index["index_name"] == "Nifty 50"].assign(trade_date=lambda x: pd.to_datetime(x["trade_date"]))
    nifty = nifty.drop_duplicates("trade_date", keep="last").set_index("trade_date").reindex(days).ffill()
    base = nifty["open"].iloc[0] if "open" in nifty and pd.notna(nifty["open"].iloc[0]) else nifty["close"].iloc[0]
    out["nifty50"] = (nifty["close"] / base * capital).to_numpy()
    return out
