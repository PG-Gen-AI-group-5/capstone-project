"""Event impact memory (tasks 9.1–9.3): how stocks reacted to past announcements of each type.

An event's reaction is the cumulative abnormal return (stock minus Nifty 50) over trading days 0..4 from
its first informed day. A past event may inform a decision only when its 5-day window closed before as_of.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.event_study import abnormal_returns, event_days, event_windows
from src.config import Config
from src.store.db import read_table, write_table

BUCKETS = [  # (bucket, substrings of the NSE category, lower-case)
    ("results", ["financial result", "outcome of board meeting"]),
    ("order_win", ["order", "contract", "bagging"]),
    ("deal", ["acquisition", "amalgamation", "merger", "scheme of arrangement", "takeover", "demerger",
              "sale or disposal", "restructuring"]),
    ("rating", ["credit rating"]),
    ("management", ["director", "management", "appointment", "resignation", "kmp"]),
    ("capital", ["buyback", "dividend", "fund raising", "allotment"]),
    ("regulatory", ["action(s) taken", "penalty", "clarification"]),
    ("press_release", ["press release"]),
]
WINDOW = 5


def bucket(category: str) -> str:
    c = str(category).lower()
    for name, keys in BUCKETS:
        if any(k in c for k in keys):
            return name
    return "other"


def build(cfg: Config) -> dict:
    """Event table: one row per important announcement with its 5-day abnormal return (task 9.1)."""
    prices = read_table(cfg, "prices_adj", layer="derived", columns=["symbol", "trade_date", "close"])
    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    close = prices.pivot(index="trade_date", columns="symbol", values="close").sort_index()
    idx = read_table(cfg, "index_daily", where="index_name = 'Nifty 50'", columns=["trade_date", "close"])
    nifty = idx.assign(trade_date=pd.to_datetime(idx["trade_date"])).set_index("trade_date")["close"].sort_index()
    ar = abnormal_returns(np.log(close).diff(), np.log(nifty).diff())
    days = pd.DatetimeIndex(ar.index)

    a = read_table(cfg, "announcements", where="is_important",
                   columns=["doc_id", "symbol", "category", "summary", "published_at"])
    a["bucket"] = a["category"].map(bucket)
    a["event_day"] = event_days(a["published_at"], days)
    a = a.dropna(subset=["event_day"])
    a = a.drop_duplicates(["symbol", "event_day", "bucket"]).reset_index(drop=True)
    w = event_windows(ar, a, pre=0, post=WINDOW - 1)
    a["car_5"] = w.sum(axis=1, min_count=WINDOW)
    pos = days.get_indexer(a["event_day"])
    end_pos = np.minimum(pos + WINDOW - 1, len(days) - 1)
    a["window_end"] = days[end_pos]
    a.loc[pos + WINDOW - 1 >= len(days), "car_5"] = np.nan
    a = a.dropna(subset=["car_5"])
    out = a[["doc_id", "symbol", "category", "bucket", "event_day", "window_end", "car_5"]]
    out = out.sort_values("event_day").reset_index(drop=True)
    write_table(cfg, "events", out)
    return {"events": len(out), "by_bucket": out["bucket"].value_counts().to_dict()}


class EventMemory:
    def __init__(self, cfg: Config, events: pd.DataFrame | None = None):
        if events is None:
            events = read_table(cfg, "events", layer="derived")
        events = events.copy()                       # never mutate the caller's frame
        events["window_end"] = pd.to_datetime(events["window_end"])
        self.events = events.sort_values("window_end").reset_index(drop=True)

    def similar(self, symbol: str, bucket_name: str, trade_date) -> dict:
        """Summary of past events of this type whose window closed before day d (task 9.2–9.3)."""
        e = self.events[(self.events["bucket"] == bucket_name) & (self.events["window_end"] < pd.Timestamp(trade_date))]
        e = e.sort_values("window_end")
        own = e[e["symbol"] == symbol].sort_values("window_end")

        def stats(x: pd.DataFrame) -> dict:
            if x.empty:
                return {"n": 0}
            return {"n": len(x), "mean_car5_pct": round(100 * x["car_5"].mean(), 2),
                    "share_positive": round(float((x["car_5"] > 0).mean()), 2),
                    "mean_abs_car5_pct": round(100 * x["car_5"].abs().mean(), 2)}

        return {"bucket": bucket_name, "this_stock": stats(own.tail(20)), "all_stocks": stats(e.tail(500))}
