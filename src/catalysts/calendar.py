"""Catalyst calendar (tasks 7.1–7.4): scheduled events that can move a stock during a holding period.

Stock events come from board-meeting intimations public before as_of. Market events (F&O monthly expiry,
Union Budget, RBI policy) are scheduled in advance, so their dates are known at any as_of.
"""
from __future__ import annotations

import pandas as pd

from src.config import Config
from src.store.pit import PITStore

BUDGET_DAYS = ["2016-02-29", "2017-02-01", "2018-02-01", "2019-02-01", "2019-07-05", "2020-02-01",
               "2021-02-01", "2022-02-01", "2023-02-01", "2024-02-01", "2024-07-23", "2025-02-01",
               "2026-02-01"]
TUESDAY_EXPIRY_FROM = pd.Timestamp("2025-09-01")      # NSE moved monthly F&O expiry to Tuesday


def fno_expiries(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Monthly expiry: last Thursday (last Tuesday from Sep 2025), moved to the previous trading day."""
    out = []
    last_day = days.max()
    for month in pd.period_range(days.min(), days.max(), freq="M"):
        last = month.to_timestamp(how="end").normalize()
        if last > last_day:                       # month not over yet in this data: its expiry may be unknown
            continue
        weekday = 1 if last >= TUESDAY_EXPIRY_FROM else 3
        d = last - pd.Timedelta(days=(last.weekday() - weekday) % 7)
        prior = days[days <= d]
        if len(prior):
            out.append(prior[-1])
    return pd.DatetimeIndex(out)


class Catalysts:
    def __init__(self, cfg: Config, store: PITStore | None = None):
        self.cfg = cfg
        self.store = store or PITStore(cfg)
        days = self.store.trading_days()
        self.expiries = fno_expiries(days) if len(days) else pd.DatetimeIndex([])
        rbi = cfg.manual_dir / "rbi_policy.csv"
        self.rbi = pd.to_datetime(pd.read_csv(rbi)["decision_date"]) if rbi.exists() else pd.Series(dtype="datetime64[ns]")

    def market(self, start, end) -> list[dict]:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        out = [{"date": d, "kind": "fno_expiry", "title": "F&O monthly expiry"} for d in self.expiries
               if start <= d <= end]
        out += [{"date": pd.Timestamp(d), "kind": "budget", "title": "Union Budget"} for d in BUDGET_DAYS
                if start <= pd.Timestamp(d) <= end]
        out += [{"date": d, "kind": "rbi_policy", "title": "RBI MPC policy decision"} for d in self.rbi
                if start <= d <= end]
        return out

    def stock(self, symbol: str, as_of, start, end) -> list[dict]:
        b = self.store.board_meetings(as_of, symbol)
        if b.empty:
            return []
        b = b[(b["meeting_date"] >= pd.Timestamp(start)) & (b["meeting_date"] <= pd.Timestamp(end))]
        b = b.drop_duplicates("meeting_date")
        return [{"date": r.meeting_date, "kind": "results" if "result" in f"{r.purpose} {r.description}".lower() else "board_meeting",
                 "title": f"Board meeting: {r.purpose}"} for r in b.itertuples()]

    def between(self, symbol: str, as_of, start, end) -> list[dict]:
        """Catalysts for `symbol` between start and end, as known at as_of (task 7.4)."""
        events = self.stock(symbol, as_of, start, end) + self.market(start, end)
        return sorted(events, key=lambda e: e["date"])
