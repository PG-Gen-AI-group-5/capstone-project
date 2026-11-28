"""Point-in-time readers (task 6.6). Every method takes `as_of` and returns only what was public before it.

Tables are loaded once per store and filtered in memory, so an agent run over hundreds of days
does not re-read Parquet for every stock.
"""
from __future__ import annotations

from functools import cached_property

import pandas as pd

from src.config import Config
from src.store.db import read_table

IST = "Asia/Kolkata"


def as_of_for(trade_date, hhmm: str = "08:30") -> pd.Timestamp:
    """The forecast time for trading day d: 08:30 IST on d."""
    h, m = map(int, hhmm.split(":"))
    return (pd.Timestamp(trade_date).normalize() + pd.Timedelta(hours=h, minutes=m)).tz_localize(IST)


def _ts(as_of) -> pd.Timestamp:
    t = pd.Timestamp(as_of)
    return t.tz_localize(IST) if t.tzinfo is None else t


class PITStore:
    def __init__(self, cfg: Config, frames: dict[str, pd.DataFrame] | None = None):
        """`frames` overrides tables by name (used by tests to plant records)."""
        self.cfg = cfg
        self._frames = frames or {}

    def _load(self, name: str, layer: str = "lake") -> pd.DataFrame:
        if name in self._frames:
            return self._frames[name]
        try:
            return read_table(self.cfg, name, layer=layer)
        except FileNotFoundError:
            return pd.DataFrame()

    # ---------------------------------------------------------------- raw tables
    @cached_property
    def _announcements(self) -> pd.DataFrame:
        a = self._load("announcements")
        return a.sort_values("published_at").reset_index(drop=True) if len(a) else a

    @cached_property
    def _news(self) -> pd.DataFrame:
        return self._load("news")

    @cached_property
    def _meetings(self) -> pd.DataFrame:
        b = self._load("board_meetings")
        if len(b):
            b["known_at"] = b["announced_at"].fillna(b["published_at"])
        return b

    @cached_property
    def _features(self) -> pd.DataFrame:
        f = self._load("features_daily", "derived")
        if len(f):
            f["trade_date"] = pd.to_datetime(f["trade_date"])
        return f

    @cached_property
    def _prices(self) -> pd.DataFrame:
        p = self._load("prices_adj", "derived")
        if len(p):
            p["trade_date"] = pd.to_datetime(p["trade_date"])
        return p.sort_values(["symbol", "trade_date"]).reset_index(drop=True) if len(p) else p

    # ---------------------------------------------------------------- readers
    def announcements(self, as_of, symbol: str | None = None, days: int = 90,
                      important_only: bool = False) -> pd.DataFrame:
        a, t = self._announcements, _ts(as_of)
        if a.empty:
            return a
        m = (a["published_at"] < t) & (a["published_at"] >= t - pd.Timedelta(days=days))
        if symbol:
            m &= a["symbol"] == symbol
        if important_only:
            m &= a["is_important"]
        return a[m]

    def news(self, as_of, symbol: str | None = None, days: int = 30) -> pd.DataFrame:
        n, t = self._news, _ts(as_of)
        if n.empty:
            return n
        m = (n["published_at"] < t) & (n["published_at"] >= t - pd.Timedelta(days=days))
        if symbol:
            m &= n["symbol"] == symbol
        return n[m]

    def board_meetings(self, as_of, symbol: str | None = None) -> pd.DataFrame:
        """Meetings whose intimation was public before as_of (the meeting itself may be in the future)."""
        b, t = self._meetings, _ts(as_of)
        if b.empty:
            return b
        m = b["known_at"] < t
        if symbol:
            m &= b["symbol"] == symbol
        return b[m]

    def features(self, trade_date, symbol: str | None = None) -> pd.DataFrame:
        """Feature rows for day d. features_daily already holds only values known at 08:30 IST on d."""
        f = self._features
        m = f["trade_date"] == pd.Timestamp(trade_date)
        if symbol:
            m &= f["symbol"] == symbol
        return f[m]

    def prices(self, trade_date, symbol: str, lookback: int = 260) -> pd.DataFrame:
        """Adjusted daily bars strictly before day d (the last close known at 08:30 IST on d)."""
        p = self._prices
        rows = p[(p["symbol"] == symbol) & (p["trade_date"] < pd.Timestamp(trade_date))]
        return rows.tail(lookback)

    def trading_days(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(self._prices["trade_date"].unique()))
