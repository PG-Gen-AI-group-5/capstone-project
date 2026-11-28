"""Planner agent (task 12.1): picks which of the day's setups get full desk analysis."""
from __future__ import annotations

import pandas as pd

from src.agents.desk import Desk
from src.agents.retriever import regime
from src.contracts import PlannerOut
from src.features import setups


def candidates(desk: Desk, trade_date) -> pd.DataFrame:
    """Setups on day d plus the facts the Planner sees: news count, results meeting ahead."""
    f = setups.candidates(desk.store.features(trade_date))
    if f.empty:
        return f
    as_of = desk.as_of(trade_date)
    pos = desk.days.searchsorted(pd.Timestamp(trade_date))
    end = desk.days[min(pos + 9, len(desk.days) - 1)]
    f["n_important_10d"] = [len(desk.store.announcements(as_of, s, days=10, important_only=True)) for s in f["symbol"]]
    f["results_ahead"] = [any(c["kind"] == "results" for c in desk.catalysts.stock(s, as_of, trade_date, end))
                          for s in f["symbol"]]
    return f.reset_index(drop=True)


def run(desk: Desk, trade_date, cands: pd.DataFrame) -> list[str]:
    k = desk.cfg["agents"]["max_picks_per_day"]
    if len(cands) <= k:
        picks = list(cands["symbol"])
        desk.note("planner", "", "", trade_date, "rule", {"picks": picks, "reason": "few setups: all analysed"})
        return picks
    table = "\n".join(
        f"{desk.ticker(r.symbol) if desk.ablation != 'masked' else 'S' + str(i)} | {r.setup} | 20d {100 * r.ret_20:+.1f}% | "
        f"RSI {100 * r.rsi14:.0f} | vs Nifty {100 * r.rs_nifty_20:+.1f}% | vol z {r.logvol_z20:+.1f} | "
        f"important news 10d: {r.n_important_10d} | results within 10d: {'yes' if r.results_ahead else 'no'}"
        for i, r in enumerate(cands.itertuples()))
    out = desk.ask("planner", PlannerOut, "", "", trade_date, as_of=desk.date_label(trade_date) + " 08:30",
                   trade_date=desk.date_label(trade_date), regime=regime(cands.iloc[0]), max_picks=k,
                   table="symbol | setup | 20d return | RSI | 20d vs Nifty | volume z | news | results\n" + table)
    valid = list(cands["symbol"]) if desk.ablation != "masked" else [f"S{i}" for i in range(len(cands))]
    to_sym = dict(zip(valid, cands["symbol"]))
    picks = [to_sym[p.symbol] for p in sorted(out.picks, key=lambda p: p.priority) if p.symbol in to_sym]
    return list(dict.fromkeys(picks))[:k]
