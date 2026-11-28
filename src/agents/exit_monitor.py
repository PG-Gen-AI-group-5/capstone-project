"""Exit Monitor agent (task 12.9): re-checks each open trade before the open of every holding day.

Stops, targets and time exits are mechanical and live in the backtester. The agent is consulted only when an
important announcement for the stock appeared since the last check; an "exit" becomes `exit_open_day` (exit at
that day's 09:15 open), so the decision uses only what was public at 08:30 IST that day.
"""
from __future__ import annotations

import pandas as pd

from src.agents.desk import Desk
from src.contracts import ExitDecision


def run(desk: Desk, plan: dict) -> dict:
    sym, entry = plan["symbol"], pd.Timestamp(plan["trade_date"])
    pos = desk.days.searchsorted(entry)
    seen = desk.as_of(entry)
    decisions = []
    for k in range(2, int(plan["holding_days"]) + 1):
        if pos + k - 1 >= len(desk.days):
            break
        day = desk.days[pos + k - 1]
        as_of = desk.as_of(day)
        new = desk.store.announcements(as_of, sym, days=15, important_only=True)
        new = new[new["published_at"] >= seen]
        seen = as_of
        if new.empty:
            continue
        masked = desk.ablation == "masked"
        if masked:                              # hidden-name test: ids are e1..eN, as in the Retriever
            ev = "\n".join(f"e{i} | {desk.mask(str(r.category), sym)} | {desk.mask(str(r.summary), sym)}"
                           for i, r in enumerate(new.itertuples(), 1))
        else:
            ev = "\n".join(f"{r.doc_id} | {r.published_at:%Y-%m-%d %H:%M} | "
                           f"{desk.mask(str(r.category), sym)} | {desk.mask(str(r.summary), sym)}"
                           for r in new.itertuples())
        out = desk.ask("exit_monitor", ExitDecision, plan["plan_id"], sym, day, company=desk.company(sym),
                       symbol=desk.ticker(sym), entry_date=desk.date_label(entry),
                       stop_pct=round(100 * plan["stop_pct"], 1), target_pct=round(100 * plan["target_pct"], 1),
                       holding_days=plan["holding_days"], as_of=f"trading day {k} of the hold, 08:30",
                       trade_date=desk.date_label(day), rationale=plan["rationale"], evidence=ev)
        decisions.append({"day": k, "date": str(day.date()), **out.model_dump()})
        if out.action == "exit":
            return {"exit_open_day": k, "exit_decisions": decisions}
    return {"exit_open_day": None, "exit_decisions": decisions}
