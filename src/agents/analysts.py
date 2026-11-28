"""Bull and Bear analysts (tasks 12.3–12.5): opening cases, then one rebuttal round each."""
from __future__ import annotations

from src.agents.desk import Desk
from src.contracts import AnalystCase


def _case(desk: Desk, state: dict, side: str, rebuttal_of: dict | None) -> AnalystCase:
    task = ""
    if rebuttal_of:
        task = (f"\nREBUTTAL ROUND. The other side argued: {rebuttal_of['thesis']} Claims: "
                f"{[c['claim'] for c in rebuttal_of['claims']]}\nAnswer its strongest points in `rebuttal`, then restate "
                f"your thesis and strength (lower it if the other side is right).\n")
    sym, d = state["symbol"], state["trade_date"]
    return desk.ask(side, AnalystCase, state["plan_id"], sym, d, company=desk.company(sym), symbol=desk.ticker(sym),
                    trade_date=desk.date_label(d), as_of=desk.date_label(d) + " 08:30", context=state["context"],
                    rebuttal_task=task)


def bull_open(desk: Desk, state: dict) -> dict:
    return {"bull": _case(desk, state, "bull", None).model_dump()}


def bear_open(desk: Desk, state: dict) -> dict:
    if desk.ablation == "single_analyst":
        return {"bear": None}
    return {"bear": _case(desk, state, "bear", None).model_dump()}


def rebuttals(desk: Desk, state: dict) -> dict:
    if state.get("bear") is None:                     # single-analyst ablation: no debate
        return {}
    bull = _case(desk, state, "bull", state["bear"])
    bear = _case(desk, state, "bear", state["bull"])
    return {"bull": bull.model_dump(), "bear": bear.model_dump(),
            "debate": [state["bull"], state["bear"], bull.model_dump(), bear.model_dump()]}


def brief(case: dict | None) -> str:
    if not case:
        return "(no case)"
    claims = "; ".join(c["claim"] for c in case["claims"])
    return f"strength {case['strength']:.2f}. {case['thesis']} Claims: {claims}. Rebuttal: {case.get('rebuttal', '')}"
