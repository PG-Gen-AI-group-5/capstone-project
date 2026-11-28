"""LangGraph orchestration (tasks 13.1–13.3).

Day graph:    planner --Send--> analyze (one branch per picked stock, run in parallel) --> END
Stock graph:  retriever -> bull_open & bear_open (parallel) -> rebuttals -> forecaster -> critic
              critic --revise (max N rounds)--> forecaster;  critic --accept/reject--> END
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.agents import analysts, critic, forecaster, planner, retriever
from src.agents.desk import Desk


class StockState(TypedDict, total=False):
    plan_id: str
    symbol: str
    trade_date: str
    setup: str
    features: dict
    ref_price: float
    evidence: list
    evidence_summary: dict
    context: str
    catalysts: list
    citation_check_retriever: dict
    bull: dict | None
    bear: dict | None
    debate: list
    forecast: dict
    plan: dict
    verdict: dict
    revisions: int


class DayState(TypedDict, total=False):
    trade_date: str
    candidates: list[dict]
    picks: list[str]
    results: Annotated[list[dict], operator.add]


def stock_graph(desk: Desk):
    g = StateGraph(StockState)
    g.add_node("retriever", lambda s: retriever.run(desk, s))
    g.add_node("bull_open", lambda s: analysts.bull_open(desk, s))
    g.add_node("bear_open", lambda s: analysts.bear_open(desk, s))
    g.add_node("rebuttals", lambda s: analysts.rebuttals(desk, s))
    g.add_node("forecaster", lambda s: forecaster.run(desk, s))
    g.add_node("critic", lambda s: critic.run(desk, s))
    g.add_edge(START, "retriever")
    g.add_edge("retriever", "bull_open")
    g.add_edge("retriever", "bear_open")
    g.add_edge(["bull_open", "bear_open"], "rebuttals")
    g.add_edge("rebuttals", "forecaster")
    g.add_edge("forecaster", "critic")
    g.add_conditional_edges("critic", lambda s: "forecaster" if s["verdict"]["verdict"] == "revise" else END,
                            ["forecaster", END])
    return g.compile()


def day_graph(desk: Desk, picks_override: dict[str, list[str]] | None = None):
    """picks_override: trade_date -> symbols, to rerun the same stocks and days (ablations)."""
    sg = stock_graph(desk)

    def plan_node(s: DayState) -> dict:
        cands = pd.DataFrame(s["candidates"])
        if picks_override is not None:
            picks = [p for p in picks_override.get(s["trade_date"], []) if p in set(cands.get("symbol", []))]
        else:
            picks = planner.run(desk, s["trade_date"], cands) if len(cands) else []
        return {"picks": picks}

    def fan_out(s: DayState) -> list[Send]:
        by_sym = {c["symbol"]: c for c in s["candidates"]}
        return [Send("analyze", {"trade_date": s["trade_date"], "cand": by_sym[p]}) for p in s["picks"]]

    def analyze(s: dict[str, Any]) -> dict:
        c, d = s["cand"], s["trade_date"]
        plan_id = f"{d}-{c['symbol']}"
        prices = desk.store.prices(d, c["symbol"], lookback=1)
        ref = float(prices["close"].iloc[-1] / prices["adj_factor"].iloc[-1]) if len(prices) else 0.0
        init = {"plan_id": plan_id, "symbol": c["symbol"], "trade_date": d, "setup": c["setup"], "features": c,
                "ref_price": ref, "revisions": 0}
        try:
            out = sg.invoke(init, {"recursion_limit": 40})
            return {"results": [{"plan_id": plan_id, **{k: out.get(k) for k in
                                 ("plan", "verdict", "evidence", "evidence_summary", "debate", "bull", "bear",
                                  "catalysts", "citation_check_retriever", "revisions")}}]}
        except Exception as e:  # noqa: BLE001  one stock failing never stops the day
            desk.note("graph", plan_id, c["symbol"], d, "error", {"error": repr(e)[:500]})
            return {"results": [{"plan_id": plan_id, "error": repr(e)[:500]}]}

    g = StateGraph(DayState)
    g.add_node("planner", plan_node)
    g.add_node("analyze", analyze)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["analyze"])
    g.add_edge("analyze", END)
    return g.compile()
