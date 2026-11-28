"""Forecaster agent (task 12.6): turns the setup and the debate into a trade plan. Prices come from code."""
from __future__ import annotations

import pandas as pd

from src.agents.analysts import brief
from src.agents.desk import Desk
from src.contracts import ForecastOut, TradePlan
from src.features import setups


def run(desk: Desk, state: dict) -> dict:
    sym, d, f = state["symbol"], state["trade_date"], state["features"]
    pairs = setups.combos(f["atr14_pct"])
    table = "\n".join(f"{c['stop_option']} | {100 * c['stop_pct']:.2f}% | {c['target_option']} | "
                      f"{100 * c['target_pct']:.2f}% | {c['reward_risk']:.2f}" for c in pairs)
    evidence_ids = ", ".join(e["evidence_id"] for e in state.get("evidence") or []) or "(none)"
    feedback = ""
    if state.get("verdict") and state["verdict"]["verdict"] == "revise":
        v = state["verdict"]
        feedback = (f"\nCRITIC FEEDBACK on your previous plan (revise it): flags {v['rule_flags']}; "
                    f"{'; '.join(v['reasons'])}. {v['instructions']}\n")
    out: ForecastOut = desk.ask("forecaster", ForecastOut, state["plan_id"], sym, d, company=desk.company(sym),
                                symbol=desk.ticker(sym), trade_date=desk.date_label(d),
                                as_of=desk.date_label(d) + " 08:30", context=state["context"],
                                bull=brief(state.get("bull")), bear=brief(state.get("bear")), critic_feedback=feedback,
                                combos=table, min_rr=desk.cfg["agents"]["min_reward_risk"],
                                evidence_ids=evidence_ids, rvol20=f"{f['rvol_20']:.4f}")
    stop_pct, target_pct = setups.levels(f["atr14_pct"], out.stop_option, out.target_option)
    plan = TradePlan(
        plan_id=state["plan_id"], symbol=sym, as_of=str(desk.as_of(d)), trade_date=str(pd.Timestamp(d).date()),
        setup=state["setup"], direction=out.direction, take_trade=out.take_trade and out.direction == "up",
        confidence=out.confidence, holding_days=out.holding_days, stop_pct=stop_pct, target_pct=target_pct,
        reward_risk=round(target_pct / stop_pct, 2), ref_price=float(state.get("ref_price") or 0.0),
        vol_forecast=out.vol_forecast, rationale=out.rationale, citations=out.key_citations,
        revision=state.get("revisions", 0))
    return {"plan": plan.model_dump(), "forecast": out.model_dump()}
