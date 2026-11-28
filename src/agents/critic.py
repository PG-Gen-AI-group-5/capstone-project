"""Critic agent (tasks 12.7–12.8): code rule checks, then an LLM review. Verdict: accept / revise / reject.

Rule codes (each has a test in tests/test_agents.py):
  LOOKAHEAD        evidence or a citation dated at or after as_of          -> reject (hard)
  FAKE_CITATION    a quote that is not an exact substring of its record    -> revise (sticky)
  NO_CITATION      a trade that leans on evidence but cites none of it     -> revise
  LOW_RR           target / stop below the minimum reward-to-risk          -> revise (sticky)
  CATALYST_IN_HOLD results/board meeting inside the planned hold           -> revise
  OVERCONFIDENT    confidence above the cap                                -> revise
  LOW_CONFIDENCE   a long with confidence <= 0.50                          -> revise (sticky)
On the last allowed revision round (revisions >= max_revisions) an LLM "revise" becomes "reject". LOOKAHEAD,
FAKE_CITATION, LOW_RR and LOW_CONFIDENCE (sticky) still reject; the other flags with an LLM "accept" are
accepted with the flag kept on the plan. On a revision round the LLM also sees the previous verdict and its
instructions.
"""
from __future__ import annotations

import re

import pandas as pd

from src.agents.analysts import brief
from src.contracts import Citation, CriticReview, CriticVerdict, Evidence
from src.retrieval.search import check_citations, evidence_after

HARD = {"LOOKAHEAD"}
STICKY = {"LOOKAHEAD", "FAKE_CITATION", "LOW_RR", "LOW_CONFIDENCE"}
EVIDENCE_WORDS = ("announced", "announcement", "press release", "order win", "board meeting", "credit rating")


def rule_checks(plan: dict, evidence: list[dict], catalysts: list[dict], as_of, days: pd.DatetimeIndex,
                min_rr: float, conf_cap: float) -> list[str]:
    ev = [Evidence(**e) for e in evidence]
    cites = [Citation(**c) for c in plan["citations"]]
    flags = []
    cited_ids = {c.evidence_id for c in cites}
    if evidence_after(ev, as_of) or any(e.evidence_id in cited_ids and pd.Timestamp(e.published_at) >= pd.Timestamp(as_of)
                                        for e in ev):
        flags.append("LOOKAHEAD")
    if not plan["take_trade"]:
        return flags
    if check_citations(cites, ev)["bad"]:
        flags.append("FAKE_CITATION")
    rationale = plan["rationale"].lower()
    if ev and not cites and (any(re.search(rf"\b{re.escape(e.evidence_id)}\b", plan["rationale"], re.IGNORECASE)
                                 for e in ev)
                             or any(w in rationale for w in EVIDENCE_WORDS)):
        flags.append("NO_CITATION")
    if plan["reward_risk"] < min_rr:
        flags.append("LOW_RR")
    start = pd.Timestamp(plan["trade_date"])
    pos = days.searchsorted(start)
    end = days[min(pos + plan["holding_days"] - 1, len(days) - 1)]
    if any(c["kind"] in ("results", "board_meeting") and start <= pd.Timestamp(c["date"]) <= end for c in catalysts):
        flags.append("CATALYST_IN_HOLD")
    if plan["confidence"] > conf_cap:
        flags.append("OVERCONFIDENT")
    if plan["confidence"] <= 0.50:                       # below this a long has no expected edge
        flags.append("LOW_CONFIDENCE")
    return flags


def _previous_text(verdict: dict | None) -> str:
    """The last round's verdict as the Critic would state it again: reasons plus the instructions."""
    if not verdict:
        return "none"
    lines = [str(r) for r in verdict.get("reasons") or []]
    if verdict.get("instructions"):
        lines.append(str(verdict["instructions"]))
    return "\n".join(lines) if lines else "none"


def run(desk, state: dict) -> dict:
    a = desk.cfg["agents"]
    plan, sym, d = state["plan"], state["symbol"], state["trade_date"]
    flags = rule_checks(plan, state["evidence"], state["catalysts"], desk.as_of(d), desk.days,
                        a["min_reward_risk"], a["overconfidence_cap"])
    desk.note("critic", state["plan_id"], sym, d, "rules", {"flags": flags})
    revisions = state.get("revisions", 0)
    last_round = revisions >= a["max_revisions"]

    if HARD & set(flags):
        verdict = CriticVerdict(verdict="reject", rule_flags=flags, reasons=["evidence dated after the forecast time"])
    elif not plan["take_trade"]:
        verdict = CriticVerdict(verdict="accept", rule_flags=flags, reasons=["no trade proposed"])
    elif desk.ablation == "no_critic":
        verdict = CriticVerdict(verdict="accept", rule_flags=flags, reasons=["critic disabled (ablation)"])
    else:
        ev = "\n".join(f"{e['evidence_id']} | {e['title']} | {e['text']}" for e in state["evidence"]) or "(none)"
        plan_view = plan
        if desk.ablation == "masked":                # hidden-name test: keep the decision, drop the identity
            plan_view = {k: v for k, v in plan.items() if k not in ("symbol", "plan_id", "as_of", "trade_date")}
        review = desk.ask("critic", CriticReview, state["plan_id"], sym, d, company=desk.company(sym),
                          symbol=desk.ticker(sym), as_of=desk.date_label(d) + " 08:30", trade_date=desk.date_label(d),
                          flags=flags or "none", plan=plan_view, evidence=ev,
                          previous=_previous_text(state.get("verdict")),
                          bull=desk.mask(brief(state.get("bull")), sym),
                          bear=desk.mask(brief(state.get("bear")), sym))
        v = review.verdict
        if last_round:
            # no revision rounds left: a fixable-error verdict can only end the plan, and sticky flags reject
            if v == "revise" or STICKY & set(flags):
                v = "reject"
        elif flags and v == "accept":
            v = "revise"
        verdict = CriticVerdict(verdict=v, rule_flags=flags, reasons=review.reasons, instructions=review.instructions)
    out = {"verdict": verdict.model_dump()}
    if verdict.verdict == "revise":
        out["revisions"] = revisions + 1
    return out
