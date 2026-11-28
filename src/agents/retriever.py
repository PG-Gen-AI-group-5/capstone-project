"""Retriever agent (task 12.2): fetch evidence known before as_of, summarise it with citations, and build
the shared context (technical snapshot, regime, catalysts, event memory, base forecast) for the debate."""
from __future__ import annotations

import pandas as pd

from src.agents.desk import Desk
from src.contracts import EvidenceSummary
from src.retrieval.search import check_citations

QUERY = {"breakout": "order win results growth guidance expansion launch",
         "pullback_uptrend": "results guidance order rating management",
         "momentum": "order win results acquisition rating upgrade",
         "oversold_bounce": "penalty resignation downgrade results loss litigation"}
EVENT_TO_BUCKET = {"results": "results", "order_win": "order_win", "management": "management", "rating": "rating",
                   "corporate_action": "capital", "deal": "deal", "regulatory": "regulatory"}


def pct(x, digits=1) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:+.{digits}f}%"


def technical(f: pd.Series) -> str:
    return (f"20d return {pct(f.ret_20)}, 5d return {pct(f.ret_5)}; close vs EMA20 {pct(f.ema20_gap)}, EMA50 "
            f"{pct(f.ema50_gap)}, EMA200 {pct(f.ema200_gap)}; RSI14 {100 * f.rsi14:.0f}; ATR14 {100 * f.atr14_pct:.1f}% "
            f"of price; 20d realised vol {100 * f.rvol_20:.2f}%/day; {pct(f.dist_52w_high)} from 52-week high; "
            f"volume z-score {f.logvol_z20:+.1f}; 20d strength vs Nifty {pct(f.rs_nifty_20)}")


def regime(f: pd.Series) -> str:
    trend = "above" if f.nifty_ema200_gap > 0 else "below"
    return (f"Nifty 50 is {pct(f.nifty_ema200_gap)} vs its 200-day EMA ({trend}), 20d Nifty return "
            f"{pct(f.nifty_ret_20)}, India VIX {100 * f.vix:.1f}")


def run(desk: Desk, state: dict) -> dict:
    sym, d, plan_id = state["symbol"], state["trade_date"], state["plan_id"]
    as_of, f = desk.as_of(d), pd.Series(state["features"])
    days = desk.cfg["agents"]["evidence_days"]
    evidence = [] if desk.ablation == "no_evidence" else desk.retriever.search(sym, as_of, QUERY[state["setup"]], days=days)
    for e in evidence:
        e.text = desk.mask(e.text, sym)
        e.title = desk.mask(e.title, sym)
    if desk.ablation == "masked":                   # hidden-name test: ids carry no doc or symbol name
        for i, e in enumerate(evidence, 1):
            e.evidence_id = f"e{i}"
    desk.note("retriever", plan_id, sym, d, "tool:search",
              {"query": QUERY[state["setup"]], "n": len(evidence), "ids": [e.evidence_id for e in evidence]})

    ev_lines = "\n".join(f"{e.evidence_id} | {'' if desk.ablation == 'masked' else e.published_at[:16]} | {e.title} | {e.text}"
                         for e in evidence) or "(no records in the look-back window)"
    summary = desk.ask("retriever", EvidenceSummary, plan_id, sym, d, company=desk.company(sym),
                       symbol=desk.ticker(sym), as_of=desk.date_label(d) + " 08:30", evidence=ev_lines)
    cites = [c for p in summary.key_points for c in p.citations]
    check = check_citations(cites, evidence)

    # catalysts inside the longest possible hold (10 trading days)
    pos = desk.days.searchsorted(pd.Timestamp(d))
    horizon_end = desk.days[min(pos + 9, len(desk.days) - 1)]
    cats = desk.catalysts.between(sym, as_of, d, horizon_end)
    cats = [{**c, "title": desk.mask(str(c["title"]), sym)} for c in cats]
    cat_lines = "; ".join(f"{c['date'].date() if desk.ablation != 'masked' else 'D+' + str(desk.days.searchsorted(c['date']) - pos)} "
                          f"{c['title']}" for c in cats) or "none known"

    memory = ""
    if desk.ablation != "no_memory":
        buckets = {EVENT_TO_BUCKET.get(summary.event_type, ""), "results" if any(c["kind"] == "results" for c in cats) else ""}
        stats = [desk.memory.similar(sym, b, d) for b in sorted(buckets - {""})]
        memory = "; ".join(f"past '{s['bucket']}' events: this stock n={s['this_stock'].get('n', 0)} mean 5d abnormal "
                           f"{s['this_stock'].get('mean_car5_pct', 'n/a')}% (positive {s['this_stock'].get('share_positive', 'n/a')}), "
                           f"all stocks n={s['all_stocks'].get('n', 0)} mean {s['all_stocks'].get('mean_car5_pct', 'n/a')}%"
                           for s in stats) or "no similar past events"

    base = ""
    if (sym, pd.Timestamp(d)) in desk.base.index:
        b = desk.base.loc[(sym, pd.Timestamp(d))]
        base = f"Quant model (TFT, price-only) 5-day P(up) = {float(b['p_up']):.2f}. "

    context = "\n".join([
        f"Setup detected by code: {state['setup']}. Sector: {desk.sectors.get(sym, '?')}.",
        f"Technical snapshot (previous close): {technical(f)}.",
        f"Market regime: {regime(f)}.",
        f"{base}Upcoming catalysts within 10 trading days: {cat_lines}.",
        f"Event memory: {memory or 'not used'}.",
        f"Evidence summary (sentiment {summary.sentiment:+.2f}, type {summary.event_type}): {summary.summary}",
        "Evidence records:", ev_lines,
    ])
    return {"evidence": [e.model_dump() for e in evidence], "evidence_summary": summary.model_dump(),
            "context": context, "catalysts": [{**c, "date": str(c["date"].date())} for c in cats],
            "citation_check_retriever": check}
