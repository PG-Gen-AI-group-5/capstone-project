"""Offline tests for the agent layer: point-in-time readers, setups, retrieval checks, Critic rules, graph routing."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents import critic, exit_monitor
from src.agents import retriever as retriever_agent
from src.agents.desk import Desk, mask_pattern
from src.catalysts.calendar import Catalysts, fno_expiries
from src.contracts import Citation, CriticReview, Evidence, EvidenceSummary, ExitDecision
from src.features import setups
from src.llm.client import render
from src.memory.events import EventMemory, bucket
from src.retrieval.search import Retriever, check_citations, evidence_after
from src.store.pit import PITStore, as_of_for

IST = "Asia/Kolkata"


def ann(doc_id, symbol, ts, category="Press Release", important=True, summary="Company wins order"):
    return {"doc_id": doc_id, "symbol": symbol, "category": category, "summary": summary,
            "published_at": pd.Timestamp(ts, tz=IST), "is_important": important}


# ---------------------------------------------------------------- point-in-time (tasks 6.6, 6.7)
def test_announcements_never_return_records_after_as_of(cfg):
    a = pd.DataFrame([ann("old", "AAA", "2025-07-14 18:00"), ann("same_morning", "AAA", "2025-07-15 08:00"),
                      ann("planted_future", "AAA", "2025-07-15 08:30"), ann("later", "AAA", "2025-07-16 10:00")])
    store = PITStore(cfg, frames={"announcements": a})
    got = set(store.announcements(as_of_for("2025-07-15"), "AAA")["doc_id"])
    assert got == {"old", "same_morning"}


def test_board_meetings_use_intimation_time_not_meeting_date(cfg):
    b = pd.DataFrame({"symbol": ["AAA", "AAA"], "meeting_date": pd.to_datetime(["2025-07-20", "2025-07-22"]),
                      "announced_at": [pd.Timestamp("2025-07-10", tz=IST), pd.Timestamp("2025-07-16", tz=IST)],
                      "published_at": [pd.NaT, pd.NaT], "purpose": "Financial Results", "description": ""})
    store = PITStore(cfg, frames={"board_meetings": b})
    got = store.board_meetings(as_of_for("2025-07-15"), "AAA")
    assert list(got["meeting_date"]) == [pd.Timestamp("2025-07-20")]


def test_prices_stop_before_the_trade_date(cfg):
    p = pd.DataFrame({"symbol": "AAA", "trade_date": pd.bdate_range("2025-07-10", periods=5), "close": 1.0})
    store = PITStore(cfg, frames={"prices_adj": p})
    assert store.prices("2025-07-15", "AAA")["trade_date"].max() == pd.Timestamp("2025-07-14")


def test_event_memory_ignores_events_whose_window_has_not_closed(cfg):
    e = pd.DataFrame({"symbol": ["AAA", "AAA"], "bucket": ["results", "results"], "car_5": [0.05, -0.30],
                      "window_end": pd.to_datetime(["2025-07-01", "2025-07-15"])})
    m = EventMemory(cfg, events=e).similar("AAA", "results", "2025-07-15")
    assert m["this_stock"]["n"] == 1 and m["this_stock"]["mean_car5_pct"] == 5.0


def test_event_memory_uses_latest_events_from_an_unsorted_frame(cfg):
    # 25 own events with rising CAR; the frame arrives shuffled and must not be mutated
    own = pd.DataFrame({"symbol": "AAA", "bucket": "results", "car_5": np.arange(25) / 100,
                        "window_end": pd.date_range("2025-01-01", periods=25, freq="W").strftime("%Y-%m-%d")})
    other = pd.DataFrame({"symbol": "BBB", "bucket": "results", "car_5": [0.50, -0.10, 0.30],
                          "window_end": pd.date_range("2025-02-01", periods=3, freq="W").strftime("%Y-%m-%d")})
    events = pd.concat([own, other]).sample(frac=1, random_state=7).reset_index(drop=True)
    before = events.copy(deep=True)
    m = EventMemory(cfg, events=events).similar("AAA", "results", "2025-07-15")
    assert events.equals(before)                                             # input frame untouched
    assert m["this_stock"]["n"] == 20 and m["this_stock"]["mean_car5_pct"] == 14.5
    assert m["all_stocks"]["n"] == 28                                        # every symbol is pooled


def test_bucket_mapping():
    assert bucket("Financial Result Updates") == "results"
    assert bucket("Bagging/Receiving of orders/contracts") == "order_win"
    assert bucket("Credit Rating- Revision") == "rating"


# ---------------------------------------------------------------- setups (tasks 10.3, 10.4)
def test_setup_detection_and_levels():
    f = pd.DataFrame({"dist_52w_high": [-0.01, -0.3], "logvol_z20": [1.5, 0.0], "ret_5": [0.02, -0.01],
                      "ema200_gap": [0.1, -0.2], "ema50_gap": [0.05, -0.1], "ema20_50": [0.02, -0.01],
                      "ema20_gap": [0.01, -0.05], "rsi14": [0.6, 0.25], "rs_nifty_20": [0.0, -0.05],
                      "bb_pctb": [0.9, 0.01]})
    got = list(setups.detect(f))
    assert got[0] == "breakout" and pd.isna(got[1])                    # second: oversold but in a downtrend
    stop, target = setups.levels(0.02, "normal", "normal")
    assert np.isclose(stop, 0.03) and np.isclose(target, 0.06)
    assert setups.levels(0.001, "tight")[0] == 0.01                  # floor at 1%
    assert setups.levels(0.10, "wide")[0] == 0.08                    # cap at 8%


def test_stop_target_combos_cover_all_pairs():
    pairs = setups.combos(0.02)
    assert len(pairs) == 9
    assert {(p["stop_option"], p["target_option"]) for p in pairs} == {
        (s, t) for s in setups.STOP_ATR for t in setups.TARGET_ATR}
    normal = next(p for p in pairs if p["stop_option"] == "normal" and p["target_option"] == "normal")
    assert (normal["stop_pct"], normal["target_pct"], normal["reward_risk"]) == (0.03, 0.06, 2.0)
    assert all(p["reward_risk"] == round(p["target_pct"] / p["stop_pct"], 2) for p in pairs)


# ---------------------------------------------------------------- retrieval checks (task 8.5)
EV = [Evidence(evidence_id="e1", symbol="AAA", kind="announcement", published_at="2025-07-14T18:00:00+05:30",
               title="Press Release", text="AAA Ltd has bagged an order worth Rs 500 crore.")]


def test_citation_checker_flags_fake_quotes():
    ok = Citation(evidence_id="e1", quote="bagged an order worth Rs 500 crore")
    fake = Citation(evidence_id="e1", quote="order worth Rs 900 crore")
    unknown = Citation(evidence_id="bull_case", quote="strong momentum")
    r = check_citations([ok, fake, unknown], EV)
    assert r["valid"] == 1 and len(r["bad"]) == 2


def test_evidence_after_as_of_is_detected():
    assert evidence_after(EV, as_of_for("2025-07-15")) == []
    assert evidence_after(EV, pd.Timestamp("2025-07-14 17:00", tz=IST)) == ["e1"]


# ---------------------------------------------------------------- Critic rules (task 12.7)
DAYS = pd.bdate_range("2025-07-01", periods=30)


def plan(**kw):
    p = {"take_trade": True, "trade_date": "2025-07-15", "holding_days": 5, "reward_risk": 2.0, "confidence": 0.6,
         "rationale": "Momentum setup.", "citations": []}
    return {**p, **kw}


def flags(p, evidence=(), catalysts=()):
    return critic.rule_checks(p, [e.model_dump() for e in evidence], list(catalysts), as_of_for(p["trade_date"]),
                              DAYS, min_rr=1.5, conf_cap=0.75)


def test_clean_plan_has_no_flags():
    assert flags(plan()) == []


def test_planted_future_document_is_lookahead():
    future = Evidence(evidence_id="f1", symbol="AAA", kind="announcement", published_at="2025-07-15T09:00:00+05:30",
                      title="Press Release", text="Results beat estimates")
    assert "LOOKAHEAD" in flags(plan(), evidence=[future])


def test_fake_citation_low_rr_overconfidence_catalyst():
    p = plan(citations=[{"evidence_id": "e1", "quote": "order worth Rs 900 crore"}], reward_risk=1.2, confidence=0.9)
    cat = [{"date": "2025-07-17", "kind": "results", "title": "Board meeting: Financial Results"}]
    assert set(flags(p, EV, cat)) == {"FAKE_CITATION", "LOW_RR", "OVERCONFIDENT", "CATALYST_IN_HOLD"}


def test_catalyst_after_the_hold_is_not_flagged():
    cat = [{"date": "2025-07-25", "kind": "results", "title": "results"}]
    assert flags(plan(holding_days=3), catalysts=cat) == []


def test_evidence_based_rationale_without_citation():
    assert flags(plan(rationale="The order announcement should lift the stock."), EV) == ["NO_CITATION"]


def test_no_citation_only_when_the_rationale_claims_evidence():
    assert "NO_CITATION" not in flags(plan(rationale="Momentum setup."), EV)
    assert "NO_CITATION" not in flags(plan(rationale="The order book improved."), EV)
    assert "NO_CITATION" in flags(plan(rationale="See e1 for the order."), EV)
    assert "NO_CITATION" in flags(plan(rationale="The board meeting is a risk."), EV)
    assert "NO_CITATION" in flags(plan(rationale="A press release confirmed it."), EV)
    cited = plan(rationale="The order announcement should lift the stock.",
                 citations=[{"evidence_id": "e1", "quote": "bagged an order worth Rs 500 crore"}])
    assert "NO_CITATION" not in flags(cited, EV)


def test_no_trade_skips_trade_rules():
    assert flags(plan(take_trade=False, reward_risk=0.5, confidence=0.99)) == []


def test_low_confidence_flagged_at_or_below_half():
    assert "LOW_CONFIDENCE" in flags(plan(confidence=0.50))
    assert "LOW_CONFIDENCE" not in flags(plan(confidence=0.51))


# ---------------------------------------------------------------- catalysts (task 7.2)
def test_fno_expiry_thursday_then_tuesday():
    days = pd.bdate_range("2025-07-01", "2025-10-31")
    e = fno_expiries(days)
    assert pd.Timestamp("2025-07-31") in e            # last Thursday of July 2025
    assert pd.Timestamp("2025-09-30") in e            # last Tuesday of September 2025


def test_fno_expiry_skips_months_after_the_last_trading_day():
    days = pd.bdate_range("2025-06-02", "2025-07-15")
    e = fno_expiries(days)
    assert pd.Timestamp("2025-06-26") in e
    assert all(d.month != 7 or d.year != 2025 for d in e)     # July's expiry is still in the future


def test_retriever_never_returns_an_announcement_after_as_of(cfg):
    a = pd.DataFrame([ann("old", "AAA", "2025-07-14 18:00", summary="AAA wins a large order"),
                      ann("planted_future", "AAA", "2025-07-15 09:00", summary="AAA wins a large order")])
    store = PITStore(cfg, frames={"announcements": a})
    r = Retriever(cfg, store, client=None)            # no vector file: BM25 + recency still works
    got = [e.evidence_id for e in r.search("AAA", as_of_for("2025-07-15"), "order win", days=60)]
    assert "old" in got and "planted_future" not in got


def test_catalyst_board_meeting_intimated_after_as_of_is_not_returned(cfg):
    b = pd.DataFrame({"symbol": ["AAA", "AAA"], "meeting_date": pd.to_datetime(["2025-07-20", "2025-07-22"]),
                      "announced_at": [pd.Timestamp("2025-07-10", tz=IST), pd.Timestamp("2025-07-16", tz=IST)],
                      "published_at": [pd.NaT, pd.NaT], "purpose": "Financial Results", "description": ""})
    p = pd.DataFrame({"symbol": "AAA", "trade_date": pd.bdate_range("2025-07-01", periods=10), "close": 1.0})
    store = PITStore(cfg, frames={"board_meetings": b, "prices_adj": p})
    got = Catalysts(cfg, store).stock("AAA", as_of_for("2025-07-15"), "2025-07-15", "2025-07-31")
    assert [c["date"] for c in got] == [pd.Timestamp("2025-07-20")]


# ---------------------------------------------------------------- graph routing (task 13.3)
def test_critic_revise_loop_then_accept(monkeypatch):
    from src.agents import analysts, forecaster, retriever
    from src.graph import build

    calls = {"forecaster": 0, "critic": 0}
    monkeypatch.setattr(retriever, "run", lambda d, s: {"evidence": [], "context": "", "catalysts": []})
    monkeypatch.setattr(analysts, "bull_open", lambda d, s: {"bull": {"x": 1}})
    monkeypatch.setattr(analysts, "bear_open", lambda d, s: {"bear": {"x": 2}})
    monkeypatch.setattr(analysts, "rebuttals", lambda d, s: {"debate": [1, 2, 3, 4]})

    def fake_forecaster(d, s):
        calls["forecaster"] += 1
        return {"plan": {"take_trade": True}}

    def fake_critic(d, s):
        calls["critic"] += 1
        if calls["critic"] < 3:
            return {"verdict": {"verdict": "revise"}, "revisions": s.get("revisions", 0) + 1}
        return {"verdict": {"verdict": "accept"}}

    monkeypatch.setattr(forecaster, "run", fake_forecaster)
    monkeypatch.setattr(critic, "run", fake_critic)
    out = build.stock_graph(desk=None).invoke({"plan_id": "p", "symbol": "AAA", "trade_date": "2025-07-15",
                                               "revisions": 0})
    assert calls == {"forecaster": 3, "critic": 3}
    assert out["verdict"]["verdict"] == "accept" and out["revisions"] == 2


def test_reject_path_ends_the_graph(monkeypatch):
    from src.agents import analysts, forecaster, retriever
    from src.graph import build

    monkeypatch.setattr(retriever, "run", lambda d, s: {})
    monkeypatch.setattr(analysts, "bull_open", lambda d, s: {})
    monkeypatch.setattr(analysts, "bear_open", lambda d, s: {})
    monkeypatch.setattr(analysts, "rebuttals", lambda d, s: {})
    monkeypatch.setattr(forecaster, "run", lambda d, s: {"plan": {}})
    monkeypatch.setattr(critic, "run", lambda d, s: {"verdict": {"verdict": "reject"}})
    out = build.stock_graph(desk=None).invoke({"plan_id": "p"})
    assert out["verdict"]["verdict"] == "reject"


# ---------------------------------------------------------------- hidden-name ablation (task 18.6)
class _FakeDesk:
    """The attributes and methods retriever/critic/exit_monitor use, with canned LLM answers."""
    ablation = "masked"
    version = "v1"
    run_id = "masked_test"
    days = pd.bdate_range("2025-07-01", "2025-08-01")

    def __init__(self):
        self.names = {"INFY": "Infosys Ltd."}
        self.aliases = {}
        self.old_symbols = {}
        self.sectors = {"INFY": "Information Technology"}
        self.base = pd.DataFrame(columns=["p_up", "vol_forecast"])
        self.cfg = {"agents": {"evidence_days": 60, "min_reward_risk": 1.5, "max_revisions": 2,
                               "overconfidence_cap": 0.75}}
        self.prompts = []
        self.answers = {
            "retriever": EvidenceSummary(summary="Company X has an order win.", event_type="order_win",
                                         sentiment=0.5),
            "critic": CriticReview(verdict="accept", reasons=["supported by the records"]),
            "exit_monitor": ExitDecision(action="hold", reason="no new material news"),
        }
        self.retriever = self
        self.memory = self
        self.catalysts = self
        self.store = self

    def search(self, symbol, as_of, query, k=8, days=60):
        return [Evidence(evidence_id=f"DOC-{symbol}-0001", symbol=symbol, kind="announcement",
                         published_at="2025-07-14T18:00:00+05:30", title="Press Release Infosys",
                         text="Infosys Ltd. announced a large order.")]

    def similar(self, symbol, bucket_name, trade_date):
        return {"bucket": bucket_name, "this_stock": {"n": 0}, "all_stocks": {"n": 0}}

    def between(self, symbol, as_of, start, end):
        return [{"date": pd.Timestamp("2025-07-20"), "kind": "results",
                 "title": "Board meeting: Infosys Ltd. results"}]

    def announcements(self, as_of, symbol=None, days=15, important_only=False):
        frame = pd.DataFrame([{"doc_id": "doc1", "published_at": pd.Timestamp("2025-07-15 18:00", tz=IST),
                               "category": "Press Release", "summary": "Infosys Ltd. announced a new order."}])
        return frame[frame["published_at"] < pd.Timestamp(as_of)]

    def ask(self, agent, schema, plan_id, symbol, trade_date, /, **values):
        self.prompts.append(render(agent, self.version, **values))
        return self.answers[agent]

    def note(self, *args, **kwargs):
        return None

    def mask(self, text, symbol):
        return Desk.mask(self, text, symbol)

    def company(self, symbol):
        return Desk.company(self, symbol)

    def ticker(self, symbol):
        return Desk.ticker(self, symbol)

    def date_label(self, trade_date):
        return Desk.date_label(self, trade_date)

    def as_of(self, trade_date):
        return as_of_for(trade_date)


def test_masked_desk_prompts_hide_name_symbol_and_dates():
    desk = _FakeDesk()
    state = {"symbol": "INFY", "trade_date": "2025-07-15", "plan_id": "2025-07-15-INFY", "setup": "breakout",
             "features": {"ret_20": 0.05, "ret_5": 0.01, "ema20_gap": 0.01, "ema50_gap": 0.02, "ema200_gap": 0.10,
                          "rsi14": 0.55, "atr14_pct": 0.02, "rvol_20": 0.015, "dist_52w_high": -0.05,
                          "logvol_z20": 0.5, "rs_nifty_20": 0.02, "nifty_ema200_gap": 0.03, "nifty_ret_20": 0.01,
                          "vix": 0.15}}
    out = retriever_agent.run(desk, state)
    p = {**plan(rationale="Momentum setup."), "plan_id": "2025-07-15-INFY", "symbol": "INFY",
         "as_of": "2025-07-15T08:30:00+05:30"}
    critic.run(desk, {**state, **out, "plan": p, "revisions": 0, "bull": None, "bear": None})
    trade = {**p, "stop_pct": 0.03, "target_pct": 0.06, "holding_days": 3}
    exit_monitor.run(desk, trade)

    assert len(desk.prompts) == 3
    iso_date = re.compile(r"20\d\d-\d\d-\d\d")
    for prompt in desk.prompts:
        assert "INFY" not in prompt and "Infosys" not in prompt
        assert not iso_date.search(prompt)
    assert "e1 |" in desk.prompts[-1] and "doc1" not in desk.prompts[-1]


def test_masked_desk_masks_every_name_variant():
    desk = _FakeDesk()
    desk.names["RELIANCE"] = "Reliance Industries Ltd."
    texts = ["RELIANCE INDUSTRIES LIMITED has informed the Exchange about an order.",
             "Reliance Industries Ltd board approved the results.",
             "Reliance's results beat estimates."]
    got = [desk.mask(t, "RELIANCE") for t in texts]
    assert got == ["Company X has informed the Exchange about an order.",
                   "Company X board approved the results.",
                   "Company X's results beat estimates."]


def test_masked_desk_keeps_a_generic_first_word():
    desk = _FakeDesk()
    desk.names["SBIN"] = "State Bank of India"
    assert desk.mask("State Bank of India gained; the state of the market is calm", "SBIN") == \
        "Company X gained; the state of the market is calm"


UNIVERSE = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "manual" / "universe.csv",
                       keep_default_na=False, dtype=str).set_index("symbol")


def real_mask(symbol: str, text: str) -> str:
    row = UNIVERSE.loc[symbol]
    pat = mask_pattern(row["company_name"], symbol, row["aliases"], row["old_symbols"])
    return pat.sub("Company X", text)


def test_mask_uses_csv_aliases_and_old_symbols():
    assert real_mask("RELIANCE", "RIL reported results") == "Company X reported results"
    assert real_mask("SBIN", "SBI reported results") == "Company X reported results"
    assert real_mask("LT", "L&T and L&amp;T and Larsen and Toubro") == \
        "Company X and Company X and Company X"
    assert real_mask("BHARTIARTL", "Airtel reported results") == "Company X reported results"


def test_mask_keeps_generic_words_and_bare_common_word_symbols():
    assert real_mask("IDEA", "a good idea") == "a good idea"                 # lower case: not the symbol
    assert real_mask("IDEA", "IDEA reported results") == "Company X reported results"
    assert real_mask("TATASTEEL", "Tata Steel rises; Tata reported; steel prices are flat") == \
        "Company X rises; Company X reported; steel prices are flat"


# ---------------------------------------------------------------- Critic verdict on the last round
def critic_state(**kw) -> dict:
    p = {**plan(), "plan_id": "2025-07-15-INFY", "symbol": "INFY"}
    return {"symbol": "INFY", "trade_date": "2025-07-15", "plan_id": "2025-07-15-INFY",
            "evidence": [], "catalysts": [], "plan": p, "revisions": 0, "bull": None, "bear": None, **kw}


def test_last_round_revise_becomes_reject():
    desk = _FakeDesk()
    desk.answers["critic"] = CriticReview(verdict="revise", reasons=["confidence above the evidence"],
                                          instructions="lower confidence to 0.55")
    out = critic.run(desk, critic_state(revisions=2))          # max_revisions is 2
    assert out["verdict"]["verdict"] == "reject"
    assert "revisions" not in out                              # the graph never loops again


def test_last_round_non_sticky_flag_with_accept_is_accepted():
    desk = _FakeDesk()                                         # canned critic answer: accept
    out = critic.run(desk, critic_state(revisions=2, plan={**critic_state()["plan"], "confidence": 0.9}))
    assert out["verdict"]["verdict"] == "accept"
    assert out["verdict"]["rule_flags"] == ["OVERCONFIDENT"]


def test_low_confidence_accept_becomes_revise_earlier():
    desk = _FakeDesk()
    out = critic.run(desk, critic_state(plan={**critic_state()["plan"], "confidence": 0.50}))
    assert out["verdict"]["verdict"] == "revise" and out["revisions"] == 1


def test_low_confidence_rejects_on_the_last_round():
    desk = _FakeDesk()                                         # canned critic answer: accept
    out = critic.run(desk, critic_state(revisions=2, plan={**critic_state()["plan"], "confidence": 0.50}))
    assert out["verdict"]["verdict"] == "reject"
    assert out["verdict"]["rule_flags"] == ["LOW_CONFIDENCE"]


def test_critic_prompt_carries_the_previous_verdict(monkeypatch):
    desk = _FakeDesk()
    seen = []

    def fake_ask(agent, schema, plan_id, symbol, trade_date, /, **values):
        seen.append(values)
        return CriticReview(verdict="accept")

    monkeypatch.setattr(desk, "ask", fake_ask)
    critic.run(desk, critic_state(revisions=1, verdict={
        "verdict": "revise", "rule_flags": [], "reasons": ["confidence above the evidence"],
        "instructions": "lower confidence to 0.55"}))
    assert "confidence above the evidence" in seen[-1]["previous"]
    assert "lower confidence to 0.55" in seen[-1]["previous"]

    critic.run(desk, critic_state(revisions=0))
    assert seen[-1]["previous"] == "none"

