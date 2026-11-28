"""Offline tests for the LLM client: cache, budget cap and spend accounting. No network calls."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, create_model

from src.llm.client import LLM, BudgetExceeded


class Out(BaseModel):
    answer: str


class FakeModels:
    def __init__(self, text: str = '{"answer": "ok"}', usage=None, delay: float = 0.0):
        self.text, self.usage, self.delay = text, usage, delay
        self.calls = 0
        self.lock = threading.Lock()

    def generate_content(self, model, contents, config):
        with self.lock:
            self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        in_tok, out_tok = self.usage(contents) if self.usage else (100, 50)
        return SimpleNamespace(text=self.text, usage_metadata=SimpleNamespace(
            prompt_token_count=in_tok, candidates_token_count=out_tok, thoughts_token_count=0))


def fake_llm(cfg, text='{"answer": "ok"}', usage=None, delay=0.0, model=None):
    llm = LLM(cfg, model_override=model)
    models = FakeModels(text, usage, delay)
    llm._client = SimpleNamespace(models=models)
    return llm, models


def test_model_override_routes_every_agent_to_the_override_model(cfg):
    llm, _ = fake_llm(cfg, model="gemini-3.7-flash")
    agents = [*cfg["llm"]["models"], "planner", "critic", "exit_monitor"]
    assert {llm.model_for(a) for a in agents} == {"gemini-3.7-flash"}
    _, meta = llm.ask("critic", "a prompt", Out)
    assert meta["model"] == "gemini-3.7-flash"
    assert LLM(cfg).model_for("forecaster") == "gemini-2.5-flash"       # no override: config map


def test_cache_hit_costs_nothing(cfg):
    llm, models = fake_llm(cfg)
    first, meta = llm.ask("retriever", "a prompt", Out)
    assert first.answer == "ok" and meta["cached"] is False
    spent = llm.spent_usd()
    assert spent > 0
    second, meta2 = llm.ask("retriever", "a prompt", Out)
    assert second.answer == "ok" and meta2["cached"] is True
    assert models.calls == 1 and llm.spent_usd() == spent


def test_offline_miss_raises_lookup_error(cfg):
    with pytest.raises(LookupError):
        LLM(cfg, offline=True).ask("retriever", "never cached", Out)


def test_budget_exceeded_once_spent_reaches_the_budget(cfg):
    llm, _ = fake_llm(cfg)
    llm.ask("retriever", "a prompt", Out)
    llm.budget_usd = llm.spent_usd()
    with pytest.raises(BudgetExceeded):
        llm.ask("retriever", "another prompt", Out)


def test_missing_model_price_raises_before_the_call(cfg):
    llm, models = fake_llm(cfg)
    with pytest.raises(ValueError, match="no price for model"):
        llm.ask("retriever", "a prompt", Out, model="not-a-model")
    assert models.calls == 0


def test_failed_validation_attempts_are_counted_in_spend(cfg):
    llm, models = fake_llm(cfg, text="this is not json")
    with pytest.raises(RuntimeError):
        llm.ask("retriever", "a prompt", Out)
    rows = llm.db.execute("SELECT cached, cost_usd FROM calls ORDER BY ts").fetchall()
    assert models.calls == llm.s["max_retries"] == len(rows)
    assert all(cached == 0 and cost > 0 for cached, cost in rows)
    assert llm.spent_usd() == pytest.approx(sum(cost for _, cost in rows))


def test_cached_response_that_fails_validation_falls_through(cfg):
    llm, models = fake_llm(cfg)
    llm.ask("retriever", "a prompt", Out)
    key = llm.db.execute("SELECT key FROM cache").fetchone()[0]
    llm.db.execute("UPDATE cache SET response='broken' WHERE key=?", (key,))
    llm.db.commit()
    obj, meta = llm.ask("retriever", "a prompt", Out)
    assert obj.answer == "ok" and meta["cached"] is False and models.calls == 2


def test_cache_key_includes_the_schema(cfg):
    llm, _ = fake_llm(cfg)
    One = create_model("Same", answer=(str, ...))
    Two = create_model("Same", answer=(str, ...), extra=(int, 0))
    llm.ask("retriever", "a prompt", One)
    llm.ask("retriever", "a prompt", Two)
    assert llm.db.execute("SELECT COUNT(*) FROM cache").fetchone()[0] == 2


def test_record_external_adds_spend_without_a_cache_row(cfg):
    llm, _ = fake_llm(cfg)
    llm.record_external("retrieval", 0.25)
    assert llm.spent_usd() == pytest.approx(0.25)
    assert llm.db.execute("SELECT COUNT(*) FROM cache").fetchone()[0] == 0
    assert llm.usage()["spent_usd"] == pytest.approx(0.25)


def test_concurrent_calls_stay_within_one_estimate_of_the_budget(cfg):
    prompt = "x" * 4000
    llm, models = fake_llm(cfg, usage=lambda contents: (max(1, len(contents) // 4), 1500), delay=0.01)
    estimate = llm.cost(llm.model_for("retriever"), max(1, len(prompt) // 4), 1500)
    llm.budget_usd = 2.5 * estimate
    errors = []

    def call(i):
        try:
            llm.ask("retriever", f"{i:02d}{prompt}", Out)      # distinct prompts: no shared cache hits
        except BudgetExceeded:
            errors.append(i)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert 2 <= models.calls <= 3 and errors
    assert llm.spent_usd() <= llm.budget_usd + estimate
