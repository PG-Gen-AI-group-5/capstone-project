"""LLM client (tasks 11.1–11.4): Vertex Gemini, JSON validated with pydantic, disk cache, cost log, budget cap.

Every call is keyed by (model, prompt, schema, temperature); a repeated call is answered from the cache
at zero cost, so re-runs, the dashboard and the what-if simulator do not spend money twice.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from datetime import date
from pathlib import Path
from string import Template

from pydantic import BaseModel, ValidationError

from src.config import Config

PROMPTS = Path(__file__).parent / "prompts"


class BudgetExceeded(RuntimeError):
    pass


def render(agent: str, version: str, **values) -> str:
    """Prompt file src/llm/prompts/<agent>/<version>.md with $placeholders filled in."""
    text = (PROMPTS / agent / f"{version}.md").read_text(encoding="utf-8")
    return Template(text).substitute(**values)


def training_cutoff(cfg: Config, models) -> date:
    """Latest documented knowledge cutoff of the given models (a run is scored only after it)."""
    known = cfg["llm"].get("training_cutoffs") or {}
    dates = [known[m] for m in set(models) if m in known]
    if not dates:
        raise ValueError(f"no training cutoff for models {sorted(set(models))!r}; "
                         f"add them to llm.training_cutoffs in config.yaml")
    return max(dates)


class LLM:
    def __init__(self, cfg: Config, offline: bool = False, model_override: str | None = None):
        """offline=True answers only from the cache (tests, dashboard replays).
        model_override sends every agent to that model."""
        self.cfg, self.s, self.offline = cfg, cfg["llm"], offline
        self.model_override = model_override
        self.budget_usd = self.s["budget_inr"] / self.s["usd_inr"]
        cache_dir = cfg.data_dir / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_dir / "llm.sqlite", check_same_thread=False, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, model TEXT, agent TEXT, "
                        "response TEXT, in_tok INT, out_tok INT, cost_usd REAL, latency REAL, created REAL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (ts REAL, run_id TEXT, agent TEXT, model TEXT, "
                        "cached INT, in_tok INT, out_tok INT, cost_usd REAL, latency REAL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS spent (ts REAL, run_id TEXT, agent TEXT, model TEXT, "
                        "cost_usd REAL)")
        # every successful cached call was also a spend: start the spent table from the cache of an older DB
        if not self.db.execute("SELECT COUNT(*) FROM spent").fetchone()[0]:
            self.db.execute("INSERT INTO spent SELECT created, '', agent, model, cost_usd FROM cache")
            self.db.commit()
        self.lock = threading.Lock()
        self.reserved = 0.0
        self._client = None

    # ---------------------------------------------------------------- plumbing
    @property
    def client(self):
        if self._client is None:
            from google import genai
            key = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
            if not key or not Path(key).exists():
                raise RuntimeError("Set GOOGLE_APPLICATION_CREDENTIALS in .env to the Vertex service-account key file")
            project = json.loads(Path(key).read_text())["project_id"]
            self._client = genai.Client(vertexai=True, project=project, location=self.s["location"])
        return self._client

    def model_for(self, agent: str) -> str:
        if self.model_override:
            return self.model_override
        return self.s["models"].get(agent, self.s["models"]["default"])

    def spent_usd(self) -> float:
        with self.lock:
            return self._spent_locked()

    def _spent_locked(self) -> float:
        return float(self.db.execute("SELECT COALESCE(SUM(cost_usd),0) FROM spent").fetchone()[0])

    def cost(self, model: str, in_tok: int, out_tok: int) -> float:
        prices = self.s["price_per_m_tokens_usd"]
        if model not in prices:
            raise ValueError(f"no price for model {model!r}; add it to llm.price_per_m_tokens_usd in config.yaml")
        p_in, p_out = prices[model]
        return (in_tok * p_in + out_tok * p_out) / 1e6

    def _record_spend(self, run_id, agent, model, cost):
        with self.lock:
            self.db.execute("INSERT INTO spent VALUES (?,?,?,?,?)", (time.time(), run_id, agent, model, cost))
            self.db.commit()

    def record_external(self, agent: str, cost_usd: float, run_id: str = "", model: str = "external"):
        """Add spend that has no cache row (e.g. embedding calls made by the retrieval build)."""
        self._record_spend(run_id, agent, model, float(cost_usd))

    def _log(self, run_id, agent, model, cached, in_tok, out_tok, cost, latency):
        with self.lock:
            self.db.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?)",
                            (time.time(), run_id, agent, model, int(cached), in_tok, out_tok, cost, latency))
            self.db.commit()

    # ---------------------------------------------------------------- the call
    def ask(self, agent: str, prompt: str, schema: type[BaseModel], run_id: str = "",
            model: str | None = None) -> tuple[BaseModel, dict]:
        """Return (validated object, meta). meta: model, cached, in_tok, out_tok, cost_usd, latency."""
        model = model or self.model_for(agent)
        key = hashlib.sha256(json.dumps([model, prompt, schema.__name__, self.s["temperature"],
                                         json.dumps(schema.model_json_schema(), sort_keys=True)]).encode()).hexdigest()
        with self.lock:
            row = self.db.execute("SELECT response, in_tok, out_tok FROM cache WHERE key=?", (key,)).fetchone()
        if row:
            try:
                cached_obj = schema.model_validate_json(row[0])
            except (ValidationError, ValueError):
                cached_obj = None                     # stale cache entry: fall through to a fresh call
            if cached_obj is not None:
                self._log(run_id, agent, model, True, row[1], row[2], 0.0, 0.0)
                return cached_obj, {"model": model, "cached": True, "in_tok": row[1],
                                    "out_tok": row[2], "cost_usd": 0.0, "latency": 0.0}
        if self.offline:
            raise LookupError(f"{agent}: no cached response and the client is offline")
        if model not in self.s["price_per_m_tokens_usd"]:
            raise ValueError(f"no price for model {model!r}; add it to llm.price_per_m_tokens_usd in config.yaml")
        estimate = self.cost(model, max(1, len(prompt) // 4), 1500)
        with self.lock:
            if self._spent_locked() + self.reserved + estimate > self.budget_usd:
                raise BudgetExceeded(f"LLM budget of Rs {self.s['budget_inr']} reached")
            self.reserved += estimate

        from google.genai import types
        conf = types.GenerateContentConfig(
            temperature=self.s["temperature"], response_mime_type="application/json", response_schema=schema,
            thinking_config=types.ThinkingConfig(thinking_budget=0))
        last_err = None
        try:
            for attempt in range(self.s["max_retries"]):
                t0 = time.time()
                try:
                    r = self.client.models.generate_content(model=model, contents=prompt, config=conf)
                except Exception as e:  # noqa: BLE001  network, quota: back off and retry
                    last_err = e
                    time.sleep(2 ** attempt * 3)
                    continue
                latency = time.time() - t0
                u = getattr(r, "usage_metadata", None)
                in_tok = int(u.prompt_token_count or 0) if u else max(1, len(prompt) // 4)
                out_tok = (int(u.candidates_token_count or 0) + int(u.thoughts_token_count or 0)) if u else 0
                cost = self.cost(model, in_tok, out_tok)
                try:
                    obj = schema.model_validate_json(r.text)
                except (ValidationError, ValueError) as e:      # bad JSON: retry, but the tokens were spent
                    last_err = e
                    self._log(run_id, agent, model, False, in_tok, out_tok, cost, latency)
                    self._record_spend(run_id, agent, model, cost)
                    continue
                with self.lock:
                    self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?,?,?,?)",
                                    (key, model, agent, obj.model_dump_json(), in_tok, out_tok, cost, latency, time.time()))
                    self.db.commit()
                self._log(run_id, agent, model, False, in_tok, out_tok, cost, latency)
                self._record_spend(run_id, agent, model, cost)
                return obj, {"model": model, "cached": False, "in_tok": in_tok, "out_tok": out_tok,
                             "cost_usd": cost, "latency": round(latency, 2)}
        finally:
            with self.lock:
                self.reserved -= estimate
        raise RuntimeError(f"{agent}: LLM call failed after {self.s['max_retries']} attempts: {last_err}")

    def usage(self) -> dict:
        with self.lock:
            rows = self.db.execute("SELECT agent, model, COUNT(*), SUM(in_tok), SUM(out_tok), SUM(cost_usd) "
                                   "FROM cache GROUP BY agent, model").fetchall()
            spent = self._spent_locked()
        return {"spent_usd": round(spent, 4), "spent_inr": round(spent * self.s["usd_inr"], 2),
                "budget_inr": self.s["budget_inr"],
                "by_agent": [dict(zip(["agent", "model", "calls", "in_tok", "out_tok", "cost_usd"], r)) for r in rows]}
