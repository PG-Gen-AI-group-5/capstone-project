"""Shared resources for the agents: data readers, LLM, retrieval, memory, catalysts, tracing, ablation switches."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.catalysts.calendar import Catalysts
from src.config import Config
from src.llm.client import LLM, render
from src.memory.events import EventMemory
from src.retrieval.search import Retriever
from src.store.db import universe
from src.store.pit import PITStore, as_of_for
from src.tracing.writer import TraceWriter

ABLATIONS = {"full", "no_evidence", "single_analyst", "no_critic", "no_memory", "masked"}
# first words too generic to stand in for a company name on their own (the full name is still masked)
GENERIC_WORDS = {"india", "indian", "bank", "state", "power", "life"}
NAME_SUFFIX = re.compile(r"\s+(?:limited|ltd\.?)$", re.IGNORECASE)


@lru_cache(maxsize=256)
def mask_pattern(name: str, symbol: str) -> re.Pattern:
    """Case-insensitive pattern for every name a record can use for this stock, longest variant first."""
    full = (name or "").strip()
    stem = NAME_SUFFIX.sub("", full).strip()
    variants = [symbol, full, stem]
    if stem and stem != full:
        variants += [f"{stem} Limited", f"{stem} Ltd"]
    first = stem.split()[0] if stem else ""
    if len(first) >= 4 and first.lower() not in GENERIC_WORDS:
        variants.append(first)
    parts = sorted({v.rstrip(".") for v in variants if v}, key=len, reverse=True)
    if not parts:
        return re.compile(r"(?!)")                       # no name to hide: never matches
    return re.compile(r"\b(?:" + "|".join(re.escape(p) for p in parts) + r")\b", re.IGNORECASE)


@dataclass
class Desk:
    cfg: Config
    run_dir: Path
    run_id: str
    ablation: str = "full"
    offline: bool = False
    store: PITStore = field(init=False)
    llm: LLM = field(init=False)

    def __post_init__(self):
        if self.ablation not in ABLATIONS:
            raise ValueError(f"unknown ablation {self.ablation}; one of {sorted(ABLATIONS)}")
        self.store = PITStore(self.cfg)
        self.llm = LLM(self.cfg, offline=self.offline)
        client = None if self.offline else self.llm.client
        self.retriever = Retriever(self.cfg, self.store, client)
        self.memory = EventMemory(self.cfg)
        self.catalysts = Catalysts(self.cfg, self.store)
        u = universe(self.cfg)
        self.names = dict(zip(u["symbol"], u["company_name"]))
        self.sectors = dict(zip(u["symbol"], u["industry"]))
        self.version = self.cfg["agents"]["prompt_version"]
        self.trace = TraceWriter(self.run_dir, self.run_id)
        self.base = self._base_forecasts()
        self.days = self.store.trading_days()

    def _base_forecasts(self) -> pd.DataFrame:
        """TFT 5-day p_up (task 16.7b) as the quantitative input to the Forecaster, if forecasts exist."""
        frames = []
        for period in ("validation", "test"):
            p = self.cfg.derived_dir / "forecasts" / "tft" / f"{period}.parquet"
            if p.exists():
                frames.append(pd.read_parquet(p, columns=["symbol", "trade_date", "horizon_days", "p_up", "vol_forecast"]))
        if not frames:
            return pd.DataFrame(columns=["symbol", "trade_date", "p_up", "vol_forecast"])
        f = pd.concat(frames)
        f = f[f["horizon_days"] == 5].drop(columns="horizon_days")
        f["trade_date"] = pd.to_datetime(f["trade_date"])
        return f.set_index(["symbol", "trade_date"])

    # ---------------------------------------------------------------- helpers used by every agent
    def as_of(self, trade_date) -> pd.Timestamp:
        return as_of_for(trade_date, self.cfg.get("forecast_time_ist", "08:30"))

    def company(self, symbol: str) -> str:
        return "Company X" if self.ablation == "masked" else self.names.get(symbol, symbol)

    def ticker(self, symbol: str) -> str:
        return "XXXX" if self.ablation == "masked" else symbol

    def mask(self, text: str, symbol: str) -> str:
        """Hidden-name test (task 18.6): remove every name the record can use for this stock, case-insensitively."""
        if self.ablation != "masked":
            return text
        return mask_pattern(self.names.get(symbol, ""), symbol).sub("Company X", text)

    def date_label(self, trade_date) -> str:
        return "day D" if self.ablation == "masked" else str(pd.Timestamp(trade_date).date())

    def ask(self, agent: str, schema, plan_id: str, symbol: str, trade_date, /, **values):
        prompt = render(agent, self.version, **values)
        obj, meta = self.llm.ask(agent, prompt, schema, run_id=self.run_id)
        self.trace.step(plan_id=plan_id, symbol=symbol, trade_date=str(pd.Timestamp(trade_date).date()), agent=agent,
                        kind="llm", prompt=prompt, output=obj.model_dump(), meta=meta)
        return obj

    def note(self, agent: str, plan_id: str, symbol: str, trade_date, kind: str, output: dict):
        self.trace.step(plan_id=plan_id, symbol=symbol, trade_date=str(pd.Timestamp(trade_date).date()), agent=agent,
                        kind=kind, prompt=None, output=json.loads(json.dumps(output, default=str)), meta={})
