"""Objects passed between agents (task 1.6). LLM outputs are validated against these models."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """One retrievable record (announcement, news headline, catalyst) known before as_of."""
    evidence_id: str
    symbol: str
    kind: Literal["announcement", "news", "catalyst", "memory", "setup"]
    published_at: str                     # ISO, IST
    title: str
    text: str


class Citation(BaseModel):
    evidence_id: str
    quote: str = Field(description="exact substring of the evidence text")


class Claim(BaseModel):
    claim: str
    citations: list[Citation] = Field(default_factory=list)


class EvidenceSummary(BaseModel):
    """Retriever output."""
    summary: str
    event_type: str = Field(description="results | order_win | management | corporate_action | rating | "
                                        "regulatory | deal | routine | none")
    sentiment: float = Field(ge=-1, le=1, description="-1 very negative .. +1 very positive")
    key_points: list[Claim] = Field(default_factory=list)


class AnalystCase(BaseModel):
    """Bull or Bear output (opening case or rebuttal)."""
    stance: Literal["bull", "bear"]
    thesis: str
    strength: float = Field(ge=0, le=1, description="how strong this side's case is")
    claims: list[Claim] = Field(default_factory=list)
    rebuttal: str = ""


class ForecastOut(BaseModel):
    """What the Forecaster LLM decides. Prices are picked from code-made candidates, never invented."""
    direction: Literal["up", "down", "flat"]
    take_trade: bool
    confidence: float = Field(ge=0, le=1, description="probability the price is higher after the hold")
    holding_days: int = Field(ge=3, le=10)
    stop_option: Literal["tight", "normal", "wide"]
    target_option: Literal["near", "normal", "far"]
    vol_forecast: float = Field(ge=0, description="expected daily volatility over the hold, e.g. 0.018")
    rationale: str
    key_citations: list[Citation] = Field(default_factory=list)


class TradePlan(BaseModel):
    plan_id: str
    symbol: str
    as_of: str
    trade_date: str                        # entry at the 09:15 open of this day
    setup: str
    direction: Literal["up", "down", "flat"]
    take_trade: bool
    confidence: float
    holding_days: int
    stop_pct: float                        # fraction below entry
    target_pct: float                      # fraction above entry
    reward_risk: float
    ref_price: float                       # previous close (raw), for display
    vol_forecast: float
    rationale: str
    citations: list[Citation] = Field(default_factory=list)
    revision: int = 0


class CriticReview(BaseModel):
    """LLM part of the Critic."""
    verdict: Literal["accept", "revise", "reject"]
    reasons: list[str] = Field(default_factory=list)
    instructions: str = ""


class CriticVerdict(BaseModel):
    verdict: Literal["accept", "revise", "reject"]
    rule_flags: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    instructions: str = ""


class PlannerPick(BaseModel):
    symbol: str
    reason: str
    priority: int = Field(ge=1, le=5)


class PlannerOut(BaseModel):
    picks: list[PlannerPick]
    skipped_note: str = ""


class ExitDecision(BaseModel):
    action: Literal["hold", "tighten_stop", "exit"]
    reason: str
