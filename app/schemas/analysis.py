"""Pydantic models for analyst and orchestrator outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Bias = Literal["bullish", "bearish", "neutral"]
Horizon = Literal["short", "medium", "long"]
Recommendation = Literal["Buy", "Hold", "Avoid"]


class AnalystReport(BaseModel):
    """Shared structured output for fundamental and technical analysts."""

    ticker: str
    bias: Bias
    score: float = Field(ge=0.0, le=1.0, description="0=very bearish, 1=very bullish")
    confidence: float = Field(ge=0.0, le=1.0)
    key_points: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    horizon: Horizon = "medium"
    narrative: str = ""


class FinalRecommendation(BaseModel):
    """Orchestrator synthesis of both analyst reports."""

    ticker: str
    recommendation: Recommendation
    bias: Bias
    confidence: float = Field(ge=0.0, le=1.0)
    fundamental_summary: str
    technical_summary: str
    combined_rationale: str
    key_points: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    horizon: Horizon = "medium"
