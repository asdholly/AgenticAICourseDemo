"""Technical analyst agent and task."""

from __future__ import annotations

from crewai import Agent, Task

from app.tools.technical_tools import compute_indicators, get_price_history


def create_technical_agent(llm) -> Agent:
    return Agent(
        role="Technical Analyst",
        goal=(
            "Assess the technical trend and momentum of {ticker} using only "
            "tool-provided price and indicator data. Never invent prices."
        ),
        backstory=(
            "You are a disciplined technical analyst. You use price history, moving "
            "averages, RSI, MACD, and support/resistance from your tools only. "
            "You explain trend and timing risk without hype."
        ),
        tools=[get_price_history, compute_indicators],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def create_technical_task(agent: Agent) -> Task:
    return Task(
        description=(
            "Perform a technical analysis of ticker {ticker}.\n"
            "1. Call get_price_history and compute_indicators.\n"
            "2. Interpret trend (SMA alignment), momentum (RSI/MACD), and nearby levels.\n"
            "3. Produce a structured assessment with:\n"
            "   - ticker\n"
            "   - bias: bullish | bearish | neutral\n"
            "   - score: 0.0 to 1.0\n"
            "   - confidence: 0.0 to 1.0\n"
            "   - key_points: list of concise facts grounded in tool data\n"
            "   - risks: list of technical risks\n"
            "   - horizon: short | medium | long\n"
            "   - narrative: short paragraph\n"
            "Do not invent prices or indicator values. If data is missing, say so and lower confidence."
        ),
        expected_output=(
            "A markdown report for {ticker} covering trend and momentum, "
            "including bias, score, confidence, key points, risks, horizon, and narrative."
        ),
        agent=agent,
    )
