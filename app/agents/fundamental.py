"""Fundamental analyst agent and task."""

from __future__ import annotations

from crewai import Agent, Task

from app.tools.fundamental_tools import (
    get_company_info,
    get_financial_summary,
    get_key_ratios,
)


def create_fundamental_agent(llm) -> Agent:
    return Agent(
        role="Fundamental Analyst",
        goal=(
            "Assess the fundamental quality and valuation of {ticker} using only "
            "tool-provided financial data. Never invent numbers."
        ),
        backstory=(
            "You are a disciplined equity fundamental analyst. You rely exclusively on "
            "company info, key ratios, and financial summaries from your tools. "
            "You highlight strengths, weaknesses, and valuation risks clearly."
        ),
        tools=[get_company_info, get_key_ratios, get_financial_summary],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def create_fundamental_task(agent: Agent) -> Task:
    return Task(
        description=(
            "Perform a fundamental analysis of ticker {ticker}.\n"
            "1. Call get_company_info, get_key_ratios, and get_financial_summary.\n"
            "2. Interpret valuation, profitability, growth, and balance-sheet health.\n"
            "3. Produce a structured assessment with:\n"
            "   - ticker\n"
            "   - bias: bullish | bearish | neutral\n"
            "   - score: 0.0 to 1.0\n"
            "   - confidence: 0.0 to 1.0\n"
            "   - key_points: list of concise facts grounded in tool data\n"
            "   - risks: list of fundamental risks\n"
            "   - horizon: short | medium | long\n"
            "   - narrative: short paragraph\n"
            "Do not invent financial figures. If data is missing, say so and lower confidence."
        ),
        expected_output=(
            "A markdown report for {ticker} covering valuation and fundamentals, "
            "including bias, score, confidence, key points, risks, horizon, and narrative."
        ),
        agent=agent,
    )
