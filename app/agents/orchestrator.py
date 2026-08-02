"""Orchestrator agent and synthesis task."""

from __future__ import annotations

from crewai import Agent, Task


def create_orchestrator_agent(llm) -> Agent:
    return Agent(
        role="Stock Picker Orchestrator",
        goal=(
            "Synthesize fundamental and technical analyses of {ticker} into a clear "
            "Buy / Hold / Avoid recommendation with transparent rationale and risks."
        ),
        backstory=(
            "You are the lead stock-picker manager. You do not invent market data. "
            "You weigh both specialist reports, call out disagreements, and produce a "
            "balanced final recommendation suitable for a chat UI. Always remind the "
            "reader this is educational analysis, not financial advice."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )


def create_synthesis_task(
    agent: Agent,
    *,
    context_tasks: list[Task],
) -> Task:
    return Task(
        description=(
            "User request: {user_message}\n"
            "Ticker under review: {ticker}\n\n"
            "Using the Fundamental Analyst and Technical Analyst reports as context, "
            "produce a final recommendation for {ticker}.\n"
            "Include:\n"
            "- recommendation: Buy | Hold | Avoid\n"
            "- overall bias: bullish | bearish | neutral\n"
            "- confidence: 0.0 to 1.0\n"
            "- fundamental_summary\n"
            "- technical_summary\n"
            "- combined_rationale\n"
            "- key_points (merged, concise)\n"
            "- risks (merged, concise)\n"
            "- suggested horizon: short | medium | long\n\n"
            "Format the answer in clear markdown for a chat user. "
            "If the two analysts disagree, explain the conflict and prefer Hold unless "
            "one side is clearly stronger with higher confidence."
        ),
        expected_output=(
            "A markdown final recommendation for {ticker} with Buy/Hold/Avoid, "
            "summaries of both analyses, combined rationale, key points, and risks."
        ),
        agent=agent,
        context=context_tasks,
    )
