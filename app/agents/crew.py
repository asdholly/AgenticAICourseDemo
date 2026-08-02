"""Crew assembly and kickoff API."""

from __future__ import annotations

from crewai import Crew, Process

from app.agents.fundamental import create_fundamental_agent, create_fundamental_task
from app.agents.orchestrator import create_orchestrator_agent, create_synthesis_task
from app.agents.technical import create_technical_agent, create_technical_task
from app.config import ConfigError, get_llm, load_openrouter_env
from app.tools.common import TickerError, clear_caches, extract_ticker, normalize_ticker


class StockPickerError(Exception):
    """User-facing orchestration error."""


def build_crew() -> Crew:
    # Ensure every crew run uses the key from repo-root .env.
    load_openrouter_env(override=True)
    llm = get_llm()
    fundamental_agent = create_fundamental_agent(llm)
    technical_agent = create_technical_agent(llm)
    orchestrator_agent = create_orchestrator_agent(llm)

    fundamental_task = create_fundamental_task(fundamental_agent)
    technical_task = create_technical_task(technical_agent)
    synthesis_task = create_synthesis_task(
        orchestrator_agent,
        context_tasks=[fundamental_task, technical_task],
    )

    return Crew(
        agents=[fundamental_agent, technical_agent, orchestrator_agent],
        tasks=[fundamental_task, technical_task, synthesis_task],
        process=Process.sequential,
        verbose=True,
    )


def run_stock_crew(user_message: str) -> str:
    """Run the stock-picker crew for a user chat message and return markdown."""
    message = (user_message or "").strip()
    if not message:
        raise StockPickerError("Please enter a message, for example: Analyze AAPL")

    ticker = extract_ticker(message)
    if not ticker:
        raise StockPickerError(
            "I could not find a ticker in your message. "
            "Try something like: **Analyze AAPL** or **Analyze NVDA**."
        )

    try:
        ticker = normalize_ticker(ticker)
    except TickerError as exc:
        raise StockPickerError(str(exc)) from exc

    clear_caches()

    try:
        crew = build_crew()
        result = crew.kickoff(
            inputs={
                "user_message": message,
                "ticker": ticker,
            }
        )
    except ConfigError:
        raise
    except TickerError as exc:
        raise StockPickerError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        err = str(exc).lower()
        if "401" in err or "user not found" in err or (
            "api" in err and ("key" in err or "auth" in err)
        ):
            raise StockPickerError(
                "OpenRouter authentication failed (401). "
                "Set a real `OPENROUTER_API_KEY` in repo-root `.env` (local) or "
                "Streamlit secrets / Community Cloud TOML — not the placeholder "
                "`sk-or-v1-your-key-here`. Then restart the app."
            ) from exc
        if "rate" in err or "429" in err:
            raise StockPickerError(
                "OpenRouter rate limit hit. Wait a moment and try again."
            ) from exc
        raise StockPickerError(
            f"Analysis failed for {ticker}: {exc}"
        ) from exc

    text = str(result).strip() if result is not None else ""
    if not text:
        raise StockPickerError(
            f"The agents returned an empty result for {ticker}. Please try again."
        )
    return text
