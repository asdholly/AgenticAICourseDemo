"""Streamlit chat UI for the Stock Picker Agent Orchestration."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run app/main.py` from the repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load OPENROUTER_API_KEY from .env and/or Streamlit secrets before anything else.
from app.config import ConfigError, DISCLAIMER, load_openrouter_env

load_openrouter_env(override=True)

import streamlit as st

from app.agents.crew import StockPickerError, run_stock_crew

st.set_page_config(
    page_title="Stock Picker Agents",
    page_icon="📈",
    layout="centered",
)

st.title("Stock Picker Agent Orchestration")
st.caption(
    "Ask the orchestrator to analyze a ticker. "
    "Fundamental and Technical sub-agents run via CrewAI + OpenRouter."
)
st.caption(
    "🎓 Academic proof-of-concept · closed course demo · not investment advice."
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi — I can analyze a stock ticker with fundamental and technical agents.\n\n"
                "Try: **Analyze AAPL**"
            ),
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask to analyze a ticker, e.g. Analyze NVDA")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing with Orchestrator, Fundamental, and Technical agents…"):
            try:
                result = run_stock_crew(prompt)
                reply = f"{result}\n\n{DISCLAIMER}"
            except ConfigError as exc:
                reply = f"**Configuration error:** {exc}"
            except StockPickerError as exc:
                reply = str(exc)
            except Exception as exc:  # noqa: BLE001
                reply = f"**Unexpected error:** {exc}"

        st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
