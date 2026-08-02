"""Unit tests for yfinance tools and ticker parsing (no LLM required)."""

from __future__ import annotations

import json

import pytest

from app.tools.common import TickerError, extract_ticker, normalize_ticker
from app.tools.fundamental_tools import (
    get_company_info,
    get_financial_summary,
    get_key_ratios,
)
from app.tools.technical_tools import compute_indicators, get_price_history


def test_normalize_ticker_ok():
    assert normalize_ticker("aapl") == "AAPL"
    assert normalize_ticker("BRK-B") == "BRK-B"


def test_normalize_ticker_invalid():
    with pytest.raises(TickerError):
        normalize_ticker("")
    with pytest.raises(TickerError):
        normalize_ticker("!!!")


def test_extract_ticker():
    assert extract_ticker("Analyze AAPL") == "AAPL"
    assert extract_ticker("Please analyse $nvda for me") == "NVDA"
    assert extract_ticker("ticker: MSFT") == "MSFT"
    assert extract_ticker("Hello there") is None


@pytest.mark.integration
def test_fundamental_tools_aapl():
    info = json.loads(get_company_info.run(ticker="AAPL"))
    assert info["ticker"] == "AAPL"
    assert info.get("name")

    ratios = json.loads(get_key_ratios.run(ticker="AAPL"))
    assert ratios["ticker"] == "AAPL"

    fins = json.loads(get_financial_summary.run(ticker="AAPL"))
    assert fins["ticker"] == "AAPL"


@pytest.mark.integration
def test_technical_tools_aapl():
    hist = json.loads(get_price_history.run(ticker="AAPL", period="6mo"))
    assert hist["ticker"] == "AAPL"
    assert hist["bars"] > 0
    assert hist["last_close"] > 0

    indicators = json.loads(compute_indicators.run(ticker="AAPL"))
    assert indicators["ticker"] == "AAPL"
    assert "rsi14" in indicators
    assert "macd" in indicators
