"""Shared helpers for yfinance tool calls."""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from typing import Any

import pandas as pd
import yfinance as yf

TICKER_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9.\-]{0,14}$")


class TickerError(ValueError):
    """Raised when a ticker symbol is missing or invalid."""


def normalize_ticker(ticker: str) -> str:
    cleaned = (ticker or "").strip().upper()
    if not cleaned or not TICKER_PATTERN.match(cleaned):
        raise TickerError(
            f"Invalid ticker '{ticker}'. Use a symbol like AAPL, MSFT, or BRK-B."
        )
    return cleaned


def extract_ticker(user_message: str) -> str | None:
    """Best-effort ticker extraction from free-form chat text."""
    if not user_message or not user_message.strip():
        return None

    text = user_message.strip()
    # Prefer explicit patterns: Analyze AAPL / ticker: MSFT / $NVDA
    patterns = [
        r"(?i)\b(?:analyze|analyse|analysis of|look at|check|review)\s+\$?([A-Za-z][A-Za-z0-9.\-]{0,14})\b",
        r"(?i)\bticker\s*[:=]\s*\$?([A-Za-z][A-Za-z0-9.\-]{0,14})\b",
        r"\$([A-Za-z][A-Za-z0-9.\-]{0,14})\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            candidate = match.group(1).upper()
            if candidate not in {"A", "AN", "THE", "FOR", "STOCK", "PLEASE"}:
                try:
                    return normalize_ticker(candidate)
                except TickerError:
                    pass

    # Fallback: single-token message that looks like a ticker
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9.\-]{0,14}", text)
    stop = {
        "ANALYZE",
        "ANALYSE",
        "ANALYSIS",
        "STOCK",
        "PLEASE",
        "WHAT",
        "ABOUT",
        "THE",
        "FOR",
        "ME",
        "CAN",
        "YOU",
        "GIVE",
        "LOOK",
        "AT",
        "CHECK",
        "REVIEW",
        "TICKER",
    }
    candidates = [t.upper() for t in tokens if t.upper() not in stop]
    if len(candidates) == 1:
        try:
            return normalize_ticker(candidates[0])
        except TickerError:
            return None
    return None


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def to_compact_json(payload: dict[str, Any]) -> str:
    return json.dumps(_json_safe(payload), separators=(",", ":"), default=str)


@lru_cache(maxsize=32)
def get_ticker(ticker: str) -> yf.Ticker:
    return yf.Ticker(normalize_ticker(ticker))


@lru_cache(maxsize=64)
def get_history(ticker: str, period: str = "6mo") -> pd.DataFrame:
    hist = get_ticker(ticker).history(period=period, auto_adjust=True)
    if hist is None or hist.empty:
        raise TickerError(f"No price history found for '{ticker}'.")
    return hist


def clear_caches() -> None:
    get_ticker.cache_clear()
    get_history.cache_clear()
