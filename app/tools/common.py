"""Shared helpers for yfinance tool calls."""

from __future__ import annotations

import hashlib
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


# ---------------------------------------------------------------------------
# Graceful fallback for when yfinance is unavailable / rate-limited (HTTP 429).
# On cloud hosts (datacenter IPs) Yahoo frequently 429s; instead of failing the
# whole crew, tools fall back to *deterministic synthetic* data clearly tagged
# `data_source: "sample"` so the demo still runs. Mirrors the PRISM three-layer
# fallback philosophy. Values are placeholders — see the app-level DISCLAIMER.
# ---------------------------------------------------------------------------

def _seed_for(ticker: str) -> int:
    return int(hashlib.sha256(ticker.encode("utf-8")).hexdigest()[:8], 16)


def sample_history(ticker: str, period: str = "6mo") -> pd.DataFrame:
    """Deterministic synthetic OHLCV, used only when live prices are unavailable."""
    import numpy as np

    seed = _seed_for(normalize_ticker(ticker))
    rng = np.random.default_rng(seed)
    n = 260 if str(period).endswith("y") else 140
    base = 20.0 + (seed % 400)
    rets = rng.normal(0.0004, 0.015, n)
    close = base * np.cumprod(1.0 + rets)
    idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": close * (1.0 + rng.normal(0, 0.004, n)),
            "High": close * (1.0 + np.abs(rng.normal(0, 0.008, n))),
            "Low": close * (1.0 - np.abs(rng.normal(0, 0.008, n))),
            "Close": close,
            "Volume": rng.integers(1_000_000, 20_000_000, n).astype(float),
        },
        index=idx,
    )


def sample_info(ticker: str) -> dict[str, Any]:
    """Deterministic synthetic company/ratio info, used only when live info is unavailable."""
    import numpy as np

    sym = normalize_ticker(ticker)
    seed = _seed_for(sym)
    rng = np.random.default_rng(seed)
    is_hk = sym.endswith(".HK")
    price = round(20 + (seed % 400) + rng.random() * 20, 2)
    return {
        "shortName": f"{sym} (sample)",
        "sector": ["Technology", "Financials", "Healthcare", "Consumer", "Energy"][seed % 5],
        "industry": "Sample Industry",
        "country": "Hong Kong" if is_hk else "United States",
        "currency": "HKD" if is_hk else "USD",
        "exchange": "SAMPLE",
        "marketCap": int((seed % 900 + 50) * 1e9),
        "trailingPE": round(10 + rng.random() * 25, 1),
        "forwardPE": round(9 + rng.random() * 22, 1),
        "priceToBook": round(1 + rng.random() * 8, 2),
        "profitMargins": round(rng.random() * 0.3, 3),
        "operatingMargins": round(rng.random() * 0.35, 3),
        "grossMargins": round(0.3 + rng.random() * 0.4, 3),
        "returnOnEquity": round(rng.random() * 0.35, 3),
        "returnOnAssets": round(rng.random() * 0.15, 3),
        "revenueGrowth": round(rng.random() * 0.25, 3),
        "earningsGrowth": round(rng.random() * 0.3, 3),
        "debtToEquity": round(rng.random() * 150, 1),
        "currentRatio": round(1 + rng.random() * 2, 2),
        "dividendYield": round(rng.random() * 0.05, 4),
        "beta": round(0.6 + rng.random() * 1.2, 2),
        "fiftyTwoWeekHigh": round(price * 1.3, 2),
        "fiftyTwoWeekLow": round(price * 0.7, 2),
        "currentPrice": price,
        "longBusinessSummary": (
            f"Synthetic placeholder profile for {sym}; live market data was "
            "unavailable (rate-limited) at request time."
        ),
    }


def get_history_or_sample(ticker: str, period: str = "6mo") -> tuple[pd.DataFrame, str]:
    """Return (history, source) where source is 'live' or 'sample'. Never raises on 429/empty."""
    try:
        return get_history(ticker, period=period), "live"
    except Exception:
        return sample_history(ticker, period), "sample"


def get_info_or_sample(ticker: str) -> tuple[dict[str, Any], str]:
    """Return (info, source) where source is 'live' or 'sample'. Never raises on 429/empty."""
    try:
        info = get_ticker(ticker).info or {}
        if not info:
            raise TickerError("empty info")
        return info, "live"
    except Exception:
        return sample_info(ticker), "sample"


def clear_caches() -> None:
    get_ticker.cache_clear()
    get_history.cache_clear()
