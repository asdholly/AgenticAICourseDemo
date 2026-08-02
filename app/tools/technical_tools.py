"""Technical analysis tools backed by yfinance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from crewai.tools import tool

from app.tools.common import TickerError, get_history, normalize_ticker, to_compact_json


def _rsi(series: pd.Series, period: int = 14) -> float | None:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    value = rsi.iloc[-1]
    if pd.isna(value):
        return None
    return float(value)


def _macd(series: pd.Series) -> dict[str, float | None]:
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal

    def last(s: pd.Series) -> float | None:
        v = s.iloc[-1]
        return None if pd.isna(v) else float(v)

    return {
        "macd": last(macd_line),
        "signal": last(signal),
        "histogram": last(hist),
    }


def _swing_levels(close: pd.Series, window: int = 10) -> dict[str, float | None]:
    if len(close) < window * 2:
        return {"support": float(close.min()), "resistance": float(close.max())}
    recent = close.iloc[-window * 3 :]
    return {
        "support": float(recent.min()),
        "resistance": float(recent.max()),
    }


@tool("get_price_history")
def get_price_history(ticker: str, period: str = "6mo") -> str:
    """Return compact OHLCV summary and recent closes for a stock ticker."""
    symbol = normalize_ticker(ticker)
    try:
        hist = get_history(symbol, period=period or "6mo")
    except TickerError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise TickerError(f"Failed to fetch price history for '{symbol}': {exc}") from exc

    close = hist["Close"]
    recent = hist.tail(10)
    rows = [
        {
            "date": idx.date().isoformat() if hasattr(idx, "date") else str(idx),
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "volume": float(row["Volume"]),
        }
        for idx, row in recent.iterrows()
    ]
    payload: dict[str, Any] = {
        "ticker": symbol,
        "period": period or "6mo",
        "bars": len(hist),
        "last_close": float(close.iloc[-1]),
        "period_return_pct": float((close.iloc[-1] / close.iloc[0] - 1) * 100),
        "recent_bars": rows,
    }
    return to_compact_json(payload)


@tool("compute_indicators")
def compute_indicators(ticker: str, period: str = "6mo") -> str:
    """Compute SMA20/50/200, RSI14, MACD, and simple support/resistance for a ticker."""
    symbol = normalize_ticker(ticker)
    _ = period  # kept for tool signature compatibility with the agent
    try:
        # Prefer enough history for SMA200
        hist_long = get_history(symbol, period="1y")
    except TickerError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise TickerError(f"Failed to compute indicators for '{symbol}': {exc}") from exc

    close = hist_long["Close"]
    last = float(close.iloc[-1])

    def sma(window: int) -> float | None:
        if len(close) < window:
            return None
        value = close.rolling(window).mean().iloc[-1]
        return None if pd.isna(value) else float(value)

    sma20 = sma(20)
    sma50 = sma(50)
    sma200 = sma(200)
    levels = _swing_levels(close)

    payload = {
        "ticker": symbol,
        "last_close": last,
        "sma20": sma20,
        "sma50": sma50,
        "sma200": sma200,
        "price_vs_sma20_pct": None if sma20 is None else float((last / sma20 - 1) * 100),
        "price_vs_sma50_pct": None if sma50 is None else float((last / sma50 - 1) * 100),
        "price_vs_sma200_pct": None if sma200 is None else float((last / sma200 - 1) * 100),
        "rsi14": _rsi(close, 14),
        "macd": _macd(close),
        "support": levels["support"],
        "resistance": levels["resistance"],
        "trend_hint": (
            "uptrend"
            if sma50 and sma200 and sma50 > sma200 and last > sma50
            else "downtrend"
            if sma50 and sma200 and sma50 < sma200 and last < sma50
            else "mixed"
        ),
    }
    return to_compact_json(payload)
