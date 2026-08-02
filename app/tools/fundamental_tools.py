"""Fundamental analysis tools backed by yfinance."""

from __future__ import annotations

from typing import Any

from crewai.tools import tool

from app.tools.common import TickerError, get_ticker, normalize_ticker, to_compact_json


def _safe_info(ticker: str) -> dict[str, Any]:
    t = get_ticker(ticker)
    try:
        info = t.info or {}
    except Exception as exc:  # noqa: BLE001 - yfinance raises varied errors
        raise TickerError(f"Failed to fetch company info for '{ticker}': {exc}") from exc
    if not info:
        raise TickerError(f"No fundamental data found for '{ticker}'.")
    return info


@tool("get_company_info")
def get_company_info(ticker: str) -> str:
    """Return compact company overview for a stock ticker (name, sector, industry, market cap, summary)."""
    symbol = normalize_ticker(ticker)
    info = _safe_info(symbol)
    payload = {
        "ticker": symbol,
        "name": info.get("shortName") or info.get("longName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "country": info.get("country"),
        "currency": info.get("currency"),
        "exchange": info.get("exchange"),
        "market_cap": info.get("marketCap"),
        "enterprise_value": info.get("enterpriseValue"),
        "employees": info.get("fullTimeEmployees"),
        "website": info.get("website"),
        "summary": (info.get("longBusinessSummary") or "")[:600],
    }
    return to_compact_json(payload)


@tool("get_key_ratios")
def get_key_ratios(ticker: str) -> str:
    """Return key valuation and profitability ratios for a stock ticker."""
    symbol = normalize_ticker(ticker)
    info = _safe_info(symbol)
    payload = {
        "ticker": symbol,
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "price_to_book": info.get("priceToBook"),
        "peg_ratio": info.get("trailingPegRatio") or info.get("pegRatio"),
        "profit_margin": info.get("profitMargins"),
        "operating_margin": info.get("operatingMargins"),
        "gross_margin": info.get("grossMargins"),
        "return_on_equity": info.get("returnOnEquity"),
        "return_on_assets": info.get("returnOnAssets"),
        "revenue_growth": info.get("revenueGrowth"),
        "earnings_growth": info.get("earningsGrowth"),
        "debt_to_equity": info.get("debtToEquity"),
        "current_ratio": info.get("currentRatio"),
        "free_cashflow": info.get("freeCashflow"),
        "dividend_yield": info.get("dividendYield"),
        "beta": info.get("beta"),
        "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
        "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
        "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
    }
    return to_compact_json(payload)


@tool("get_financial_summary")
def get_financial_summary(ticker: str) -> str:
    """Return a short income statement and cash-flow summary for a stock ticker."""
    symbol = normalize_ticker(ticker)
    t = get_ticker(symbol)

    def _latest_row(df) -> dict[str, Any]:
        if df is None or getattr(df, "empty", True):
            return {}
        col = df.columns[0]
        series = df[col].dropna()
        # Keep a small set of common line items if present
        preferred = [
            "Total Revenue",
            "Gross Profit",
            "Operating Income",
            "Net Income",
            "EBITDA",
            "Operating Cash Flow",
            "Free Cash Flow",
            "Capital Expenditure",
        ]
        out: dict[str, Any] = {"period": str(col.date()) if hasattr(col, "date") else str(col)}
        for key in preferred:
            if key in series.index:
                out[key] = series.loc[key]
        if len(out) == 1:
            # Fallback: first few rows
            for idx, val in list(series.items())[:8]:
                out[str(idx)] = val
        return out

    try:
        income = _latest_row(getattr(t, "financials", None))
        cashflow = _latest_row(getattr(t, "cashflow", None))
    except Exception as exc:  # noqa: BLE001
        raise TickerError(f"Failed to fetch financials for '{symbol}': {exc}") from exc

    payload = {
        "ticker": symbol,
        "latest_income": income,
        "latest_cashflow": cashflow,
    }
    return to_compact_json(payload)
