"""
Market data retrieval
=====================
Fetches price history from Yahoo Finance via ``yfinance`` and validates
the inputs before the request is made.

Why a separate module?
    - The Streamlit app calls ``get_price_history`` and gets back a clean
      DataFrame, so charts and logic never touch the API directly.
    - ``@st.cache_data`` means repeated requests for the same ticker do
      not hit Yahoo Finance again (it returns cached results).
"""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st
import yfinance as yf

# A ticker is 1-12 characters: letters, digits, dots or dashes.
# Examples that should pass: AAPL, BRK.B, RY, MSFT-O
_TICKER_RE = re.compile(r"^[A-Z0-9.\-]{1,12}$")


def validate_ticker(ticker: str) -> str:
    """Return the ticker uppercased, or raise ValueError if it is invalid."""
    if not ticker or not isinstance(ticker, str):
        raise ValueError("Ticker must be a non-empty string.")
    cleaned = ticker.strip().upper()
    if not _TICKER_RE.match(cleaned):
        raise ValueError(
            f"'{ticker}' does not look like a valid ticker symbol. "
            "Use 1-12 characters like AAPL, BRK.B, or MSFT."
        )
    return cleaned


def validate_period(period: str) -> str:
    """Guard the ``period`` argument accepted by yfinance."""
    allowed = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}
    if period not in allowed:
        raise ValueError(f"Period '{period}' is not valid. Choose from: {sorted(allowed)}")
    return period


def flatten_price_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Flatten ``(field, ticker)`` MultiIndex columns so 'Close' etc. work directly.

    Returns a copy — ``@st.cache_data`` hands the same frame to every caller,
    so the cached object must never be mutated in place.
    """
    if isinstance(data.columns, pd.MultiIndex):
        data = data.copy()
        data.columns = data.columns.get_level_values(0)
    return data


def close_price_series(data) -> pd.Series:
    """Reduce any yfinance price output to one adjusted-close series.

    Accepts a plain Series, a flat OHLCV frame, or the ``(field, ticker)``
    MultiIndex frame ``yf.download`` returns for a single ticker. A frame
    without a ``Close`` column is accepted only when it already holds a
    single price column (a caller may have extracted ``Close`` first).
    Raises ``ValueError`` when the shape cannot be resolved unambiguously —
    never picks an arbitrary column.
    """
    if isinstance(data, pd.DataFrame):
        data = flatten_price_columns(data)
        if "Close" in data.columns:
            out = data["Close"]
            if isinstance(out, pd.DataFrame):
                if out.shape[1] != 1:
                    raise ValueError("Expected one Close series per ticker.")
                out = out.iloc[:, 0]
            data = out
        elif data.shape[1] == 1:
            # Already squeezed to a single price column; accept it rather
            # than double-extracting.
            data = data.iloc[:, 0]
        else:
            raise ValueError("DataFrame price input must contain a 'Close' column.")
    if not isinstance(data, pd.Series):
        raise ValueError("Price inputs must be pandas Series or DataFrames.")
    return data


def get_price_history(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """Return OHLCV history for one ticker as a DataFrame.

    Raises ValueError for bad input, so the app can show a friendly message.
    """
    ticker = validate_ticker(ticker)
    validate_period(period)

    data = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=True,
    )
    if data is None or data.empty:
        raise ValueError(
            f"No price data returned for '{ticker}'. Check the symbol and try again."
        )
    return data


@st.cache_data(ttl=3600, show_spinner=False)
def get_price_history_cached(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """Cached wrapper around :func:`get_price_history` (avoids refetching data)."""
    return get_price_history(ticker, period, interval)