"""Tests for input validation and price normalisation in src/market_data.py.

No network calls here — only the validation helpers are checked.
"""
import pandas as pd
import pytest

from src.market_data import (
    close_price_series, flatten_price_columns, validate_period, validate_ticker,
)


@pytest.mark.parametrize("ticker", ["AAPL", "BRK.B", "msft", "RY", "GOOG"])
def test_valid_tickers_pass(ticker):
    assert validate_ticker(ticker) == ticker.upper()


@pytest.mark.parametrize("ticker", ["", "  ", "aapl!", "A A P L", "$AAPL", "TCKR2024!"])
def test_invalid_tickers_raise(ticker):
    with pytest.raises(ValueError):
        validate_ticker(ticker)


@pytest.mark.parametrize("ticker", ["aapl ", " MSFT"])
def test_tickers_are_trimmed(ticker):
    assert validate_ticker(ticker) == ticker.strip().upper()


def test_valid_period_accepts():
    validate_period("1y")
    validate_period("5y")


def test_invalid_period_raises():
    with pytest.raises(ValueError):
        validate_period("3y")  # not a valid yfinance period


def test_non_string_ticker_raises():
    with pytest.raises(ValueError):
        validate_ticker(123)


# ---------------------- price normalisation -------------------------------

def test_close_series_passes_plain_series_through():
    s = pd.Series([1.0, 2.0])
    assert close_price_series(s) is s


def test_close_series_extracts_close_from_flat_frame():
    frame = pd.DataFrame({"Open": [1.0], "Close": [2.0]})
    pd.testing.assert_series_equal(close_price_series(frame), frame["Close"])


def test_close_series_flattens_multiindex_columns():
    frame = pd.DataFrame({"Open": [1.0, 2.0], "Close": [3.0, 4.0]})
    frame.columns = pd.MultiIndex.from_tuples([("Open", "AAA"), ("Close", "AAA")])
    assert close_price_series(frame).tolist() == [3.0, 4.0]


def test_close_series_accepts_preextracted_single_column():
    # A page already pulled "Close" out of a yfinance frame.
    frame = pd.DataFrame({"Close": [5.0, 6.0]})
    pd.testing.assert_series_equal(close_price_series(frame["Close"]), frame["Close"])


def test_close_series_rejects_ambiguous_frame():
    frame = pd.DataFrame({"Open": [1.0], "High": [2.0]})
    with pytest.raises(ValueError, match="Close"):
        close_price_series(frame)


def test_flatten_does_not_mutate_the_input():
    # Cached frames are shared between callers; flattening must copy.
    frame = pd.DataFrame({"Open": [1.0], "Close": [2.0]})
    frame.columns = pd.MultiIndex.from_tuples([("Open", "AAA"), ("Close", "AAA")])
    flat = flatten_price_columns(frame)
    assert isinstance(frame.columns, pd.MultiIndex)
    assert list(flat.columns) == ["Open", "Close"]
