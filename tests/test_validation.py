"""Tests for input validation in src/market_data.py.

No network calls here — only the validation helpers are checked.
"""
import pytest

from src.market_data import validate_period, validate_ticker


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