"""Tests for src/calculations.py.

These use tiny hand-built price series so the expected answers are exact.
"""
import numpy as np
import pandas as pd
import pytest

from src.calculations import (
    annual_volatility,
    cagr,
    max_drawdown,
    total_return,
)


def make_prices(*values) -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=idx, dtype=float)


def test_total_return_matches_hand_calculation():
    prices = make_prices(100.0, 110.0, 121.0)
    assert total_return(prices) == pytest.approx(0.21)  # 121/100 - 1


def test_total_return_requires_positive_start():
    with pytest.raises(ValueError):
        total_return(pd.Series([-5.0, 100.0]))


def test_cagr_compounds_correctly():
    # 100 -> 121 over 2 years should be exactly 10% per year.
    idx = pd.DatetimeIndex(["2021-01-01", "2022-01-01", "2023-01-01"])
    prices = pd.Series([100.0, 110.0, 121.0], index=idx)
    assert cagr(prices) == pytest.approx(0.10, abs=0.01)


def test_volatility_of_constant_prices_is_zero():
    prices = pd.Series([100.0] * 50)
    assert annual_volatility(prices) == pytest.approx(0.0)


def test_volatility_is_positive_for_volatile_series():
    rng = np.random.default_rng(42)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200))))
    assert annual_volatility(prices) > 0


def test_max_drawdown_is_negative_and_never_below_minus_one():
    prices = pd.Series([100.0, 120.0, 60.0, 90.0])
    dd = max_drawdown(prices)
    assert -1.0 <= dd <= 0
    assert dd == pytest.approx(-0.5)  # worst drop was 120 -> 60


def test_max_drawdown_is_zero_for_rising_prices():
    prices = pd.Series([100.0, 105.0, 110.0, 130.0])
    assert max_drawdown(prices) == pytest.approx(0.0)