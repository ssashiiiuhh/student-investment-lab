"""Smoke tests for backtest and valuation modules."""
import math

import pandas as pd
import pytest

from src.backtest import always_in, backtest
from src.valuation import gordon_growth_value, pe_ratio, pb_ratio


def make_prices() -> pd.Series:
    idx = pd.date_range("2022-01-01", periods=10, freq="D")
    return pd.Series([100.0, 105.0, 110.0, 95.0, 90.0, 100.0, 115.0, 120.0, 118.0, 130.0], index=idx)


def test_always_in_strategy_returns_positive_signal():
    assert set(always_in(make_prices()).unique()) == {1.0}


def test_backtest_with_always_in_matches_total_return():
    prices = make_prices()
    result = backtest(prices, always_in(prices), cost=0.0)
    expected = prices.iloc[-1] / prices.iloc[0] - 1
    assert result["total_return"] == pytest.approx(expected)


def test_backtest_costs_reduce_returns():
    prices = make_prices()
    signal = pd.Series(1.0, index=prices.index)  # invested every day
    with_cost = backtest(prices, signal, cost=0.01)
    without_cost = backtest(prices, signal, cost=0.0)
    assert with_cost["total_return"] < without_cost["total_return"]


def test_backtest_rejects_wrong_signal_values():
    prices = make_prices()
    bad_signal = pd.Series([0.5, 1.0], index=prices.index[:2])
    with pytest.raises(ValueError):
        backtest(prices, bad_signal)


def test_backtest_rejects_length_mismatch():
    prices = make_prices()
    with pytest.raises(ValueError):
        backtest(prices, pd.Series([1, 0, 1]))


def test_gordon_growth_reasonable_value():
    # Dividend $2, 5% growth, 10% required return => 2*1.05/0.05 = 42
    assert gordon_growth_value(2.0, 0.05, 0.10) == pytest.approx(42.0)


def test_gordon_growth_rejects_bad_inputs():
    with pytest.raises(ValueError):
        gordon_growth_value(-1.0, 0.05, 0.10)   # negative dividend
    with pytest.raises(ValueError):
        gordon_growth_value(2.0, 0.15, 0.10)    # growth >= required return
    with pytest.raises(ValueError):
        gordon_growth_value(2.0, -0.01, 0.10)  # negative growth


def test_pe_pb_ratios():
    assert pe_ratio(100.0, 10.0) == pytest.approx(10.0)
    # Negative earnings produce NaN rather than a misleading ratio:
    assert math.isnan(pe_ratio(100.0, 0.0))
    assert math.isnan(pe_ratio(50.0, -5.0))
    assert pb_ratio(100.0, 40.0) == pytest.approx(2.5)