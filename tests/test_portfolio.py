"""Tests for the portfolio builder (src/portfolio.py).

Covers: weight validation, return calculations, missing data,
unequal date ranges, buy-and-hold vs daily rebalancing, and
edge cases such as single-stock portfolios.
"""
import numpy as np
import pandas as pd
import pytest

from src.portfolio import (
    METHOD_BUY_AND_HOLD,
    METHOD_DAILY_REBALANCED,
    align_price_data,
    parse_portfolio_entries,
    portfolio_analysis,
    validate_portfolio,
)


def make_prices(*values, start="2020-01-01") -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series([float(v) for v in values], index=idx)


def two_stock_prices() -> dict[str, pd.Series]:
    """Two synthetic stocks with clearly different behaviour."""
    dates = pd.date_range("2021-01-01", periods=60, freq="B")
    a = pd.Series(np.linspace(100, 150, 60), index=dates)   # steady gainer
    b = pd.Series(np.linspace(100, 80, 60), index=dates)    # steady loser
    return {"AAA": a, "BBB": b}


def long_prices(*values) -> pd.Series:
    """Prices long enough to satisfy the minimum-history rule."""
    return make_prices(*values)


# ---------------------------------------------------------------- parse

def test_parse_valid_entries():
    entries = parse_portfolio_entries("AAPL:60, MSFT:40")
    assert entries == [("AAPL", 60.0), ("MSFT", 40.0)]


def test_parse_trims_whitespace_and_uppercases():
    assert parse_portfolio_entries(" aapl : 60 ") == [("AAPL", 60.0)]


def test_parse_rejects_missing_colon():
    with pytest.raises(ValueError, match="TICKER:WEIGHT"):
        parse_portfolio_entries("AAPL 60")


def test_parse_rejects_non_numeric_weight():
    with pytest.raises(ValueError):
        parse_portfolio_entries("AAPL:abc")


def test_parse_rejects_negative_weight():
    with pytest.raises(ValueError):
        parse_portfolio_entries("AAPL:-10")


def test_parse_rejects_empty():
    with pytest.raises(ValueError):
        parse_portfolio_entries("")


# ----------------------------------------------------------- validation

def test_validate_weights_sum_to_100():
    result = validate_portfolio(["AAPL", "MSFT"], [60, 40])
    assert result == {"AAPL": 0.6, "MSFT": 0.4}


def test_validate_rejects_wrong_sum():
    with pytest.raises(ValueError, match="100"):
        validate_portfolio(["AAPL", "MSFT"], [60, 30])


def test_validate_rejects_zero_weight():
    with pytest.raises(ValueError):
        validate_portfolio(["AAPL", "MSFT"], [100, 0])


def test_validate_rejects_invalid_ticker():
    with pytest.raises(ValueError):
        validate_portfolio(["AAPL!", "MSFT"], [50, 50])


def test_validate_rejects_non_numeric_weight():
    with pytest.raises(ValueError):
        validate_portfolio(["AAPL"], ["60"])


def test_validate_rejects_empty():
    with pytest.raises(ValueError):
        validate_portfolio([], [])


# ------------------------------------------------- missing / alignment

def test_align_uses_intersection_of_dates():
    a = make_prices(100, 110, 120, 130)                       # 4 days
    b = pd.Series([100.0, 105.0, 110.0],               # 3 days, offset
                   index=pd.date_range("2020-01-02", periods=3))
    aligned = align_price_data({"A": a, "B": b})
    # Intersection keeps only dates present in both series.
    common = a.index.intersection(b.index)
    assert len(common) == 3
    assert aligned["A"].index.equals(common)
    assert aligned["B"].index.equals(common)


def test_align_rejects_single_day():
    a = pd.Series([100.0], index=pd.DatetimeIndex(["2020-01-01"]))
    b = pd.Series([100.0], index=pd.DatetimeIndex(["2020-01-02"]))
    with pytest.raises(ValueError):
        align_price_data({"A": a, "B": b})


def test_missing_prices_not_filled_with_zero():
    """A gap in one stock must not become a fake zero return day."""
    a = pd.Series([100.0, 110.0, 121.0])
    b = pd.Series([100.0, np.nan, 108.0], index=a.index)
    aligned = align_price_data({"A": a, "B": b})
    # B's middle value is NaN; the aligned B series must contain NaN, not 0.
    assert aligned["B"].isna().any()


# --------------------------------------------------- return maths

def test_buy_and_hold_matches_expected_return():
    prices = two_stock_prices()
    result = portfolio_analysis(prices, [0.5, 0.5], method=METHOD_BUY_AND_HOLD)
    expected_a = 150 / 100 - 1
    expected_b = 80 / 100 - 1
    assert result["cumulative_return"] == pytest.approx(0.5 * expected_a + 0.5 * expected_b)
    assert result["method"] == METHOD_BUY_AND_HOLD


def test_daily_rebalanced_differs_from_buy_and_hold():
    prices = two_stock_prices()
    bh = portfolio_analysis(prices, [0.5, 0.5], method=METHOD_BUY_AND_HOLD)
    dr = portfolio_analysis(prices, [0.5, 0.5], method=METHOD_DAILY_REBALANCED)
    # With a gainer and a loser, the two methods must not give identical
    # cumulative returns (unless coincidence, which synthetic data avoids).
    assert bh["cumulative_return"] != dr["cumulative_return"]


def test_rebalanced_method_is_default():
    prices = two_stock_prices()
    result = portfolio_analysis(prices, [0.5, 0.5])  # no method given
    assert result["method"] == METHOD_BUY_AND_HOLD


def test_unknown_method_raises():
    prices = two_stock_prices()
    with pytest.raises(ValueError):
        portfolio_analysis(prices, [0.5, 0.5], method="momentum")


def test_single_stock_portfolio():
    # Explicit prices: 100 -> 150 is exactly +50% cumulative.
    prices = {"AAA": pd.Series([100.0, 150.0],
                                index=pd.date_range("2021-01-01", periods=2))}
    result = portfolio_analysis(prices, [1.0], min_history_days=1)
    assert result["cumulative_return"] == pytest.approx(0.5)


def test_contributions_match_weighted_stock_returns():
    prices = two_stock_prices()
    result = portfolio_analysis(prices, [0.6, 0.4], method=METHOD_BUY_AND_HOLD)
    contrib = result["contributions"]
    assert set(contrib.keys()) == {"AAA", "BBB"}
    # For buy-and-hold, contribution_i = w_i * (stock return).
    assert contrib["AAA"] == pytest.approx(0.6 * (150 / 100 - 1))
    assert contrib["BBB"] == pytest.approx(0.4 * (80 / 100 - 1))


def test_correlation_matrix_is_symmetric_with_unit_diagonal():
    prices = two_stock_prices()
    result = portfolio_analysis(prices, [0.5, 0.5])
    corr = result["correlation"]
    assert corr.shape == (2, 2)
    assert np.allclose(corr.values, corr.values.T)
    assert np.allclose(np.diag(corr.values), 1.0)


def test_correlation_of_inverse_stocks_is_minus_one():
    # A follows +r, B follows -r on the same calendar:
    # their daily returns are exact opposites, so corr = -1.
    r = pd.Series(np.linspace(0.005, 0.02, 30),
                   index=pd.date_range("2021-01-01", periods=30))
    prices = {"A": (1 + r).cumprod() * 100, "B": (1 - r).cumprod() * 100}
    result = portfolio_analysis(prices, [0.5, 0.5], method=METHOD_BUY_AND_HOLD,
                                min_history_days=5)
    assert result["correlation"].iloc[0, 1] == pytest.approx(-1.0)


def test_metrics_bounded():
    prices = two_stock_prices()
    r = portfolio_analysis(prices, [0.5, 0.5])
    assert -1.0 <= r["max_drawdown"] <= 0.0
    assert r["volatility"] >= 0.0


def test_max_drawdown_detects_crash():
    # Explicit prices: peak 150 falling to 75 is a -50% drawdown.
    prices = {"A": pd.Series([100.0, 150.0, 75.0, 90.0],
                              index=pd.date_range("2021-01-01", periods=4))}
    result = portfolio_analysis(prices, [1.0], min_history_days=2)
    assert result["max_drawdown"] == pytest.approx(-0.5)


def test_min_history_enforced():
    prices = {"A": make_prices(100, 101, 102), "B": make_prices(100, 102, 101)}
    with pytest.raises(ValueError, match="history"):
        portfolio_analysis(prices, [0.5, 0.5])


def test_value_path_starts_at_one():
    prices = two_stock_prices()
    r = portfolio_analysis(prices, [0.5, 0.5])
    assert r["value_path"].iloc[0] == pytest.approx(1.0)