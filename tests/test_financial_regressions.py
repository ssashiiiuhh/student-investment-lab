import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.backtest import backtest, backtest_strategy
from src.dcf import DCFInputs, balance_sheet_cash_debt, dcf_valuation, validate_dcf_inputs
from src.portfolio import (
    METHOD_BUY_AND_HOLD, METHOD_DAILY_REBALANCED, parse_portfolio_entries,
    portfolio_analysis, validate_portfolio,
)
from src.risk import risk_dashboard


def prices(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


@pytest.mark.parametrize("method", [METHOD_BUY_AND_HOLD, METHOD_DAILY_REBALANCED])
def test_portfolio_volatility_and_sharpe_from_known_returns(method):
    p = prices([100, 110, 99, 108.9])
    result = portfolio_analysis({"A": p}, [1.0], method=method,
                                risk_free_rate=0.02, min_history_days=2)
    # Sample variance of 0.1, -0.1, 0.1 is 0.013333...
    vol = math.sqrt((0.2 ** 2 / 3) * 252)
    years = (p.index[-1] - p.index[0]).days / 365.25
    expected_cagr = (108.9 / 100) ** (1 / years) - 1
    assert result["volatility"] == pytest.approx(vol)
    assert result["sharpe"] == pytest.approx((expected_cagr - 0.02) / vol)


@pytest.mark.parametrize("fn", [backtest, backtest_strategy])
def test_costs_charge_entry_resize_exit_only_and_shift_signal(fn):
    p = prices([100] * 6)
    signal = pd.Series([1, 1, 0.5, 0, 0, 1], index=p.index)
    result = fn(p, signal, cost=0.02)
    # Applied positions: 0, 1, 1, .5, 0, 0. Last signal is not executed.
    # Start with $1 cash. Buy $1/1.02 of stock, then sell enough
    # to leave half the post-fee wealth invested, then liquidate it.
    invested = 1 / 1.02
    sale = (invested / 2) / 0.99
    after_resize = invested - 0.02 * sale
    expected = after_resize * 0.99
    if fn is backtest:
        assert result["total_return"] == pytest.approx(expected - 1)
    else:
        assert result["final_value"] == pytest.approx(expected)
        assert result["trade_count"] == 3


@pytest.mark.parametrize("fn", [backtest, backtest_strategy])
def test_signal_dates_must_match(fn):
    p = prices([100, 101, 102])
    signal = pd.Series([1, 1, 0], index=p.index + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="dates"):
        fn(p, signal)


def test_next_day_execution_does_not_use_same_day_signal():
    p = prices([100, 120, 132, 118.8])
    signal = pd.Series([1, 0, 1, 0], index=p.index)
    result = backtest_strategy(p, signal, cost=0)
    # The 100-to-120 gain and 132-to-118.8 loss are held.
    assert result["final_value"] == pytest.approx(1.2 * 0.9)
    assert result["positions"].tolist() == [0, 1, 0, 1]


def test_risk_free_rate_reaches_risk_sharpe():
    p = prices([100, 102, 101, 104])
    result = risk_dashboard({"A": p}, {"A": 1.0}, p, risk_free_rate=0.08,
                            min_history_days=2)
    expected = (result["annual_return"] - 0.08) / result["annual_volatility"]
    assert result["sharpe"] == pytest.approx(expected)


def test_yahoo_balance_sheet_cash_and_debt_use_latest_column():
    balance = pd.DataFrame(
        [[30, 20], [12, 10]],
        index=["Cash And Cash Equivalents", "Total Debt"],
        columns=pd.to_datetime(["2024-12-31", "2023-12-31"]),
    )
    assert balance_sheet_cash_debt(balance) == (30.0, 12.0)
    assert balance_sheet_cash_debt(pd.DataFrame()) == (None, None)
    assumptions = DCFInputs(0, .1, .2, 0, 0, 0, .1, .02, 1)
    result = dcf_valuation(pd.DataFrame({"revenue": [100], "operating_income": [10]}),
                           10, assumptions, cash=30, debt=12)
    assert result["enterprise_value"] == pytest.approx(100)
    assert result["intrinsic_value_per_share"] == pytest.approx(11.8)


@pytest.mark.parametrize("field", ["revenue_growth", "operating_margin", "tax_rate",
                                    "depreciation_pct", "capex_pct", "working_capital_pct",
                                    "wacc", "terminal_growth"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_dcf_rejects_nonfinite_assumptions(field, value):
    inputs = DCFInputs(0, .1, .2, 0, 0, 0, .1, .02, 1)
    with pytest.raises(ValueError, match="finite"):
        validate_dcf_inputs(replace(inputs, **{field: value}))


@pytest.mark.parametrize("field", ["cash", "debt", "shares_outstanding"])
def test_dcf_rejects_nonfinite_valuation_inputs(field):
    inputs = DCFInputs(0, .1, .2, 0, 0, 0, .1, .02, 1)
    kwargs = {"shares_outstanding": 10, "cash": 30, "debt": 12}
    kwargs[field] = float("inf")
    with pytest.raises(ValueError):
        dcf_valuation(pd.DataFrame({"revenue": [100], "operating_income": [10]}),
                      assumptions=inputs, **kwargs)


def test_duplicates_rejected_at_input_and_validation():
    with pytest.raises(ValueError, match="Duplicate"):
        parse_portfolio_entries("AAPL:50, aapl:50")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_portfolio(["AAPL", "aapl"], [50, 50])


@pytest.mark.parametrize("method", [METHOD_BUY_AND_HOLD, METHOD_DAILY_REBALANCED])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0, -1])
def test_portfolio_rejects_invalid_prices(method, bad):
    with pytest.raises(ValueError, match="finite and positive"):
        portfolio_analysis({"A": prices([100, bad, 110])}, [1.0],
                           method=method, min_history_days=2)


@pytest.mark.parametrize("mode", ["Buy-and-hold", "Daily rebalanced"])
def test_portfolio_builder_page_renders_contributions(mode):
    p = prices(np.linspace(100, 130, 300))
    data = pd.DataFrame({field: p for field in ("Open", "High", "Low", "Close", "Volume")})
    with patch("src.market_data.get_price_history_cached", side_effect=lambda *a, **k: data.copy()):
        app = AppTest.from_file(
            Path(__file__).resolve().parents[1] / "pages/portfolio_builder.py"
        ).run()
        app.radio[0].set_value(mode)
        next(b for b in app.button if b.label == "Analyse portfolio").click().run()
    assert not app.exception
    assert not app.error
    assert any(m.label == "Cumulative return" for m in app.metric)


def test_portfolio_builder_rejects_invalid_weights_before_fetching():
    page = Path(__file__).resolve().parents[1] / "pages/portfolio_builder.py"
    with patch("src.market_data.get_price_history_cached") as fetch:
        app = AppTest.from_file(page).run()
        app.text_input[0].set_value("AAPL:60, MSFT:30")
        next(b for b in app.button if b.label == "Analyse portfolio").click().run()
    assert not app.exception
    assert any("sum to 100%" in error.value for error in app.error)
    fetch.assert_not_called()
