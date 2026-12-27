import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.backtest import backtest_strategy
from src.calculations import annual_volatility, sharpe
from src.portfolio import portfolio_analysis
from src.risk import risk_dashboard


def series(values, dates=None):
    return pd.Series(values, index=dates if dates is not None else
                     pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_benchmark_rejected(bad):
    p = series([100, 102, 101, 104])
    b = p.copy()
    b.iloc[1] = bad
    with pytest.raises(ValueError, match="Benchmark prices"):
        risk_dashboard({"A": p}, {"A": 1}, b, min_history_days=2)


def test_irregular_calendar_uses_elapsed_weekdays():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05"])
    p = series([100, 110, 110], dates)
    # Returns .1 and 0 span one and three weekdays. Drift is .025/session.
    # Variance = [(.1-.025)^2/1 + (0-.075)^2/3] / (2-1).
    expected = math.sqrt(252 * .0075)
    assert annual_volatility(p) == pytest.approx(expected)
    result = risk_dashboard({"A": p}, {"A": 1}, p, min_history_days=2, rolling_window=2)
    assert result["annual_volatility"] == pytest.approx(expected)
    assert result["rolling_volatility"].iloc[-1] == pytest.approx(expected)
    assert result["beta"] == pytest.approx(1)


def test_missing_benchmark_dates_are_not_filled():
    p = series([100, 105, 110, 110, 112])
    b = p.iloc[[0, 1, 4]]
    result = risk_dashboard({"A": p}, {"A": 1}, b, min_history_days=2)
    assert list(result["value_path"].index) == list(b.index)
    # The second interval spans three weekdays.
    r1, r2 = .05, 112 / 105 - 1
    drift = (r1 + r2) / 4
    expected = math.sqrt(252 * ((r1 - drift) ** 2 + (r2 - 3 * drift) ** 2 / 3))
    assert result["annual_volatility"] == pytest.approx(expected)


def test_multi_asset_volatility_from_covariance():
    a = series([100, 110, 99, 108.9])
    b = series([100, 100, 120, 108])
    result = portfolio_analysis({"A": a, "B": b}, [.5, .5],
                                method="daily_rebalanced", min_history_days=2)
    # Sample variances .013333..., .023333..., covariance -.016666...
    variance = .25 * (1 / 75 + 7 / 300 - 2 / 60)
    assert result["volatility"] == pytest.approx(math.sqrt(252 * variance))


def test_turnover_uses_drift_and_self_financing_fees():
    p = series([100, 120, 108, 108])
    result = backtest_strategy(p, pd.Series([.5, .5, 0, 0], index=p.index), cost=.02)
    # Buy stock with half the wealth after the fee. Keep the other half in cash.
    stock = .5 / 1.01
    cash = stock
    stock *= 1.2
    # Sell S so stock-S equals half of wealth after paying .02*S.
    sale = (stock - cash) / (1 + .98)
    stock -= sale
    cash += sale * .98
    stock *= .9
    # Liquidate the remaining stock on the following interval.
    expected = cash + stock * .98
    assert result["final_value"] == pytest.approx(expected)
    assert result["trade_count"] == 3


def test_partial_target_changes_with_losses_and_gains():
    p = series([100, 90, 99, 99])
    result = backtest_strategy(p, pd.Series([.25, .75, .25, .25], index=p.index), cost=0)
    assert result["final_value"] == pytest.approx((1 - .25 * .1) * (1 + .75 * .1))


def test_zero_volatility_sharpe_is_undefined():
    p = series([100, 100, 100, 100])
    assert math.isnan(sharpe(p))
    assert math.isnan(portfolio_analysis({"A": p}, [1], min_history_days=2)["sharpe"])
    assert math.isnan(backtest_strategy(p, p * 0 + 1, cost=0)["sharpe"])


def test_dcf_page_uses_yahoo_balance_sheet_rows():
    statements = pd.DataFrame({"revenue": [100.0], "operating_income": [10.0]})
    balance = pd.DataFrame([[30, 20], [12, 10]],
                           index=["Cash And Cash Equivalents", "Total Debt"],
                           columns=pd.to_datetime(["2024-12-31", "2023-12-31"]))
    page = Path(__file__).resolve().parents[1] / "pages/dcf_valuation.py"
    with patch("src.company_research.financial_statements", return_value=statements), \
         patch("src.company_research.annual_balance_sheet", return_value=balance), \
         patch("src.company_research.get_company_profile",
               return_value={"shares_outstanding": 10, "price": 10, "currency": "USD"}):
        app = AppTest.from_file(page).run()
        values = [0.0, .1, .2, 0.0, 0.0, 0.0, .1, .02, 1]
        for widget, value in zip(app.number_input, values):
            widget.set_value(value)
        next(b for b in app.button if b.label == "Run DCF").click().run()
    assert not app.exception
    assert not app.error
    # FCFF 8; terminal 102; EV (8 + 102)/1.1 = 100; equity 118 / 10.
    assert next(m.value for m in app.metric if m.label == "Intrinsic value / share") == "11.80"
