import math
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.portfolio import portfolio_analysis


def sample():
    dates = pd.bdate_range("2024-01-01", periods=3)
    return {
        "A": pd.Series([100., 200., 200.], index=dates),
        "B": pd.Series([100., 100., 150.], index=dates),
    }


def test_zero_cost_preserves_gross_returns():
    result = portfolio_analysis(sample(), [.5, .5], method="daily_rebalanced",
                                min_history_days=2)
    assert result["value_path"].tolist() == pytest.approx([1, 1.5, 1.875])
    assert result["total_transaction_cost"] == 0


def test_buy_and_hold_pays_only_initial_purchase_fee():
    result = portfolio_analysis(sample(), [.5, .5], min_history_days=2,
                                transaction_cost_bps=100)
    # One dollar buys 1/1.01 dollars of securities, with the rest paid in fees.
    assert result["value_path"].tolist() == pytest.approx(
        [1 / 1.01, 1.5 / 1.01, 1.75 / 1.01]
    )
    assert result["total_transaction_cost"] == pytest.approx(.01 / 1.01)
    assert sum(result["contributions"].values()) == pytest.approx(1.75 / 1.01 - 1)


def test_rebalancing_fees_and_net_metrics_from_cash_flows():
    result = portfolio_analysis(sample(), [.5, .5], method="daily_rebalanced",
                                min_history_days=2, transaction_cost_bps=100)
    start = 1 / 1.01
    # First close: weights 2/3 and 1/3, so buy plus sell notional is
    # 1/3 of pre-trade wealth. Second close: weights .4 and .6, turnover .2.
    first = start * 1.5 * (1 - .01 / 3)
    last = first * 1.25 * (1 - .01 * .2)
    assert result["value_path"].tolist() == pytest.approx([start, first, last])
    assert result["cumulative_return"] == pytest.approx(last - 1)
    assert result["annual_return"] == pytest.approx(last ** (365.25 / 2) - 1)
    # Initial fee is included in the drawdown peak of one dollar.
    assert result["max_drawdown"] == pytest.approx(start - 1)
    r1, r2 = first / start - 1, last / first - 1
    vol = abs(r1 - r2) / math.sqrt(2) * math.sqrt(252)
    assert result["volatility"] == pytest.approx(vol)
    assert result["sharpe"] == pytest.approx((last ** (365.25 / 2) - 1 - .04) / vol)
    fees = (1 - start) + start * 1.5 * .01 / 3 + first * 1.25 * .002
    assert result["total_transaction_cost"] == pytest.approx(fees)


def test_no_rebalance_fee_without_weight_drift():
    prices = sample()
    prices["B"] = prices["A"] * 2
    result = portfolio_analysis(prices, [.5, .5], method="daily_rebalanced",
                                min_history_days=2, transaction_cost_bps=100)
    assert result["total_transaction_cost"] == pytest.approx(.01 / 1.01)
    assert result["value_path"].iloc[-1] == pytest.approx(2 / 1.01)


@pytest.mark.parametrize("cost", [-1, 10000, float("nan"), float("inf")])
def test_invalid_cost_rejected(cost):
    with pytest.raises(ValueError, match="Transaction cost"):
        portfolio_analysis(sample(), [.5, .5], min_history_days=2,
                           transaction_cost_bps=cost)


def test_page_passes_selected_cost():
    dates = pd.bdate_range("2023-01-02", periods=100)
    data = pd.DataFrame({"Close": range(100, 200)}, index=dates)
    page = Path(__file__).resolve().parents[1] / "pages/portfolio_builder.py"
    with patch("src.market_data.get_price_history_cached", return_value=data):
        app = AppTest.from_file(page).run()
        next(w for w in app.number_input if w.label == "Transaction cost (bps)").set_value(100)
        next(b for b in app.button if b.label == "Analyse portfolio").click().run()
    assert not app.exception
    assert not app.error
    assert any("100 bps" in caption.value for caption in app.caption)
    metric = next(m for m in app.metric if m.label == "Cumulative return")
    assert metric.value == "+97.0%"  # 1.99 / 1.01 - 1
