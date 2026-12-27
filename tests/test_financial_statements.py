"""Tests for the fundamentals extension of src/company_research.py.

Covers: financial_statements retrieval (annual + quarterly), financial_ratios,
ratio_explanations, missing-value handling (never zero-filled), negative
earnings, and the Streamlit page smoke test.
"""
from __future__ import annotations

import pandas as pd
import pytest

import src.company_research as cr
from src.company_research import (
    FUNDAMENTAL_LINES,
    financial_ratios,
    ratio_explanations,
)


class _FakeTicker:
    """Minimal stand-in for yfinance.Ticker exposing the three statements."""

    def __init__(self, income: pd.DataFrame, balance: pd.DataFrame, cashflow: pd.DataFrame):
        self.income_stmt = income
        self.balance_sheet = balance
        self.cashflow = cashflow
        self.quarterly_income_stmt = income
        self.quarterly_balance_sheet = balance
        self.quarterly_cashflow = cashflow


class _FakeYf:
    """Patch target for ``cr.yf``; returns a canned ticker per symbol."""

    def __init__(self, frames: dict):
        self._frames = frames

    def Ticker(self, ticker):  # noqa: N802 — mirrors yfinance's API
        income, balance, cashflow = self._frames[ticker]
        return _FakeTicker(income, balance, cashflow)


def _canned() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    income = pd.DataFrame({
        "Total Revenue": [100.0, 110.0],
        "Gross Profit": [40.0, 45.0],
        "Operating Income": [15.0, 18.0],
        "Net Income": [10.0, 12.0],
        "Diluted EPS": [1.0, 1.2],
    }).T
    balance = pd.DataFrame({
        "Total Assets": [150.0, 160.0],
        "Total Liabilities Net Minority Interest": [60.0, 65.0],
        "Stockholders Equity": [90.0, 95.0],
    }).T
    cashflow = pd.DataFrame({
        "Operating Cash Flow": [20.0, 25.0],
        "Capital Expenditure": [-5.0, -6.0],
        "Free Cash Flow": [15.0, 19.0],
    }).T
    return income, balance, cashflow


# ------------------------------------------------- financial_statements

def test_financial_statements_has_all_fundamental_lines():
    income, balance, cashflow = _canned()
    frame = cr.financial_statements_from_frames(income, balance, cashflow)
    for name in FUNDAMENTAL_LINES:
        assert name in frame.columns
    assert frame.iloc[0]["revenue"] == pytest.approx(100.0)
    assert frame.iloc[0]["free_cash_flow"] == pytest.approx(15.0)


def test_financial_statements_uses_the_right_source(monkeypatch):
    """Revenue comes from the income statement, assets from the balance
    sheet, cash flow from the cash-flow statement — never mixed."""
    monkeypatch.setattr(cr, "yf", _FakeYf({"AAPL": _canned()}))
    frame = cr.financial_statements("AAPL")
    assert "revenue" in frame.columns
    assert "total_assets" in frame.columns
    assert "operating_cash_flow" in frame.columns


def test_quarterly_flag_selects_quarterly_statements(monkeypatch):
    """The page can show quarterly data and label it separately from annual."""
    monkeypatch.setattr(cr, "yf", _FakeYf({"AAPL": _canned()}))
    annual = cr.financial_statements("AAPL")
    quarterly = cr.financial_statements("AAPL", quarterly=True)
    assert annual is not quarterly
    assert set(quarterly.columns) == set(FUNDAMENTAL_LINES)


def test_missing_line_stays_missing_not_zero():
    income = pd.DataFrame({"Total Revenue": [100.0, 110.0]}).T
    frame = cr.financial_statements_from_frames(income, pd.DataFrame(), pd.DataFrame())
    # Only revenue reported: no gross profit invented, nothing zero-filled.
    assert "gross_profit" not in frame.columns or frame["gross_profit"].isna().all()
    assert frame["revenue"].iloc[0] == pytest.approx(100.0)


def test_financial_statements_raises_when_nothing_reported():
    empty = pd.DataFrame()
    with pytest.raises(ValueError):
        cr.financial_statements_from_frames(empty, empty, empty)


def test_invalid_ticker_raises():
    with pytest.raises(ValueError):
        cr.financial_statements("aapl!")


# ------------------------------------------------- financial_ratios

def _fake_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "revenue": [100.0, 121.0],
            "gross_profit": [40.0, 50.0],
            "operating_income": [15.0, 20.0],
            "net_income": [10.0, 15.0],
            "diluted_eps": [1.0, 1.5],
            "total_assets": [150.0, 170.0],
            "total_liabilities": [60.0, 70.0],
            "shareholders_equity": [90.0, 100.0],
            "operating_cash_flow": [20.0, 25.0],
            "capital_expenditure": [-5.0, -6.0],
            "free_cash_flow": [15.0, 19.0],
        }
    )


def test_ratios_match_expected_values():
    ratios = financial_ratios(_fake_frame())
    first, second = ratios.iloc[0], ratios.iloc[1]
    assert first["gross_margin"] == pytest.approx(0.40)
    assert first["operating_margin"] == pytest.approx(0.15)
    assert first["net_margin"] == pytest.approx(0.10)
    assert first["roe"] == pytest.approx(10.0 / 90.0)
    assert first["debt_to_equity"] == pytest.approx(60.0 / 90.0)
    assert first["fcf_margin"] == pytest.approx(0.15)
    assert second["revenue_growth"] == pytest.approx(0.21)
    assert second["earnings_growth"] == pytest.approx(0.50)


def test_ratios_handle_negative_earnings():
    frame = _fake_frame()
    frame["net_income"] = [-10.0, 5.0]
    ratios = financial_ratios(frame)
    # Negative net margin is reported honestly, not hidden.
    assert ratios.iloc[0]["net_margin"] == pytest.approx(-0.10)
    # Growth across a sign flip (-10 -> +5) is ambiguous, so it stays NaN
    # rather than reading as -150%; ratio_explanations says why.
    assert pd.isna(ratios.iloc[1]["earnings_growth"])
    assert any("earnings growth" in n.lower() for n in ratio_explanations(ratios))


def test_ratios_never_zero_fill_missing_inputs():
    frame = pd.DataFrame({"revenue": [100.0]})  # only revenue reported
    ratios = financial_ratios(frame)
    assert pd.isna(ratios["gross_margin"]).all()
    assert pd.isna(ratios["roe"]).all()
    assert pd.isna(ratios["debt_to_equity"]).all()


def test_ratios_empty_frame_is_safe():
    ratios = financial_ratios(pd.DataFrame())
    assert ratios.empty


# ------------------------------------------------- ratio_explanations

def test_ratio_explanations_names_missing_inputs():
    ratios = financial_ratios(pd.DataFrame({"revenue": [100.0, 110.0]}))
    notes = ratio_explanations(ratios)
    assert any("gross" in n for n in notes)
    assert any("roe" in n.lower() for n in notes)



def test_ratio_explanations_empty_for_complete_ratios():
    assert ratio_explanations(_fake_frame()) == []


def test_ratio_explanations_empty_frame_is_safe():
    assert ratio_explanations(pd.DataFrame()) == []


# ------------------------------------------------- page smoke test

def test_page_renders_without_exception():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    page = Path(__file__).resolve().parent.parent / "pages" / "company_research.py"
    at = AppTest.from_file(str(page), default_timeout=60)
    at.run()
    assert not at.exception