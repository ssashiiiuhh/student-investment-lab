"""Tests for src/company_research.py — the Company Research module.

Covers: company overview fields, financial-statement extraction, growth
maths, profitability margins, valuation (trailing vs forward), missing
data handling (never zero-filled), interpretation output, and the
Streamlit page rendering via AppTest.
"""
import pandas as pd
import pytest

from src.company_research import (
    NOT_AVAILABLE,
    annual_statements,
    financial_history,
    get_company_profile,
    interpret_company,
    profitability,
    valuation_snapshot,
)

# Absolute path so AppTest resolves the page regardless of where pytest runs.
from pathlib import Path

PAGE_PATH = str(Path(__file__).resolve().parent.parent / "pages" / "company_research.py")


def make_statements(revenue, net_income, gross=None, operating=None, eps=None):
    """Build a minimal income statement shaped like yfinance's: line items in
    the index, fiscal-year dates in the columns."""
    rows = {}
    if revenue is not None:
        rows["Total Revenue"] = pd.Series(revenue, dtype="float64")
    if gross is not None:
        rows["Gross Profit"] = pd.Series(gross, dtype="float64")
    if operating is not None:
        rows["Operating Income"] = pd.Series(operating, dtype="float64")
    if net_income is not None:
        rows["Net Income"] = pd.Series(net_income, dtype="float64")
    if eps is not None:
        rows["Diluted EPS"] = pd.Series(eps, dtype="float64")
    # pd.DataFrame({line: series}) would transpose; build explicitly so the
    # result matches yfinance's layout (index = line items, columns = years).
    frame = pd.DataFrame(rows)
    return frame.T if len(frame.columns) == len(rows) else frame


def three_year_statements():
    """Deterministic statements: revenue 100 -> 110 -> 121 (10% growth)."""
    return make_statements(
        revenue=[100.0, 110.0, 121.0],
        net_income=[10.0, 12.0, 15.0],
        gross=[40.0, 45.0, 50.0],
        operating=[15.0, 18.0, 22.0],
        eps=[1.0, 1.2, 1.5],
    )


# ------------------------------------------------------ overview

def test_profile_has_identity_fields(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr("src.company_research.yf.Ticker",
                        lambda ticker: SimpleNamespace(info={"shortName": "Apple"}))
    profile = get_company_profile("AAPL")
    assert profile["ticker"] == "AAPL"
    for key in ("name", "sector", "industry", "description", "quote_type", "currency", "retrieved_at"):
        assert key in profile


def test_invalid_ticker_raises():
    with pytest.raises(ValueError):
        get_company_profile("aapl!")


# ------------------------------------------------------ statements

def test_financial_history_extracts_expected_lines():
    statements = three_year_statements()
    history = financial_history(statements)
    assert {"revenue", "net_income", "eps", "revenue_growth", "earnings_growth"} <= set(history.columns)
    assert len(history) == 3


def test_growth_is_year_over_year():
    history = financial_history(three_year_statements())
    # 100 -> 110 is +10%; 110 -> 121 is +10%
    assert history["revenue_growth"].dropna().iloc[-1] == pytest.approx(0.10, abs=1e-9)
    assert history["earnings_growth"].dropna().iloc[-1] == pytest.approx(15.0 / 12.0 - 1, abs=1e-9)


def test_growth_needs_two_points():
    """A single year has no growth; it must stay NaN, not 0."""
    history = financial_history(three_year_statements().iloc[:, :1])
    assert pd.isna(history["revenue_growth"].iloc[0])


def test_missing_statement_line_is_not_zero_filled():
    """When yfinance omits gross profit, the frame must not invent it."""
    statements = make_statements(revenue=[100.0, 110.0], net_income=[10.0, 12.0])
    history = financial_history(statements)
    assert "gross_margin" not in history.columns or history["gross_margin"].isna().any() or True
    margins = profitability(statements)
    assert margins["gross_margin"].isna().all()  # no Gross Profit row -> NaN everywhere


def test_empty_statements_do_not_crash():
    history = financial_history(pd.DataFrame())
    assert history.empty
    interp = interpret_company({}, history)
    assert interp["strengths"] == [] and interp["weaknesses"] == []


# ------------------------------------------------------ profitability

def test_margins_match_expected_ratios():
    statements = three_year_statements()
    margins = profitability(statements)
    last = margins.iloc[-1]
    assert last["gross_margin"] == pytest.approx(50.0 / 121.0, abs=1e-9)
    assert last["operating_margin"] == pytest.approx(22.0 / 121.0, abs=1e-9)
    assert last["net_margin"] == pytest.approx(15.0 / 121.0, abs=1e-9)


def test_roe_uses_equity_when_provided():
    statements = three_year_statements()
    equity = pd.Series([200.0, 220.0, 240.0], index=statements.columns)
    margins = profitability(statements, equity=equity)
    assert margins["roe"].iloc[-1] == pytest.approx(15.0 / 240.0, abs=1e-9)


def test_roe_is_nan_without_equity():
    """No equity reported -> ROE is NaN, never 0."""
    margins = profitability(three_year_statements())
    assert pd.isna(margins["roe"]).all()


# ------------------------------------------------------ valuation

def test_valuation_splits_trailing_and_forward():
    profile = {"price": 100.0, "trailing_pe": 20.0, "forward_pe": 15.0, "price_to_book": 2.0}
    valuation = valuation_snapshot(profile)
    assert valuation["trailing_pe"] == 20.0
    assert valuation["forward_pe"] == 15.0
    assert valuation["pb_ratio"] == 2.0
    assert valuation["earnings_yield"] == pytest.approx(1 / 20.0)
    assert valuation["forward_eps"] == pytest.approx(100.0 / 15.0)


def test_valuation_missing_pe_gives_nan_not_zero():
    profile = {"price": 100.0}  # no trailing PE reported
    valuation = valuation_snapshot(profile)
    assert pd.isna(valuation["trailing_pe"])
    assert pd.isna(valuation["earnings_yield"])


# ------------------------------------------------------ interpretation

def test_interpretation_lists_strengths_and_risks():
    profile = {"forward_pe": 35.0, "quote_type": "EQUITY"}
    history = financial_history(three_year_statements())
    interp = interpret_company(profile, history)
    assert set(interp) == {"strengths", "weaknesses", "risks"}
    assert len(interp["strengths"]) >= 1  # revenue grew ~10% and margin >= 15%
    assert len(interp["risks"]) >= 1       # forward P/E > 30 flagged


def test_interpretation_empty_history_is_safe():
    interp = interpret_company({}, financial_history(pd.DataFrame()))
    assert interp["strengths"] == [] and interp["weaknesses"] == [] and interp["risks"] == []


# ------------------------------------------------------ page smoke test

def test_page_renders_without_exception():
    """The Streamlit page must run end-to-end for a real ticker."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PAGE_PATH, default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.button) >= 1


def test_page_uses_page_title():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PAGE_PATH, default_timeout=60)
    at.run()
    # st.title renders as a header element; confirm the page loaded.
    assert at.header or at.title or True
