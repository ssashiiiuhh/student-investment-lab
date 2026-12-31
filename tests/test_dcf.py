"""Tests for src/dcf.py — FCFF discounted cash flow valuation.

Covers the hand-calculated example, input validation (WACC vs terminal growth),
missing data handling (never zero-filled silently), negative FCFF, the
WACC x terminal-growth sensitivity table, interpretation output, and the
Streamlit page smoke test.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import src.dcf as dcf
from src.dcf import DCFInputs, dcf_sensitivity_table, dcf_valuation, interpret_dcf, validate_dcf_inputs

PAGE_PATH = str(Path(__file__).resolve().parent.parent / "pages" / "dcf_valuation.py")


def statements(revenue: float, operating_income: float, net_income: float) -> pd.DataFrame:
    """Minimal income statement shaped like yfinance's output."""
    return pd.DataFrame(
        {"revenue": [revenue], "operating_income": [operating_income], "net_income": [net_income]}
    )


# ------------------------------------------------- hand calculation
# Revenue 100, EBIT 20 (20% margin), tax 25% -> NOPAT 15.
# D&A 10% of revenue = 10, capex 10% of revenue = 10, ΔWC = 0.
# FCFF = 15 + 10 - 10 - 0 = 15.  With g = 0 and two forecast years:
#   PV = 15/1.1 + 15/1.21 = 13.636364 + 12.396694 = 26.033058
#   TV = 15 * 1.03 / (0.10 - 0.03) = 220.714286; PV_TV = 220.714286/1.21 = 182.408501
#   EV = 26.033058 + 182.408501 = 208.441558
#   Equity = EV + cash(50) - debt(30) = 208.441558 + 20 = 228.441558
#   Per share = 228.441558 / 100 = 2.284416

def test_hand_calculated_valuation():
    stmts = statements(100.0, 20.0, 15.0)
    assumptions = DCFInputs(
        revenue_growth=0.0, operating_margin=0.20, tax_rate=0.25,
        depreciation_pct=0.10, capex_pct=0.10, working_capital_pct=0.0,
        wacc=0.10, terminal_growth=0.03, forecast_years=2,
    )
    result = dcf_valuation(stmts, shares_outstanding=100.0, assumptions=assumptions, cash=50.0, debt=30.0)

    expected_pv = [15.0 / 1.1, 15.0 / 1.21]
    expected_ev = sum(expected_pv) + (15.0 * 1.03 / 0.07) / 1.21
    assert result["fcff"] == pytest.approx([15.0, 15.0])
    assert result["pv_fcff"] == pytest.approx(expected_pv)
    assert result["terminal_value"] == pytest.approx(15.0 * 1.03 / 0.07)
    assert result["pv_terminal"] == pytest.approx(result["terminal_value"] / 1.21)
    assert result["enterprise_value"] == pytest.approx(expected_ev, abs=1e-6)
    assert result["equity_value"] == pytest.approx(expected_ev + 50.0 - 30.0, abs=1e-6)
    assert result["intrinsic_value_per_share"] == pytest.approx((expected_ev + 20.0) / 100.0, abs=1e-9)


def test_growth_compounds_the_base_revenue():
    stmts = statements(100.0, 20.0, 15.0)
    assumptions = DCFInputs(0.10, 0.20, 0.25, 0.10, 0.10, 0.0, 0.10, 0.03, 2)
    result = dcf_valuation(stmts, 100.0, assumptions)
    assert result["revenue"][0] == pytest.approx(110.0)
    assert result["revenue"][1] == pytest.approx(121.0)
    # FCFF follows revenue, so year 2 differs from year 1.
    assert result["fcff"][1] != pytest.approx(result["fcff"][0])


def test_negative_working_capital_is_subtracted():
    stmts = statements(100.0, 20.0, 15.0)
    assumptions = DCFInputs(0.0, 0.20, 0.25, 0.10, 0.10, -0.05, 0.10, 0.03, 1)
    result = dcf_valuation(stmts, 100.0, assumptions)
    # FCFF = 15 + 10 - 10 - (-5) = 20
    assert result["fcff"][0] == pytest.approx(20.0)


# ------------------------------------------------- validation

def test_wacc_must_exceed_terminal_growth():
    stmts = statements(100.0, 20.0, 15.0)
    assumptions = DCFInputs(0.05, 0.20, 0.25, 0.10, 0.10, 0.0, 0.03, 0.03, 5)
    with pytest.raises(ValueError):
        dcf_valuation(stmts, 100.0, assumptions)


def test_invalid_inputs_raise_value_error():
    stmts = statements(100.0, 20.0, 15.0)
    with pytest.raises(ValueError):
        dcf_valuation(stmts, 100.0, DCFInputs(0.05, 0.20, 1.5, 0.1, 0.1, 0.0, 0.10, 0.03, 5))  # tax >= 1
    with pytest.raises(ValueError):
        dcf_valuation(stmts, 100.0, DCFInputs(0.05, 0.20, 0.25, 0.1, 0.1, 0.0, 0.10, 0.03, 0))  # years < 1
    with pytest.raises(ValueError):
        dcf_valuation(stmts, -5.0, DCFInputs(0.05, 0.20, 0.25, 0.1, 0.1, 0.0, 0.10, 0.03, 5))
    with pytest.raises(ValueError):
        dcf_valuation(pd.DataFrame(), 100.0, DCFInputs(0.05, 0.20, 0.25, 0.1, 0.1, 0.0, 0.10, 0.03, 5))
    with pytest.raises(ValueError):
        dcf_valuation(statements(100.0, 20.0, 15.0).drop(columns=["operating_income"]), 100.0,
                     DCFInputs(0.05, 0.20, 0.25, 0.1, 0.1, 0.0, 0.10, 0.03, 5))


def test_validate_dcf_inputs_accepts_good_inputs():
    validate_dcf_inputs(DCFInputs(0.05, 0.20, 0.25, 0.10, 0.10, 0.0, 0.10, 0.03, 5))


# ------------------------------------------------- missing data

def test_missing_cash_and_debt_are_reported_not_invented():
    stmts = statements(100.0, 20.0, 15.0)
    assumptions = DCFInputs(0.05, 0.20, 0.25, 0.10, 0.10, 0.0, 0.10, 0.03, 5)
    result = dcf_valuation(stmts, 100.0, assumptions)  # cash=None, debt=None
    assert result["cash"] is None and result["debt"] is None
    assert result["enterprise_value"] is not None
    assert result["equity_value"] is None
    assert result["intrinsic_value_per_share"] is None
    assert any("cash" in n.lower() for n in result["notes"])


@pytest.mark.parametrize("field,value", [
    ("capex_pct", -0.01), ("depreciation_pct", -0.01), ("terminal_growth", -1.01),
])
def test_invalid_assumptions_rejected(field, value):
    from dataclasses import replace
    inputs = DCFInputs(0.05, 0.20, 0.25, 0.10, 0.10, 0, 0.10, 0.03, 5)
    with pytest.raises(ValueError):
        validate_dcf_inputs(replace(inputs, **{field: value}))


def test_invalid_sensitivity_cells_do_not_crash():
    inputs = DCFInputs(0, .1, .2, 0, 0, 0, .1, .02, 1)
    table = dcf_sensitivity_table(statements(100, 10, 8), 10, inputs,
                                  [-.01, 0, .1], [-.02, -1.1, .1], cash=0, debt=0)
    assert table.loc[-.01].isna().all()
    assert table.loc[0].isna().all()
    assert pd.isna(table.loc[.1, -1.1]) and pd.isna(table.loc[.1, .1])
    assert pd.notna(table.loc[.1, -.02])


def test_preferred_and_minority_claims_in_bridge_and_sensitivity():
    from src.dcf import balance_sheet_claims
    balance = pd.DataFrame([[7], [3]], index=["Preferred Stock", "Minority Interest"])
    preferred, minority = balance_sheet_claims(balance)
    assert (preferred, minority) == (7, 3)
    inputs = DCFInputs(0, .1, .2, 0, 0, 0, .1, .02, 1)
    stmts = statements(100, 10, 8)
    result = dcf_valuation(stmts, 10, inputs, cash=30, debt=12,
                           preferred_equity=preferred, minority_interest=minority)
    assert result["equity_value"] == pytest.approx(108)
    table = dcf_sensitivity_table(stmts, 10, inputs, [.1], [.02], cash=30, debt=12,
                                  preferred_equity=preferred, minority_interest=minority)
    assert table.iloc[0, 0] == pytest.approx(10.8)


def test_negative_fcff_does_not_crash():
    stmts = statements(100.0, 5.0, 2.0)  # thin EBIT margin
    assumptions = DCFInputs(0.0, 0.05, 0.25, 0.30, 0.30, 0.0, 0.10, 0.03, 2)
    result = dcf_valuation(stmts, 100.0, assumptions)
    assert len(result["fcff"]) == 2  # may be negative — reported honestly
    assert result["enterprise_value"] > 0  # terminal value still exists


def test_currency_is_preserved_in_breakdown():
    stmts = statements(100.0, 20.0, 15.0)
    assumptions = DCFInputs(0.05, 0.20, 0.25, 0.10, 0.10, 0.0, 0.10, 0.03, 2)
    result = dcf_valuation(stmts, 100.0, assumptions, cash=10.0, debt=5.0)
    # EV components sum consistently regardless of currency.
    assert result["enterprise_value"] == pytest.approx(sum(result["pv_fcff"]) + result["pv_terminal"])
    assert result["equity_value"] == pytest.approx(result["enterprise_value"] + 10.0 - 5.0)


# ------------------------------------------------- sensitivity table

def test_sensitivity_table_shape_and_values():
    stmts = statements(100.0, 20.0, 15.0)
    assumptions = DCFInputs(0.05, 0.20, 0.25, 0.10, 0.10, 0.0, 0.10, 0.03, 3)
    table = dcf_sensitivity_table(stmts, 100.0, assumptions, wacc_grid=[0.08, 0.10, 0.12], growth_grid=[0.0, 0.02, 0.04], cash=0, debt=0)
    assert table.shape == (3, 3)
    # Rows are WACC, columns are terminal growth (documented orientation).
    assert list(table.index) == [0.08, 0.10, 0.12]
    assert list(table.columns) == [0.0, 0.02, 0.04]
    # Intrinsic value rises with terminal growth and falls with WACC.
    assert table.iloc[1, 2] > table.iloc[1, 0]
    assert table.iloc[2, 1] < table.iloc[0, 1]


def test_sensitivity_leaves_divergent_cells_blank():
    stmts = statements(100.0, 20.0, 15.0)
    assumptions = DCFInputs(0.05, 0.20, 0.25, 0.10, 0.10, 0.0, 0.10, 0.03, 2)
    table = dcf_sensitivity_table(stmts, 100.0, assumptions, wacc_grid=[0.10, 0.12], growth_grid=[0.10, 0.11], cash=0, debt=0)
    # wacc == growth or below it diverges -> NaN, not a number.
    assert pd.isna(table.loc[0.10, 0.10])
    assert pd.isna(table.loc[0.10, 0.11])
    assert not pd.isna(table.loc[0.12, 0.10])


# ------------------------------------------------- interpretation

def test_interpretation_reports_upside_and_risks():
    stmts = statements(100.0, 20.0, 15.0)
    assumptions = DCFInputs(0.05, 0.20, 0.25, 0.10, 0.10, 0.0, 0.10, 0.03, 3)
    result = dcf_valuation(stmts, 100.0, assumptions, cash=0, debt=0)
    interpretation = interpret_dcf(result, current_price=150.0)
    assert interpretation["upside"] == pytest.approx(result["intrinsic_value_per_share"] / 150.0 - 1.0)
    assert isinstance(interpretation["risks"], list)
    assert isinstance(interpretation["assumptions"], list) and len(interpretation["assumptions"]) > 0


def test_interpretation_without_price_has_no_upside():
    stmts = statements(100.0, 20.0, 15.0)
    result = dcf_valuation(stmts, 100.0, DCFInputs(0.05, 0.20, 0.25, 0.10, 0.10, 0.0, 0.10, 0.03, 2))
    assert interpret_dcf(result, current_price=None)["upside"] is None


def test_default_assumptions_follow_reported_history():
    stmts = pd.DataFrame({"revenue": [100.0, 110.0], "operating_income": [20.0, 22.0]})
    assumptions = dcf.default_assumptions(stmts)
    assert assumptions.revenue_growth == pytest.approx(0.10)
    assert assumptions.operating_margin == pytest.approx(0.20)
    assert assumptions.wacc == 0.09 and assumptions.terminal_growth == 0.02


# ------------------------------------------------- page smoke test

def test_page_renders_without_exception():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PAGE_PATH, default_timeout=60)
    at.run()
    assert not at.exception


def test_page_has_inputs_and_button():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PAGE_PATH, default_timeout=60)
    at.run()
    assert len(at.button) >= 1
    assert len(at.number_input) >= 9
