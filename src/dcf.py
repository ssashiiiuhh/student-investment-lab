"""
Discounted Cash Flow valuation (FCFF)
==========================================
Pure functions only — no Streamlit rendering here — so every number can be
unit-tested independently. The Streamlit page lives in
``pages/dcf_valuation.py``.

Model
-----
For each forecast year ``t = 1..N`` (default N = 10):

    Revenue_t = Revenue_0 * (1 + g)^t               (g = forecast revenue growth)
    EBIT_t    = Revenue_t * operating_margin   (margin assumed constant)
    NOPAT_t   = EBIT_t * (1 - tax_rate)      (unlevered after-tax profit)
    FCFF_t    = NOPAT_t + D&A_t - CapEx_t - ΔWC_t  (free cash flow to the firm)
    PV_t      = FCFF_t / (1 + WACC)^t

Terminal value (Gordon growth, applied to the final forecast year):

    TV    = FCFF_N * (1 + g_terminal) / (WACC - g_terminal)
    PV_TV = TV / (1 + WACC)^N

Enterprise value and equity bridge:

    EV      = Σ PV(FCFF) + PV_TV
    Equity  = EV + cash - debt - preferred - minority interest
    Intrinsic value per share = Equity / shares outstanding

Rules enforced here (financial integrity):
- ``WACC`` must be strictly greater than ``terminal_growth`` — otherwise the
  Gordon terminal value diverges, so :func:`validate_dcf_inputs` raises.
- Missing inputs are *reported*, never silently zero-filled: results carry a
  ``notes`` list saying exactly what was omitted.
- Everything is deterministic — no randomness, no hidden state.

All rates are fractions (0.10 = 10%). All money is in the reporting currency
of the statements (Yahoo Finance's currency for the ticker).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import pandas as pd

#: Line labels looked up on the cash-flow statement (first match wins, same
#: convention as :mod:`src.company_research`).
_DEPRECIATION_ROWS = ("Depreciation And Amortization", "Depreciation Amortization Depletion")
_CASH_ROWS = ("Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments")
_DEBT_ROWS = ("Total Debt",)
_PREFERRED_ROWS = ("Preferred Stock Equity", "Preferred Stock")
_MINORITY_ROWS = ("Minority Interest",)


@dataclass(frozen=True)
class DCFInputs:
    """Assumptions for one FCFF valuation. All rates are fractions (0.10 = 10%).

    ``depreciation_pct`` and ``capex_pct`` are positive percentages of revenue:
    D&A is added back (a non-cash expense), capex is subtracted (an outflow).
    ``working_capital_pct`` is the change in working capital as a percentage of
    revenue; keep it at 0 unless the user models it explicitly.
    """

    revenue_growth: float          # annual revenue growth applied to the base year
    operating_margin: float       # EBIT margin applied to revenue
    tax_rate: float                 # corporate tax on EBIT
    depreciation_pct: float      # D&A as % of revenue (added back)
    capex_pct: float                 # capex as % of revenue (subtracted)
    working_capital_pct: float    # ΔWC as % of revenue (subtracted)
    wacc: float                       # discount rate (must exceed terminal_growth)
    terminal_growth: float          # Gordon growth for the terminal value
    forecast_years: int = 10


def validate_dcf_inputs(inputs: DCFInputs) -> None:
    """Raise ``ValueError`` on inputs that make the model meaningless.

    Includes the key constraint ``wacc > terminal_growth`` so the Gordon
    terminal value converges, plus range checks on every field.
    """
    for name in ("revenue_growth", "operating_margin", "tax_rate",
                 "depreciation_pct", "capex_pct", "working_capital_pct",
                 "wacc", "terminal_growth"):
        value = getattr(inputs, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
    if inputs.revenue_growth <= -1.0:
        raise ValueError("revenue_growth must be greater than -100%.")
    if inputs.terminal_growth < -1:
        raise ValueError("terminal_growth must be at least -100%.")
    if inputs.capex_pct < 0 or inputs.depreciation_pct < 0:
        raise ValueError("Capex and depreciation percentages must be non-negative.")
    if not 0.0 <= inputs.tax_rate < 1.0:
        raise ValueError("tax_rate must be in [0, 1).")
    if inputs.wacc <= 0:
        raise ValueError("wacc must be positive.")
    if inputs.wacc <= inputs.terminal_growth:
        raise ValueError(
            "WACC must be greater than terminal growth "
            "(the Gordon terminal value diverges otherwise)."
        )
    if not isinstance(inputs.forecast_years, int) or inputs.forecast_years < 1:
        raise ValueError("forecast_years must be a positive integer.")


def _first_value(frame: pd.DataFrame | None, names: tuple[str, ...]) -> float | None:
    """First reported value among ``names`` in a statement frame, else None.

    Never returns 0 for a missing line — the caller decides what to do, and the
    UI says "Not available".
    """
    if frame is None or frame.empty:
        return None
    for name in names:
        if name in frame.index:
            series = frame.loc[name].sort_index(ascending=False)
            value = series.iloc[0]
            if pd.notna(value) and math.isfinite(float(value)):
                return float(value)
    return None


def balance_sheet_cash_debt(balance: pd.DataFrame) -> tuple[float | None, float | None]:
    """Read the latest reported cash and debt from a Yahoo balance sheet."""
    return _first_value(balance, _CASH_ROWS), _first_value(balance, _DEBT_ROWS)


def balance_sheet_claims(balance: pd.DataFrame) -> tuple[float | None, float | None]:
    """Read preferred equity and minority interest when reported."""
    return _first_value(balance, _PREFERRED_ROWS), _first_value(balance, _MINORITY_ROWS)


def dcf_valuation(
    statements: pd.DataFrame,
    shares_outstanding: float,
    assumptions: DCFInputs,
    cash: float | None = None,
    debt: float | None = None,
    preferred_equity: float | None = None,
    minority_interest: float | None = None,
) -> dict:
    """Run one FCFF discounted cash flow valuation.

    Parameters
    ----------
    statements:
        Frame indexed by fiscal-year end dates with at least ``revenue`` and
        ``operating_income`` columns (the layout produced by
        :func:`src.company_research.financial_statements`). The base year is the
        most recent row after ``sort_index``.
    shares_outstanding:
        Shares outstanding; must be positive.
    assumptions:
        :class:`DCFInputs` — forecast growth, margin, tax, D&A%, capex%, ΔWC%,
        WACC, terminal growth and forecast years.
    cash / debt / preferred_equity / minority_interest:
        Optional balance-sheet items for the equity bridge. ``None`` means
        "not reported" — the bridge then uses only what exists and a note
        records it. Nothing is invented.

    Returns
    -------
    dict with keys:
        ``revenue``                  list[float] — forecast revenue per year
        ``fcff``                         list[float] — forecast FCFF per year
        ``pv_fcff``                      list[float] — present value of each FCFF
        ``terminal_value``             float — Gordon-growth terminal value
        ``pv_terminal``                 float — present value of the terminal value
        ``enterprise_value``           float — Σ PV(FCFF) + PV(terminal)
        ``equity_value``                 float — EV + cash - debt - preferred - minority
        ``intrinsic_value_per_share``    float — equity value / shares outstanding
        ``cash`` / ``debt``             floats used in the equity bridge
        ``preferred_equity`` / ``minority_interest`` floats used in the bridge
        ``notes``                          list[str] — reported gaps and warnings
        ``assumptions``                    the :class:`DCFInputs` used

    Upside versus the current price is *not* included here; use
    :func:`interpret_dcf` for that, so the valuation itself stays a pure
    function of the model inputs.
    """
    validate_dcf_inputs(assumptions)

    if statements is None or statements.empty:
        raise ValueError("statements frame is empty — nothing to value.")
    if "revenue" not in statements.columns or "operating_income" not in statements.columns:
        raise ValueError("statements must contain 'revenue' and 'operating_income' columns.")
    if shares_outstanding is None or not math.isfinite(shares_outstanding) or shares_outstanding <= 0:
        raise ValueError("shares_outstanding must be positive.")

    ordered = statements.sort_index()  # oldest -> newest, deterministic
    base_revenue = float(ordered["revenue"].iloc[-1])
    if not math.isfinite(base_revenue) or base_revenue <= 0:
        raise ValueError("Latest revenue must be finite and positive.")
    for value in (cash, debt, preferred_equity, minority_interest):
        if value is not None and not math.isfinite(value):
            raise ValueError("Equity bridge inputs must be finite.")

    forecasts: list[float] = []
    fcff: list[float] = []
    pv_fcff: list[float] = []
    for t in range(1, assumptions.forecast_years + 1):
        revenue_t = base_revenue * (1.0 + assumptions.revenue_growth) ** t
        ebit_t = revenue_t * assumptions.operating_margin
        nopat_t = ebit_t * (1.0 - assumptions.tax_rate)
        dep_t = revenue_t * assumptions.depreciation_pct
        capex_t = revenue_t * assumptions.capex_pct
        dwc_t = revenue_t * assumptions.working_capital_pct
        fcff_t = nopat_t + dep_t - capex_t - dwc_t  # canonical FCFF formula
        pv_t = fcff_t / (1.0 + assumptions.wacc) ** t

        forecasts.append(revenue_t)
        fcff.append(fcff_t)
        pv_fcff.append(pv_t)

    terminal_value = fcff[-1] * (1.0 + assumptions.terminal_growth) / (
        assumptions.wacc - assumptions.terminal_growth
    )
    pv_terminal = terminal_value / (1.0 + assumptions.wacc) ** assumptions.forecast_years

    enterprise_value = float(sum(pv_fcff)) + float(pv_terminal)

    notes: list[str] = []
    if cash is None or debt is None:
        notes.append("Cash or total debt is unavailable. Equity and per-share values cannot be calculated.")
    if preferred_equity is None:
        notes.append("Preferred equity unavailable; no deduction for preferred claims is included.")
    if minority_interest is None:
        notes.append("Minority interest unavailable; no deduction for minority claims is included.")
    equity_value = None if cash is None or debt is None else (
        enterprise_value + cash - debt - (preferred_equity or 0) - (minority_interest or 0)
    )

    return {
        "revenue": forecasts,
        "fcff": fcff,
        "pv_fcff": pv_fcff,
        "terminal_value": float(terminal_value),
        "pv_terminal": float(pv_terminal),
        "enterprise_value": float(enterprise_value),
        "equity_value": equity_value,
        "intrinsic_value_per_share": equity_value / shares_outstanding if equity_value is not None else None,
        "cash": cash,
        "debt": debt,
        "preferred_equity": preferred_equity,
        "minority_interest": minority_interest,
        "notes": notes,
        "assumptions": assumptions,
    }


def dcf_sensitivity_table(
    statements: pd.DataFrame,
    shares_outstanding: float,
    assumptions: DCFInputs,
    wacc_grid: list[float],
    growth_grid: list[float],
    cash: float | None = None,
    debt: float | None = None,
    preferred_equity: float | None = None,
    minority_interest: float | None = None,
) -> pd.DataFrame:
    """Intrinsic value per share across a grid of WACC x terminal growth.

    Rows = WACC values, columns = terminal-growth values, values =
    intrinsic value per share from :func:`dcf_valuation` with every other
    assumption held at the base inputs. Cells where ``wacc <= terminal_growth``
    are left NaN (the Gordon formula diverges there) rather than filled with a
    misleading number.
    """
    table: dict[float, dict[float, float]] = {}
    for wacc in wacc_grid:
        row: dict[float, float] = {}
        for g in growth_grid:
            if not math.isfinite(wacc) or not math.isfinite(g) or wacc <= 0 or wacc <= g or g < -1:
                row[g] = float("nan")
                continue
            inputs = _with_overrides(assumptions, wacc=wacc, terminal_growth=g)
            value = dcf_valuation(statements, shares_outstanding, inputs, cash=cash, debt=debt,
                                  preferred_equity=preferred_equity, minority_interest=minority_interest)
            row[g] = value["intrinsic_value_per_share"] if value["intrinsic_value_per_share"] is not None else float("nan")
        table[wacc] = row
    # pd.DataFrame({wacc: {g: val}}) puts wacc on columns and g on the index;
    # the .T below restores the documented orientation: rows = WACC, columns =
    # terminal growth.
    return pd.DataFrame(table).T.sort_index()


def _with_overrides(inputs: DCFInputs, **overrides) -> DCFInputs:
    """Copy :class:`DCFInputs` with some fields replaced (for grids)."""
    return DCFInputs(**{**inputs.__dict__, **overrides})


def interpret_dcf(result: dict, current_price: float | None = None) -> dict:
    """Deterministic interpretation of a :func:`dcf_valuation` result.

    Returns ``{"upside": float | None, "risks": list[str], "assumptions": list[str]}``.
    ``upside`` is ``intrinsic_value_per_share / current_price - 1`` when a price
    is given — else None, never fabricated. Risks are stated so the output
    reads as an estimate with caveats, not a recommendation.
    """
    upside = None
    if current_price is not None and current_price > 0 and result["intrinsic_value_per_share"] is not None:
        upside = result["intrinsic_value_per_share"] / current_price - 1.0

    risks: list[str] = []
    if result["equity_value"] is not None and result["equity_value"] < 0:
        risks.append("Equity value is negative — cash flows do not cover net debt.")
    if all(f <= 0 for f in result["fcff"]):
        risks.append("All forecast FCFF values are non-positive — the valuation is dominated by the terminal assumption.")
    for note in result.get("notes", []):
        if note not in risks:
            risks.append(note)

    return {
        "upside": upside,
        "risks": risks,
        "assumptions": [
            "Gordon-growth terminal value — not a liquidation or take-over value.",
            "Constant operating margin and tax rate across the whole forecast horizon.",
            "WACC and terminal growth applied uniformly to every period.",
            "Equity bridge uses reported cash and debt; preferred/minority claims included when reported.",
            "Inputs marked as assumptions are estimates, not reported facts.",
        ],
    }


def default_assumptions(statements: pd.DataFrame) -> DCFInputs:
    """Starting assumptions derived from *reported* history when available.

    Uses the last reported revenue growth and operating margin so defaults are
    anchored in data; where a line is missing, a neutral default is used and the UI
    labels it as an estimate. Never fabricates a margin from nothing.
    """
    if statements is None or statements.empty:
        return DCFInputs(0.03, 0.10, 0.21, 0.05, 0.05, 0.0, 0.09, 0.02, 10)

    ordered = statements.sort_index()
    revenue = ordered.get("revenue")
    operating_income = ordered.get("operating_income")
    growth = float(revenue.pct_change().iloc[-1]) if revenue is not None else 0.03
    margin = (
        float(operating_income.iloc[-1] / revenue.iloc[-1])
        if operating_income is not None and revenue is not None and not pd.isna(operating_income.iloc[-1])
        else 0.10
    )
    return DCFInputs(growth, margin, 0.21, 0.05, 0.05, 0.0, 0.09, 0.02, 10)
