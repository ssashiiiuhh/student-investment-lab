"""
DCF valuation page
===================
Streamlit page for the FCFF discounted cash flow valuation. Run the app
normally:

    streamlit run app.py

and pick "DCF valuation" from the sidebar (Streamlit discovers pages in
``pages/`` automatically).

All maths lives in ``src/dcf.py`` (pure functions) and ``src/charts.py``;
this file only arranges the controls and renders the output. The AI
research assistant is deliberately NOT implemented here yet.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import dcf_equity_bridge_chart, dcf_value_chart
from src.company_research import annual_balance_sheet, financial_statements, get_company_profile
from src.dcf import (
    DCFInputs, balance_sheet_cash_debt, balance_sheet_claims, dcf_sensitivity_table,
    dcf_valuation, interpret_dcf,
)
from src.market_data import validate_ticker

st.set_page_config(page_title="DCF Valuation", layout="wide")
st.title("Discounted Cash Flow valuation (FCFF)")
st.caption(
    "Estimate intrinsic equity value from free cash flow to the firm. "
    "Inputs below marked *estimate* are assumptions — the model does not "
    "know the future. Missing inputs are shown as unavailable, never "
    "zero-filled."
)

# ----------------------------- Controls -------------------------------
col_ticker = st.container()
with col_ticker:
    ticker_input = st.text_input("Ticker", value="AAPL", help="e.g. AAPL, MSFT, KO")

col_g = st.columns(3)
with col_g[0]:
    growth_input = st.number_input(
        "Revenue growth (forecast, annual)", min_value=-0.5, max_value=0.5, value=0.05, step=0.01,
        help="Applied to revenue every forecast year. Estimate — the model assumes it persists.")
with col_g[1]:
    margin_input = st.number_input(
        "Operating margin (EBIT margin)", min_value=0.0, max_value=0.9, value=0.15, step=0.01,
        help="EBIT as a fraction of revenue.")
with col_g[2]:
    tax_input = st.number_input(
        "Tax rate", min_value=0.0, max_value=0.6, value=0.21, step=0.01,
        help="Corporate tax applied to EBIT.")

col_f = st.columns(3)
with col_f[0]:
    dep_input = st.number_input(
        "D&A (% of revenue)", min_value=0.0, max_value=0.5, value=0.05, step=0.01,
        help="Depreciation & amortisation as a fraction of revenue (added back).")
with col_f[1]:
    capex_input = st.number_input(
        "Capex (% of revenue)", min_value=0.0, max_value=0.5, value=0.05, step=0.01,
        help="Capital expenditure as a fraction of revenue (subtracted).")
with col_f[2]:
    wc_input = st.number_input(
        "Δ working capital (% of revenue)", min_value=-0.2, max_value=0.2, value=0.0, step=0.01,
        help="Change in working capital as a fraction of revenue (subtracted).")

col_d = st.columns(3)
with col_d[0]:
    wacc_input = st.number_input(
        "WACC", min_value=0.01, max_value=0.30, value=0.09, step=0.005,
        help="Discount rate. Must be greater than terminal growth.")
with col_d[1]:
    terminal_growth_input = st.number_input(
        "Terminal growth", min_value=-0.1, max_value=0.1, value=0.02, step=0.005,
        help="Gordon growth rate applied after the explicit forecast window.")
with col_d[2]:
    years_input = st.number_input(
        "Forecast years", min_value=1, max_value=30, value=10, step=1,
        help="How many explicit forecast years before the terminal value.")

run = st.button("Run DCF", type="primary")

if not ticker_input.strip():
    st.info("Enter a ticker symbol above to begin.")
    st.stop()

if run:
    try:
        ticker = validate_ticker(ticker_input)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    try:
        statements = financial_statements(ticker)
        balance = annual_balance_sheet(ticker)
        profile = get_company_profile(ticker)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    # Cash / debt from the balance sheet when reported; None means "not
    # available" and is handled by dcf_valuation (never zero-filled silently).
    cash, debt = balance_sheet_cash_debt(balance)
    preferred, minority = balance_sheet_claims(balance)

    shares = profile.get("shares_outstanding")
    price = profile.get("price")

    assumptions = DCFInputs(
        revenue_growth=growth_input,
        operating_margin=margin_input,
        tax_rate=tax_input,
        depreciation_pct=dep_input,
        capex_pct=capex_input,
        working_capital_pct=wc_input,
        wacc=wacc_input,
        terminal_growth=terminal_growth_input,
        forecast_years=int(years_input),
    )

    try:
        result = dcf_valuation(statements, shares, assumptions, cash=cash, debt=debt,
                               preferred_equity=preferred, minority_interest=minority)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    interpretation = interpret_dcf(result, price)
    currency = profile.get("currency") or "reporting currency"

    # ------------------- Headline metrics ---------------------
    st.subheader(f"{ticker} — intrinsic value estimate")
    m1, m2, m3, m4 = st.columns(4)
    per_share = result["intrinsic_value_per_share"]
    m1.metric("Intrinsic value / share", f"{per_share:.2f}" if per_share is not None else "Not available")
    for note in result["notes"]:
        st.warning(note)
    m2.metric("Current price", f"{price:.2f}" if price else "Not available")
    if interpretation["upside"] is not None:
        m3.metric("Implied upside / (downside)", f"{interpretation['upside']:+.1%}")
    else:
        m3.metric("Implied upside / (downside)", "Not available")
    m4.metric("Enterprise value", f"{result['enterprise_value']:,.0f}")

    # ------------------- Historical inputs used -------
    st.markdown("**Historical inputs used (reported figures):**")
    hist_rows = {
        "Revenue": statements["revenue"].iloc[-1] if "revenue" in statements.columns else None,
        "EBIT": statements["operating_income"].iloc[-1] if "operating_income" in statements.columns else None,
        "Cash": cash,
        "Debt": debt,
        "Preferred equity": preferred,
        "Minority interest": minority,
        "Shares outstanding": shares,
    }
    st.table(
        pd.DataFrame(
            [
                {"Input": k, "Value": ("{:,}".format(v) if v is not None else "Not available")}
                for k, v in hist_rows.items()
            ]
        )
    )

    # ------------------- Assumptions table --------------
    st.markdown("**Forecast assumptions (user-set — treat as estimates):**")
    st.table(
        pd.DataFrame(
            [
                {"Assumption": "Revenue growth", "Value": f"{growth_input:+.1%}"},
                {"Assumption": "Operating margin", "Value": f"{margin_input:.1%}"},
                {"Assumption": "Tax rate", "Value": f"{tax_input:.1%}"},
                {"Assumption": "D&A % of revenue", "Value": f"{dep_input:.1%}"},
                {"Assumption": "Capex % of revenue", "Value": f"{capex_input:.1%}"},
                {"Assumption": "Δ working capital", "Value": f"{wc_input:+.1%}"},
                {"Assumption": "WACC", "Value": f"{wacc_input:.1%}"},
                {"Assumption": "Terminal growth", "Value": f"{terminal_growth_input:.1%}"},
                {"Assumption": "Forecast years", "Value": str(int(years_input))},
            ]
        )
    )

    # ------------------- Sensitivity table ---------------
    st.subheader("Sensitivity: intrinsic value per share")
    st.caption(
        "Intrinsic value per share across WACC x terminal growth. Cells where "
        "WACC <= terminal growth are left blank — the Gordon formula "
        "diverges there, so they are not shown rather than misleading."
    )
    wacc_grid = [wacc_input - 0.02, wacc_input - 0.01, wacc_input, wacc_input + 0.01, wacc_input + 0.02]
    growth_grid = [terminal_growth_input - 0.01, terminal_growth_input, terminal_growth_input + 0.01]
    sensitivity = dcf_sensitivity_table(statements, shares, assumptions, wacc_grid, growth_grid,
                                        cash=cash, debt=debt, preferred_equity=preferred,
                                        minority_interest=minority)
    st.dataframe(
        sensitivity.style.format("{:,.2f}"),
        use_container_width=True,
    )

    # ------------------- Valuation breakdown ---------
    st.subheader("Valuation breakdown")
    b1, b2 = st.columns(2)
    if per_share is not None:
        with b1:
            st.plotly_chart(dcf_value_chart(result, currency=currency), use_container_width=True)
        with b2:
            st.plotly_chart(dcf_equity_bridge_chart(result, currency=currency), use_container_width=True)

    # ------------------- Interpretation ---------------
    st.subheader("What this means")
    if interpretation["upside"] is not None:
        direction = "above" if interpretation["upside"] > 0 else "below"
        st.write(
            f"The model values {ticker} at {result['intrinsic_value_per_share']:.2f} per share, "
            f"{abs(interpretation['upside']):.1%} {direction} today's price."
        )
    else:
        st.caption("Current price unavailable — upside not computed.")
    if interpretation["risks"]:
        st.write("**Risks / caveats:**")
        for note in interpretation["risks"]:
            st.write(f"- {note}")
    st.caption(
        "Limitations of DCF: it values the whole firm from projected cash flows, "
        "so it is sensitive to the growth and discount assumptions above; the terminal "
        "value often dominates the estimate; and it says nothing about relative "
        "merits versus other companies. Treat the output as an estimate, not a "
        "guaranteed fair value or a recommendation."
    )
