"""
Company Research page
=====================
Streamlit page for the Company Research feature. Run the app normally:

    streamlit run app.py

and pick "Company Research" from the sidebar (Streamlit discovers pages in
``pages/`` automatically).

All numbers live in ``src/company_research.py``; this file only arranges the
controls and renders the figures.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.company_research import (
    NOT_AVAILABLE,
    annual_balance_sheet,
    annual_statements,
    financial_history,
    financial_ratios,
    financial_statements,
    get_company_profile,
    interpret_company,
    profitability,
    ratio_explanations,
    valuation_snapshot,
)
from src.market_data import get_price_history_cached, validate_ticker
from src.charts import (
    company_price_chart,
    free_cash_flow_chart,
    margin_trend_chart,
    net_income_chart,
    ratio_comparison_chart,
    revenue_earnings_chart,
)

st.set_page_config(page_title="Company Research", layout="wide")
st.title("Company Research")
st.caption(
    "What does this company do, how much does it earn, and is it cheap or "
    "expensive? Values come from Yahoo Finance reported statements and "
    "analyst estimates; nothing is invented."
)

# ----------------------------- Controls -------------------------------
col_input, col_freq, col_period = st.columns([2, 1, 1])
with col_input:
    ticker_input = st.text_input("Ticker", value="AAPL", help="e.g. AAPL, MSFT, KO")
with col_freq:
    statement_frequency = st.selectbox(
        "Statements", ["Annual", "Quarterly"], index=0,
        help="Annual uses reported fiscal-year figures; Quarterly shows the "
        "last reported quarters so annual and quarterly data are never mixed.",
    )
with col_period:
    period = st.selectbox("Price period", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"], index=2)

analyse = st.button("Research company", type="primary")

if not ticker_input.strip():
    st.info("Enter a ticker symbol above to begin.")
    st.stop()

if analyse:
    try:
        ticker = validate_ticker(ticker_input)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    # --------------------- Data retrieval ------------------------
    try:
        profile = get_company_profile(ticker)
        prices = get_price_history_cached(ticker, period=period)
        statements = annual_statements(ticker)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    if isinstance(prices.columns, pd.MultiIndex):
        prices = prices["Close"]
        if isinstance(prices, pd.DataFrame):
            prices = prices.iloc[:, 0]

    history = financial_history(statements)
    equity = annual_balance_sheet(ticker).get("Stockholders Equity")
    margins = profitability(statements, equity=equity)
    valuation = valuation_snapshot(profile)
    interpretation = interpret_company(profile, history)

    # ------------------- Company overview -------------------
    st.header(profile["ticker"] + (" — " + profile["name"] if profile.get("name") else ""))
    ov1, ov2, ov3 = st.columns(3)
    ov1.metric("Sector", profile.get("sector") or NOT_AVAILABLE)
    ov2.metric("Industry", profile.get("industry") or NOT_AVAILABLE)
    ov3.metric("Quote type", profile.get("quote_type") or NOT_AVAILABLE)
    if profile.get("description"):
        with st.expander("Business description"):
            st.markdown(profile["description"])
    st.caption(
        f"Profile retrieved {profile['retrieved_at']}; reporting currency: "
        f"{profile.get('currency') or NOT_AVAILABLE}. Forward figures below are "
        "analyst consensus estimates, not reported results."
    )

    # ------------------- Charts ---------------------------
    ch1, ch2 = st.columns(2)
    with ch1:
        st.subheader("Share price history")
        st.plotly_chart(company_price_chart(prices, profile["ticker"]), use_container_width=True)
    with ch2:
        st.subheader("Revenue vs net income (reported annual)")
        st.plotly_chart(revenue_earnings_chart(history), use_container_width=True)

    st.subheader("Margin trends")
    st.plotly_chart(margin_trend_chart(margins), use_container_width=True)

    # ------------------- Financial statements ----------
    st.subheader("Annual financial statements")
    table = history[["revenue", "net_income", "eps", "revenue_growth", "earnings_growth"]].copy()
    st.dataframe(
        table.style.format({
            "revenue": "{:,.0f}",
            "net_income": "{:,.0f}",
            "eps": "{:,.2f}",
            "revenue_growth": "{:+.1%}",
            "earnings_growth": "{:+.1%}",
        }),
        use_container_width=True,
    )

    st.subheader("Profitability")
    st.dataframe(
        margins.style.format({"gross_margin": "{:.1%}", "operating_margin": "{:.1%}",
                              "net_margin": "{:.1%}", "roe": "{:.1%}"}),
        use_container_width=True,
    )

    st.caption(
        "Gross margin = gross profit / revenue. Operating margin = operating "
        "income / revenue. Net margin = net income / revenue. ROE = net income / "
        "shareholders' equity. Missing line items stay blank — they are not zero-filled."
    )

    # ------------------- Valuation ---------------------
    st.subheader("Valuation (trailing vs forward)")
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Trailing P/E", f"{valuation['trailing_pe']:.1f}" if valuation["trailing_pe"] else NOT_AVAILABLE,
              help="Price / last reported fiscal-year earnings.")
    v2.metric("Forward P/E", f"{valuation['forward_pe']:.1f}" if valuation["forward_pe"] else NOT_AVAILABLE,
              help="Analyst consensus estimate, not reported results.")
    v3.metric("P/B", f"{valuation['pb_ratio']:.2f}" if valuation["pb_ratio"] else NOT_AVAILABLE)
    v4.metric("Earnings yield", f"{valuation['earnings_yield']:.1%}" if valuation["earnings_yield"] else NOT_AVAILABLE,
              help="1 / trailing P/E — the earnings return implied by today's price.")

    # ------------------- Interpretation --------------
    st.subheader("What this means")
    for label, items in (("Strengths", interpretation["strengths"]),
                           ("Weaknesses", interpretation["weaknesses"]),
                           ("Risks", interpretation["risks"])):
        if items:
            st.markdown(f"**{label}:**")
            for note in items:
                st.write(f"- {note}")
        else:
            st.caption(f"{label}: not enough data to conclude.")

    # ---------------- Financial statements (FEATURE 1) ----------------
    st.divider()
    st.subheader("Financial statements")
    st.caption(
        "Annual reported figures from Yahoo Finance. Missing line items are "
        "shown blank — never zero-filled — so a gap means 'not reported', not 'zero'."
    )
    statements_frame = financial_statements(ticker, quarterly=(statement_frequency == "Quarterly"))
    st.dataframe(
        statements_frame.style.format({
            "revenue": "{:,.0f}",
            "gross_profit": "{:,.0f}",
            "operating_income": "{:,.0f}",
            "net_income": "{:,.0f}",
            "diluted_eps": "{:,.2f}",
            "total_assets": "{:,.0f}",
            "total_liabilities": "{:,.0f}",
            "shareholders_equity": "{:,.0f}",
            "operating_cash_flow": "{:,.0f}",
            "capital_expenditure": "{:,.0f}",
            "free_cash_flow": "{:,.0f}",
        }),
        use_container_width=True,
    )
    if statements_frame["free_cash_flow"].isna().any():
        st.caption(
            "Free cash flow is Yahoo's own line; when it is absent the frame "
            "leaves it out rather than inventing it."
        )

    # ----------------------- Ratios (FEATURE 2) -----------------------
    st.subheader("Financial ratios")
    ratios = financial_ratios(statements_frame)
    st.dataframe(
        ratios.style.format({
            "revenue_growth": "{:+.1%}",
            "earnings_growth": "{:+.1%}",
            "gross_margin": "{:.1%}",
            "operating_margin": "{:.1%}",
            "net_margin": "{:.1%}",
            "roe": "{:.1%}",
            "debt_to_equity": "{:.2f}",
            "fcf_margin": "{:.1%}",
        }),
        use_container_width=True,
    )
    ratio_notes = ratio_explanations(ratios, statements_frame)
    if ratio_notes:
        st.caption("Unavailable ratios (reported honestly, not filled in):")
        for note in ratio_notes:
            st.write(f"- {note}")

    st.caption(
        "Definitions: gross margin = gross profit / revenue; operating margin = "
        "operating income / revenue; net margin = net income / revenue; ROE = net "
        "income / shareholders' equity; debt-to-equity = total liabilities / equity; "
        "fcf margin = free cash flow / revenue. Negative earnings are shown as-is — "
        "a negative net margin means the company lost money that year."
    )

    # --------------------- Fundamentals charts (FEATURE 3) ---------------------
    fc1, fc2 = st.columns(2)
    with fc1:
        st.subheader("Net income")
        st.plotly_chart(net_income_chart(statements_frame), use_container_width=True)
    with fc2:
        st.subheader("Free cash flow")
        st.plotly_chart(free_cash_flow_chart(statements_frame), use_container_width=True)

    st.subheader("Ratio comparison")
    st.plotly_chart(ratio_comparison_chart(ratios), use_container_width=True)

    # ---------------- Data quality (FEATURE 4) ----------------
    st.caption(
        f"Data source: Yahoo Finance (reported statements). Retrieved: "
        f"{profile['retrieved_at']}. Reporting currency: "
        f"{profile.get('currency') or NOT_AVAILABLE}. Annual vs quarterly: this page "
        "uses reported *annual* statements; switch the selectbox above to view "
        "quarterly figures. Ratios are computed only from reported lines — when an "
        "input is missing the ratio is shown as unavailable rather than estimated."
    )
