"""
Risk Analytics page
===================
Streamlit page for the Risk Analytics feature. Run the app normally:

    streamlit run app.py

and pick "Risk Analytics" from the sidebar (Streamlit discovers pages in
``pages/`` automatically).

Everything numeric lives in ``src/risk.py``; this file only arranges the
controls and renders the figures.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.risk import risk_dashboard
from src.market_data import get_price_history_cached, validate_ticker
from src.portfolio import parse_portfolio_entries
from src.charts import (
    asset_volatility_chart,
    cumulative_performance_chart,
    drawdown_chart,
    rolling_volatility_chart,
    correlation_heatmap,
)

st.set_page_config(page_title="Risk Analytics", layout="wide")
st.title("Risk Analytics")
st.caption(
    "How volatile is the portfolio, how much did it lose at the worst "
    "point, and how does it compare to the benchmark?"
)

# ----------------------------- Controls -------------------------------
col_input, col_bench, col_roll = st.columns([3, 1, 1])
with col_input:
    holdings_text = st.text_input(
        "Holdings (TICKER:WEIGHT, comma-separated)", value="AAPL:60, MSFT:40"
    )
with col_bench:
    benchmark_choice = st.selectbox(
        "Benchmark", options=["SPY", "QQQ", "^GSPC"], index=0,
        help="SPY ≈ S&P 500. ^GSPC is the index itself.",
    )
with col_roll:
    rolling_window = st.slider("Rolling-vol window (days)", min_value=10, max_value=120, value=30, step=5)

col_rf, col_period = st.columns([1, 1])
with col_rf:
    risk_free_rate = st.number_input(
        "Risk-free rate (annual)", min_value=0.0, max_value=0.20, value=0.04, step=0.005,
        help="Used by the Sharpe ratio. Make it explicit — it is an assumption, not data.",
    )
with col_period:
    period = st.selectbox("Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"], index=2)

analyse = st.button("Analyse risk", type="primary")

# ----------------------------- Data -------------------------------
if not holdings_text.strip():
    st.info("Enter holdings above to analyse risk.")
    st.stop()

if analyse:
    try:
        validate_ticker(benchmark_choice)
        entries = parse_portfolio_entries(holdings_text)
    except ValueError as exc:  # invalid holdings text
        st.error(str(exc))
        st.stop()

    try:
        prices = {t: get_price_history_cached(t, period=period) for t, _ in entries}
        benchmark = get_price_history_cached(benchmark_choice, period=period)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    # yfinance returns (field, ticker) MultiIndex columns; flatten like app.py.
    if isinstance(benchmark.columns, pd.MultiIndex):
        benchmark = benchmark["Close"]

    weights = {t: w / 100 for t, w in entries}  # fractions 0..1

    try:
        result = risk_dashboard(prices, weights, benchmark, risk_free_rate=risk_free_rate,
                                rolling_window=rolling_window)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()


    # ------------------- Metrics row --------------------------
    period = result["period"]
    st.subheader(f"Risk dashboard — {period['start']} to {period['end']} "
                f"({period['aligned_days']} aligned trading days)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Annualised return", f"{result['annual_return']:+.1%}")
    m2.metric("Annualised volatility", f"{result['annual_volatility']:.1%}")
    m3.metric("Max drawdown", f"{result['max_drawdown']:.1%}")
    m4.metric("Sharpe ratio", f"{result['sharpe']:.2f}" if pd.notna(result["sharpe"]) else "N/A")
    m5.metric("Beta vs benchmark", f"{result['beta']:.2f}")

    st.caption(
        "Beta measures how much the portfolio moves relative to the "
        "benchmark: 1.00 means it tracks the benchmark; >1 amplifies its "
        "moves; <1 (or negative) dampens them."
    )

    # ------------------- Visualisations ---------------------
    left, right = st.columns(2)
    with left:
        st.subheader("Cumulative performance vs benchmark")
        st.plotly_chart(
            cumulative_performance_chart(
                {"Portfolio": result["value_path"], "Benchmark": benchmark}
            ),
            use_container_width=True,
        )
    with right:
        st.subheader("Drawdown from peak")
        st.plotly_chart(drawdown_chart(result["value_path"]), use_container_width=True)

    with left:
        st.subheader("Correlation between holdings")
        st.plotly_chart(correlation_heatmap(result["correlation"]), use_container_width=True)
    with right:
        st.subheader("Asset volatility comparison")
        # Flatten yfinance MultiIndex columns, then annualised std of returns.
        asset_vol = {}
        for t, series in prices.items():
            close = series["Close"] if isinstance(series.columns, pd.MultiIndex) else series
            if isinstance(close, pd.DataFrame):  # single-column result stays a frame
                close = close.iloc[:, 0]
            asset_vol[t] = float(close.pct_change().std() * (252 ** 0.5))
        st.plotly_chart(asset_volatility_chart(asset_vol, result["annual_volatility"]),
                        use_container_width=True)

    st.subheader(f"Rolling volatility ({rolling_window}-day window)")
    st.plotly_chart(rolling_volatility_chart(result["rolling_volatility"], rolling_window),
                    use_container_width=True)

    # ------------------- Interpretation -------------------
    st.subheader("What this means")
    st.markdown(
        "- **Annualised return** — compounded yearly return over the aligned period.\n"
        "- **Volatility** — size of the daily swings, scaled to a year. Higher = riskier.\n"
        "- **Max drawdown** — worst peak-to-trough loss; it tells you what you "
        "would have felt at the worst moment.\n"
        "- **Sharpe** — excess return per unit of volatility; higher is better "
        "for a given return.\n"
        "- **Beta** — sensitivity to the benchmark.\n\n"
        "**Limitations of historical risk metrics:** they describe the past, "
        "not the future; they assume returns are roughly stable and Gaussian; "
        "short windows can be noisy; and a single stock's history can hide regime "
        "changes (e.g. rate cycles). Treat them as guidance, not guarantees."
    )
    for note in result["interpretation"]:
        st.warning(note)
