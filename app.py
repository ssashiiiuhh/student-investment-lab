"""
Student Investment Research Lab
================================
Streamlit entry point. Run with:

    streamlit run app.py

How this file works
-------------------
1. The sidebar collects inputs (ticker, period).
2. ``src.market_data`` fetches price history (cached for 1 hour).
3. ``src.calculations`` computes returns / risk metrics.
4. Plotly renders the candlestick chart.
5. Portfolio / backtest / valuation sections are stubs that fill in later.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.calculations import annual_volatility, cagr, max_drawdown, total_return
from src.market_data import get_price_history_cached, validate_ticker
from src.portfolio import METHOD_BUY_AND_HOLD, METHOD_DAILY_REBALANCED, portfolio_analysis, parse_portfolio_entries
from src.charts import allocation_pie, correlation_heatmap, portfolio_value_chart, stock_performance_chart

st.set_page_config(page_title="Student Investment Lab", layout="wide")
st.title("Student Investment Research Lab")
st.caption("Analyze stocks, build portfolios, test strategies, and value companies.")


def build_price_figure(data: pd.DataFrame, ticker: str) -> go.Figure:
    """Candlestick chart for one ticker. Kept tiny so charts stay testable."""
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name=ticker,
        )
    )
    if "Volume" in data.columns:
        fig.add_trace(go.Bar(x=data.index, y=data["Volume"], name="Volume", opacity=0.35))
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
    return fig


# ----------------------------- Sidebar controls ------------------------------
with st.sidebar:
    st.header("Controls")
    ticker_input = st.text_input("Ticker", value="AAPL", help="e.g. AAPL, MSFT, KO")
    period = st.selectbox(
        "Period",
        ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"],
        index=2,
    )
    st.caption("Portfolio builder, backtesting and valuation sections come next.")

# ------------------------------- Data --------------------------------------
if not ticker_input.strip():
    st.info("Enter a ticker symbol in the sidebar to begin.")
    st.stop()

try:
    ticker = validate_ticker(ticker_input)
    data = get_price_history_cached(ticker, period=period)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if data.empty:
    st.warning(f"No data for '{ticker}'. Try another symbol or period.")
    st.stop()

# yfinance returns MultiIndex columns; flatten so 'Close' etc. work directly.
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# ------------------------------ Chart ----------------------------------
st.subheader(f"{ticker} price history")
st.plotly_chart(build_price_figure(data, ticker), use_container_width=True)

# ----------------------------- Metrics ---------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total return", f"{total_return(data['Close']):+.1%}")
m2.metric("CAGR (annualized)", f"{cagr(data['Close']):+.1%}")
m3.metric("Volatility (ann.)", f"{annual_volatility(data['Close']):.1%}")
m4.metric("Max drawdown", f"{max_drawdown(data['Close']):.1%}")

with st.expander("Raw data (last 10 rows)"):
    st.dataframe(data.tail(10))

# ------------------- Portfolio builder -----------------------------
st.divider()
st.header("Portfolio builder")
st.caption(
    "Assumption: with **buy-and-hold** (default) each holding is bought once "
    "at its target weight and never traded again, so weights drift with "
    "prices. **Daily rebalancing** forces weights back to target every day. "
    "Missing prices are never treated as zero — holdings are aligned on "
    "common trading dates."
)

col_input, col_method = st.columns([3, 2])
with col_input:
    holdings_text = st.text_input(
        "Holdings (TICKER:WEIGHT, comma-separated)",
        value="AAPL:60, MSFT:40",
        key="holdings",
    )
with col_method:
    method = st.radio(
        "Rebalancing",
        options=[METHOD_BUY_AND_HOLD, METHOD_DAILY_REBALANCED],
        format_func=lambda m: "Buy-and-hold" if m == METHOD_BUY_AND_HOLD else "Daily rebalanced",
        index=0,
        help="Buy-and-hold: weights drift with prices. Daily rebalancing: reset to target weights every day.",
    )

if st.button("Analyse portfolio", type="primary"):
    try:
        entries = parse_portfolio_entries(holdings_text)
        tickers = [t for t, _ in entries]
        weights_pct = [w for _, w in entries]

        # Fetch each holding's history (cached for 1 hour).
        price_series = {t: get_price_history_cached(t, period=period) for t in tickers}

        # portfolio_analysis takes fractions (0..1); convert from percent.
        fraction_weights = [w / 100 for w in weights_pct]
        result = portfolio_analysis(price_series, fraction_weights, method=method)

        st.subheader("Portfolio metrics")
        pm1, pm2, pm3, pm4, pm5 = st.columns(5)
        pm1.metric("Cumulative return", f"{result['cumulative_return']:+.1%}")
        pm2.metric("Annualised return", f"{result['annual_return']:+.1%}")
        pm3.metric("Volatility (ann.)", f"{result['volatility']:.1%}")
        pm4.metric("Sharpe ratio", f"{result['sharpe']:.2f}" if pd.notna(result["sharpe"]) else "N/A")
        pm5.metric("Max drawdown", f"{result['max_drawdown']:.1%}")

        st.plotly_chart(portfolio_value_chart(result["value_path"]), use_container_width=True)

        pc1, pc2 = st.columns(2)
        with pc1:
            st.subheader("Individual stock performance")
            st.plotly_chart(stock_performance_chart(price_series), use_container_width=True)
        with pc2:
            st.subheader("Allocation")
            # allocation_pie expects fractions (0..1); convert from percent.
            st.plotly_chart(allocation_pie({t: w / 100 for t, w in zip(tickers, weights_pct)}), use_container_width=True)

        st.subheader("Correlation between holdings")
        st.plotly_chart(correlation_heatmap(result["correlation"]), use_container_width=True)

        st.subheader("Return contribution by holding")
        contributions = result["contributions"]
        if all(pd.api.types.is_scalar(v) for v in contributions.values()):
            contrib = pd.Series(contributions, name="Contribution").to_frame()
        else:
            contrib = pd.DataFrame(contributions)
        st.dataframe(contrib.style.format("{:+.1%}"))

    except ValueError as exc:
        st.error(str(exc))

# ------------------- Placeholder sections -----------------------------
st.divider()
st.header("Strategy backtests")
st.info("Placeholder — buy/sell signals and backtest results will live here.")
