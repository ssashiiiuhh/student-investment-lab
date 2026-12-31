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
5. Dedicated pages provide portfolio, backtest and valuation tools.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.calculations import annual_volatility, cagr, max_drawdown, total_return
from src.market_data import get_price_history_cached, validate_ticker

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
