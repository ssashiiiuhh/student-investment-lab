"""
Strategy Backtester
===================
Streamlit page for the moving-average crossover backtester. Run the app
normally::

    streamlit run app.py

and pick "Strategy Backtester" from the sidebar (Streamlit discovers pages
in ``pages/`` automatically).

Strategy
--------
Hold the stock while the fast moving average (default 50-day) is above the
slow moving average (default 200-day); hold cash otherwise. The decision
made at the close of day *t* is applied to the return from *t* to *t+1*
(``signal.shift(1)`` inside :func:`src.backtest.backtest`), so today's
close never leaks into today's position — no look-ahead bias.

All maths lives in ``src/backtest.py``; this file only arranges the
controls and renders the figures. Missing data is handled safely: the
crossover signal is undefined during the warm-up window and simply reads as
cash there — nothing is zero-filled or fabricated.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtest import backtest_strategy, ma_crossover_signal, validate_price_history
from src.market_data import get_price_history_cached, validate_ticker

st.set_page_config(page_title="Strategy Backtester", layout="wide")
st.title("Strategy Backtester")
st.caption(
    "50/200-day moving-average crossover. Hold when the fast MA is above "
    "the slow MA, otherwise cash. Signals are shifted by one day so the "
    "close of day *t* only affects returns from *t+1* onward. "
    "Execution assumes trading at the observed close after the signal is known. "
    "Sharpe uses CAGR minus a fixed 4% risk-free rate, divided by volatility."
)

# ----------------------------- Controls ------------------------------------
col_ctrl = st.columns([2, 1, 1, 1, 1])
with col_ctrl[0]:
    ticker_input = st.text_input("Ticker", value="AAPL", help="e.g. AAPL, MSFT, KO")
with col_ctrl[1]:
    fast_window = st.number_input("Fast MA", min_value=2, max_value=200, value=50, step=1)
with col_ctrl[2]:
    slow_window = st.number_input("Slow MA", min_value=3, max_value=400, value=200, step=1)
with col_ctrl[3]:
    cost_pct = st.number_input(
        "Transaction cost %", min_value=0.0, max_value=5.0, value=0.1, step=0.1,
        help="Per-trade cost deducted whenever the position changes.",
    )
with col_ctrl[4]:
    compare_benchmark = st.checkbox("Compare vs benchmark", value=True)

with col_ctrl[5] if len(col_ctrl) > 5 else st.container():
    benchmark_input = st.text_input("Benchmark ticker", value="SPY") if compare_benchmark else ""

# ------------------------------ Data ---------------------------------------
try:
    ticker = validate_ticker(ticker_input)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

try:
    data = get_price_history_cached(ticker, period="5y")
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if data is None or data.empty:
    st.warning(f"No price data for '{ticker}'. Try another symbol.")
    st.stop()

# yfinance may return MultiIndex columns; flatten like app.py does.
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# --------------------------- Backtest ------------------------------
if fast_window >= slow_window:
    st.error("Fast MA window must be smaller than the slow MA window.")
    st.stop()

try:
    if "Close" not in data.columns:
        raise ValueError("Closing prices are unavailable.")
    prices = data["Close"].astype(float)
    if isinstance(prices, pd.DataFrame):
        if prices.shape[1] != 1:
            raise ValueError("Expected one closing-price series.")
        prices = prices.iloc[:, 0]
    validate_price_history(prices)
    if len(prices) <= slow_window:
        st.warning("Insufficient stock history for the slow MA and a subsequent execution day.")
        st.stop()
    signal = ma_crossover_signal(prices, fast=int(fast_window), slow=int(slow_window))
    result = backtest_strategy(prices, signal, cost=cost_pct / 100.0)
except ValueError as exc:
    st.error(f"Stock backtest unavailable: {exc}")
    st.stop()

# Benchmark history never changes the stock's signal or execution calendar.
bench_prices = None
bench_result = None
if compare_benchmark and benchmark_input.strip():
    try:
        bench = get_price_history_cached(validate_ticker(benchmark_input), period="5y")
        if isinstance(bench.columns, pd.MultiIndex):
            bench.columns = bench.columns.get_level_values(0)
        if "Close" not in bench.columns:
            raise ValueError("Closing prices are unavailable.")
        bench_prices = bench["Close"].astype(float)
        if isinstance(bench_prices, pd.DataFrame):
            if bench_prices.shape[1] != 1:
                raise ValueError("Expected one closing-price series.")
            bench_prices = bench_prices.iloc[:, 0]
        validate_price_history(bench_prices)
        if len(bench_prices) <= slow_window:
            raise ValueError("Insufficient history for the slow MA and execution.")
        bench_signal = ma_crossover_signal(bench_prices, fast=int(fast_window), slow=int(slow_window))
        bench_result = backtest_strategy(bench_prices, bench_signal, cost=cost_pct / 100.0)
        st.caption("Benchmark runs its own moving-average strategy on its own available dates.")
    except ValueError as exc:
        bench_prices = None
        st.warning(f"Benchmark skipped: {exc}")

# --------------------------- Metrics ----------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Annualised return", f"{result['annualised_return']:+.1%}")
m2.metric("Cumulative return", f"{result['cumulative_return']:+.1%}")
m3.metric("Volatility (ann.)", f"{result['volatility']:.1%}")
m4.metric("Sharpe ratio", f"{result['sharpe']:.2f}" if pd.notna(result["sharpe"]) else "N/A")

m5, m6, m7, m8 = st.columns(4)
m5.metric("Max drawdown", f"{result['max_drawdown']:.1%}")
m6.metric("Trades", f"{result['trade_count']}")
m7.metric("Final value ($1)", f"${result['final_value']:.2f}")
m8.metric("Days in market", f"{signal.mean():.0%}")

# --------------------------- Charts --------------------------------
equity = result["equity_curve"]

fig_equity = go.Figure()
fig_equity.add_trace(go.Scatter(x=equity.index, y=equity, name="Strategy", line=dict(width=2)))
# Buy-and-hold comparison: identical prices, always invested.
bh = backtest_strategy(prices, pd.Series(1.0, index=prices.index), cost=cost_pct / 100.0)
fig_equity.add_trace(go.Scatter(x=equity.index, y=bh["equity_curve"], name="Buy & hold",
                                 line=dict(dash="dot")))
if bench_result is not None:
    fig_equity.add_trace(go.Scatter(x=bench_result["equity_curve"].index,
                                     y=bench_result["equity_curve"],
                                     name=f"{benchmark_input} MA strategy", line=dict(dash="dash")))
fig_equity.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
st.plotly_chart(fig_equity, use_container_width=True)

col_charts = st.columns(2)
with col_charts[0]:
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=result["drawdown"].index, y=result["drawdown"],
                                  fill="tozeroy", name="Drawdown", line=dict(color="crimson")))
    fig_dd.update_layout(title="Drawdown", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig_dd, use_container_width=True)

with col_charts[1]:
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(x=prices.index, y=prices, name=ticker, line=dict(color="gray")))
    # Buy/sell markers at the days the signal flips.
    flips = signal.diff()
    buy_days = prices.index[flips == 1]
    sell_days = prices.index[flips == -1]
    if len(buy_days):
        fig_price.add_trace(go.Scatter(x=buy_days, y=prices.loc[buy_days], mode="markers",
                                        marker=dict(symbol="triangle-up", size=12, color="green"),
                                        name="Signal to enter"))
    if len(sell_days):
        fig_price.add_trace(go.Scatter(x=sell_days, y=prices.loc[sell_days], mode="markers",
                                         marker=dict(symbol="triangle-down", size=12, color="red"),
                                         name="Signal to exit"))
    st.caption("Markers show signal changes at the close. Positions change on the next return interval.")
    fig_price.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig_price, use_container_width=True)

with st.expander("Raw signal and comparison data"):
    compare = pd.DataFrame({
        "price": prices,
        "signal": signal,
    })
    if bench_result is not None:
        compare["benchmark_price"] = bench_prices
    st.dataframe(compare.tail(20))
