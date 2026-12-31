"""Portfolio Builder for hypothetical, weighted historical portfolios."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.charts import (
    allocation_pie, correlation_heatmap, drawdown_chart, portfolio_value_chart,
    stock_performance_chart,
)
from src.market_data import get_price_history_cached
from src.portfolio import (
    METHOD_BUY_AND_HOLD, METHOD_DAILY_REBALANCED, align_price_data,
    parse_portfolio_entries, portfolio_analysis, validate_portfolio,
)

st.set_page_config(page_title="Portfolio Builder", layout="wide")
st.title("Portfolio Builder")
st.caption(
    "Compare hypothetical portfolios using historical prices. Buy-and-hold lets "
    "weights drift; daily rebalancing resets target weights at each common close."
)

col_input, col_method = st.columns([3, 2])
with col_input:
    holdings_text = st.text_input(
        "Holdings (TICKER:WEIGHT, comma-separated)", value="AAPL:60, MSFT:40",
        help="Enter positive percentage weights that sum to 100.",
    )
with col_method:
    method = st.radio(
        "Rebalancing", options=[METHOD_BUY_AND_HOLD, METHOD_DAILY_REBALANCED],
        format_func=lambda m: "Buy-and-hold" if m == METHOD_BUY_AND_HOLD else "Daily rebalanced",
        help="Buy-and-hold allows weights to drift. Daily rebalancing resets target weights.",
    )
period = st.selectbox("Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"], index=3)
cost_bps = st.number_input(
    "Transaction cost (bps)", min_value=0.0, max_value=9999.0, value=0.0, step=1.0,
    help="Fee per unit of bought or sold notional. One basis point is 0.01%.",
)
st.caption(
    f"Selected fee: {cost_bps:g} bps per purchase or sale. Initial purchases incur "
    "fees; daily rebalancing also trades at each common close, including the final close."
)

if st.button("Analyse portfolio", type="primary"):
    try:
        entries = parse_portfolio_entries(holdings_text)
        tickers = [ticker for ticker, _ in entries]
        weights = validate_portfolio(tickers, [weight for _, weight in entries])
        prices = {}
        for ticker in tickers:
            data = get_price_history_cached(ticker, period=period)
            if data is None or data.empty or "Close" not in data.columns:
                raise ValueError(f"No closing prices available for '{ticker}'.")
            close = data["Close"]
            if isinstance(close, pd.DataFrame):
                if close.shape[1] != 1:
                    raise ValueError(f"Expected one closing-price series for '{ticker}'.")
                close = close.iloc[:, 0]
            prices[ticker] = close.astype(float)
        result = portfolio_analysis(prices, weights, method=method, transaction_cost_bps=cost_bps)
        aligned = align_price_data(prices)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    st.subheader("Portfolio metrics")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Cumulative return", f"{result['cumulative_return']:+.1%}")
    m2.metric("Annualised return", f"{result['annual_return']:+.1%}")
    m3.metric("Volatility (ann.)", f"{result['volatility']:.1%}")
    m4.metric("Sharpe ratio", f"{result['sharpe']:.2f}" if pd.notna(result["sharpe"]) else "N/A")
    m5.metric("Max drawdown", f"{result['max_drawdown']:.1%}")

    st.subheader("Portfolio performance")
    if cost_bps:
        # Keep the pre-fee starting capital as the chart's reference value.
        path = result["value_path"]
        performance = go.Figure(go.Scatter(x=path.index, y=path * 100, mode="lines"))
        performance.update_layout(yaxis_title="Value (initial capital = 100)")
        drawdown = result["drawdown"]
        declines = go.Figure(go.Scatter(x=drawdown.index, y=drawdown, fill="tozeroy"))
        declines.update_layout(yaxis_title="Drawdown", yaxis_tickformat=".0%")
        st.plotly_chart(performance, width="stretch")
        st.plotly_chart(declines, width="stretch")
    else:
        st.plotly_chart(portfolio_value_chart(result["value_path"]), width="stretch")
        st.plotly_chart(drawdown_chart(result["value_path"]), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Individual stock performance")
        st.plotly_chart(stock_performance_chart(aligned), width="stretch")
    with right:
        st.subheader("Target allocation")
        st.plotly_chart(allocation_pie(weights), width="stretch")
    st.subheader("Correlation between holdings")
    st.plotly_chart(correlation_heatmap(result["correlation"]), width="stretch")

    st.subheader("Return contribution by holding")
    contributions = result["contributions"]
    if all(pd.api.types.is_scalar(value) for value in contributions.values()):
        table = pd.Series(contributions, name="Contribution").to_frame()
    else:
        table = pd.DataFrame(contributions)
    st.dataframe(table.style.format("{:+.1%}"))
