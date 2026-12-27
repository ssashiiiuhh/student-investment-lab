"""
Charts for the portfolio section
==================================
Pure display helpers. Each function receives already-computed data
and returns a Plotly figure. No financial logic lives here — that is the
job of portfolio.py / calculations.py.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def portfolio_value_chart(value_path: pd.Series) -> go.Figure:
    """Cumulative value of the portfolio, indexed to 100 at the start.

    Indexing to 100 makes the chart comparable across methods and lets
    the user read '+18%' directly instead of '1.18'.
    """
    normalized = value_path / value_path.iloc[0] * 100
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=normalized.index, y=normalized, mode="lines", name="Portfolio")
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Value (start = 100)",
    )
    return fig


def stock_performance_chart(prices: dict[str, pd.Series]) -> go.Figure:
    """One line per holding, each normalized to 100 at its own start date.

    Normalizing per stock means a stock that started at $50 and one that
    started at $500 are comparable on the same axis.
    """
    fig = go.Figure()
    for ticker, series in prices.items():
        normalized = series / series.iloc[0] * 100
        fig.add_trace(
            go.Scatter(x=series.index, y=normalized, mode="lines", name=ticker)
        )
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Performance (start = 100)")
    return fig


def allocation_pie(weights: dict[str, float]) -> go.Figure:
    """Pie chart of portfolio weights (fractions 0..1)."""
    fig = go.Figure(
        go.Pie(labels=list(weights.keys()), values=list(weights.values()), hole=0.35)
    )
    fig.update_traces(textposition="inside", textinfo="label+percent")
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    """Heatmap of pairwise correlation of daily returns (-1..1)."""
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            colorbar=dict(title="corr"),
        )
    )
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig


# ------------------------------------------------------------------
# Risk analytics charts
# ------------------------------------------------------------------

def drawdown_chart(value_path: pd.Series) -> go.Figure:
    """Drawdown of a value path from its own running peak.

    Values are <= 0: 0 at each new high, negative when the path is
    below its peak. Same definition as ``max_drawdown`` in
    calculations.py, shown over time so the *when* is visible.
    """
    dd = value_path / value_path.cummax() - 1.0
    fig = go.Figure(
        go.Scatter(x=dd.index, y=dd, fill="tozeroy", mode="lines", name="Drawdown")
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Drawdown from peak",
        yaxis_tickformat=".0%",
    )
    return fig


def rolling_volatility_chart(rolling_vol: pd.Series, window: int) -> go.Figure:
    """Rolling annualised volatility (window of trading days).

    The first ``window - 1`` points are NaN until the window fills;
    they are shown as gaps rather than fabricated values.
    """
    fig = go.Figure(
        go.Scatter(x=rolling_vol.index, y=rolling_vol, mode="lines",
                  name=f"Rolling vol ({window}d)")
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Annualised volatility",
        yaxis_tickformat=".0%",
    )
    return fig


def asset_volatility_chart(asset_volatility: dict[str, float],
                           portfolio_volatility: float) -> go.Figure:
    """Bar chart comparing each holding's annualised volatility with the
    portfolio's, so concentration vs. diversification is visible."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(asset_volatility.keys()),
                          y=list(asset_volatility.values()),
                          name="Holdings",
                          marker_color="#4c78a8"))
    fig.add_trace(go.Bar(x=["Portfolio"], y=[portfolio_volatility], name="Portfolio",
                          marker_color="#f58518"))
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Annualised volatility",
        yaxis_tickformat=".0%",
    )
    return fig


def cumulative_performance_chart(paths: dict[str, pd.Series]) -> go.Figure:
    """Cumulative performance of several series, each normalised to
    100 at its own start date (same convention as the main chart)."""
    fig = go.Figure()
    for name, series in paths.items():
        fig.add_trace(go.Scatter(x=series.index, y=series / series.iloc[0] * 100,
                                  mode="lines", name=name))
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Value (start = 100)",
    )
    return fig

# ------------------------------------------------------------------
# Company research charts
# ------------------------------------------------------------------

def company_price_chart(prices: pd.Series, ticker: str) -> go.Figure:
    """Historical share-price line for one company (close prices)."""
    fig = go.Figure(go.Scatter(x=prices.index, y=prices, mode="lines", name=ticker))
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), yaxis_title=f"{ticker} price")
    return fig


def revenue_earnings_chart(history: pd.DataFrame) -> go.Figure:
    """Annual revenue bars with net income bars on the same axis.

    Missing years are left out rather than filled with zeros so the chart
    never implies a value Yahoo did not report.
    """
    fig = go.Figure()
    if history.get("revenue") is not None:
        fig.add_trace(go.Bar(x=history.index, y=history["revenue"], name="Revenue", marker_color="#4c78a8"))
    if history.get("net_income") is not None:
        fig.add_trace(go.Bar(x=history.index, y=history["net_income"], name="Net income", marker_color="#f58518"))
    fig.update_layout(barmode="group", margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title="Annual (local currency)")
    return fig


def margin_trend_chart(history: pd.DataFrame) -> go.Figure:
    """Gross / operating / net margin lines over the fiscal years."""
    fig = go.Figure()
    for col, color in (("gross_margin", "#72b772"), ("operating_margin", "#b6b6b6"), ("net_margin", "#ff7f0e")):
        if col in history.columns:
            fig.add_trace(go.Scatter(x=history.index, y=history[col], mode="lines+markers", name=col.replace("_", " ")))
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Margin", yaxis_tickformat=".0%")
    return fig


# ----------------------------------------------------------------------
# Fundamentals & ratios charts (FEATURE 3)
# ----------------------------------------------------------------------

#: Default colors for the fundamentals charts so the dashboard reads as one
#: system (see DESIGN_IDEAS.md for the palette rules).
_COLORS = {
    "revenue": "#4c78a8",
    "net_income": "#f58518",
    "free_cash_flow": "#72b772",
    "gross_margin": "#72b772",
    "operating_margin": "#b6b6b6",
    "net_margin": "#ff7f0e",
    "roe": "#e45756",
    "debt_to_equity": "#ffd974",
    "fcf_margin": "#72b772",
}


def _bars(frame: pd.Series, name: str, color: str) -> go.Bar:
    return go.Bar(x=frame.index, y=frame, name=name, marker_color=color)


def net_income_chart(history: pd.DataFrame) -> go.Figure:
    """Annual net income bars (negative values shown honestly).

    Missing years are left out rather than filled with zero so the chart
    never implies a value Yahoo did not report.
    """
    fig = go.Figure()
    if history.get("net_income") is not None:
        fig.add_trace(_bars(history["net_income"], "Net income", _COLORS["net_income"]))
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Net income (reported currency)")
    return fig


def free_cash_flow_chart(history: pd.DataFrame) -> go.Figure:
    """Annual free cash flow bars (operating cash flow less capex when
    Yahoo reports the line itself; otherwise derived from the two inputs)."""
    fig = go.Figure()
    if history.get("free_cash_flow") is not None:
        fig.add_trace(_bars(history["free_cash_flow"], "Free cash flow", _COLORS["free_cash_flow"]))
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Free cash flow (reported currency)")
    return fig


def ratio_comparison_chart(ratios: pd.DataFrame) -> go.Figure:
    """Grouped comparison of margin/return ratios per fiscal year.

    Bars are grouped per year so a reader can see gross vs operating vs
    net margin side by side; values are shown as percentages.
    """
    fig = go.Figure()
    for col in ("gross_margin", "operating_margin", "net_margin", "roe"):
        if col in ratios.columns:
            fig.add_trace(
                go.Bar(x=ratios.index, y=ratios[col], name=col.replace("_", " "),
                      marker_color=_COLORS.get(col))
            )
    fig.update_layout(barmode="group", margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title="Margins / ROE", yaxis_tickformat=".0%")
    return fig


# ----------------------------------------------------------------------
# DCF valuation charts (pages/dcf_valuation.py)
# ----------------------------------------------------------------------

_DCF_COLORS = {
    "fcff": "#4c78a8",
    "terminal": "#f58518",
    "net_cash": "#72b772",
}


def dcf_value_chart(result: dict, currency: str = "") -> go.Figure:
    """Valuation breakdown of one DCF run.

    Shows, per year: the FCFF bars (blue) and, on a second axis, the
    cumulative discounted enterprise value (orange line). The terminal
    value is included in enterprise value so the reader sees how much of
    the value sits beyond the explicit forecast window.
    """
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(range(1, len(result["fcff"]) + 1)),
                          y=result["fcff"], name="FCFF", marker_color=_DCF_COLORS["fcff"]))
    cumulative_pv = [
        sum(result["pv_fcff"][: t + 1]) for t in range(len(result["fcff"]))
    ]
    fig.add_trace(go.Scatter(x=list(range(1, len(result["fcff"]) + 1)),
                              y=cumulative_pv, mode="lines+markers",
                              name="Cumulative PV of FCFF",
                              line=dict(color=_DCF_COLORS["terminal"])))
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title=f"Value ({currency or 'reporting currency'})" if currency
                      else "Value (reporting currency)")
    return fig


def dcf_equity_bridge_chart(result: dict, currency: str = "") -> go.Figure:
    """Waterfall from enterprise value to equity value.

    EV = Σ PV(FCFF) + PV(terminal). Equity = EV + cash - debt
    (minus preferred/minority when reported). Bars show each component so
    the reader sees exactly how enterprise value becomes equity value. When a
    component is missing (None passed to :func:`src.dcf.dcf_valuation`) the bar
    is simply absent rather than fabricated.
    """
    labels = ["PV of forecast FCFF", "PV of terminal value", "Net cash (cash − debt)", "Equity value"]
    values = [sum(result["pv_fcff"]), result["pv_terminal"], result["cash"] - result["debt"]]
    fig = go.Figure(
        go.Waterfall(orientation="v", measure=["relative", "relative", "relative", "total"],
                     x=labels, y=values, connector={"line": {"color": "#9e9e9e"}})
    )
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title=f"Value ({currency})" if currency else "Value")
    return fig
