"""
Strategy backtesting
=====================
Minimal framework: a strategy function decides, each day, whether to be
"in the market" (1) or "in cash" (0). The backtester walks through
history day by day using that decision.

This is intentionally simple. Later phases can swap in rules like
moving-average crossovers or momentum filters without changing the app.

``backtest`` returns the original stats (unchanged). ``backtest_strategy``
extends it with the full metric set the Strategy Backtester needs
(annualised return, volatility, Sharpe, max drawdown, trade count,
final value, equity curve, drawdown path and buy/sell markers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def always_in(_prices: pd.Series) -> pd.Series:
    """Baseline strategy: be invested from day one."""
    return pd.Series(1.0, index=_prices.index)


def backtest(prices: pd.Series, signal: pd.Series, cost: float = 0.001) -> dict:
    """Run a backtest.

    Parameters
    ----------
    prices : price series (must be positive)
    signal : 0/1 series telling us whether to hold on that day
    cost   : per-day transaction cost fraction (default 0.1%)

    Returns dict with strategy stats: total_return, cagr, win share
    of days in market.
    """
    if not isinstance(signal, pd.Series) or len(signal) != len(prices):
        raise ValueError("Signal series must match the price series length.")
    if not signal.isin([0, 1]).all():
        raise ValueError("Signal must contain only 0s and 1s.")
    if prices.iloc[0] <= 0:
        raise ValueError("Prices must be positive.")

    # NOTE: signal.shift(1) means today's decision applies to tomorrow's
    # return, because today's close isn't known until the day ends.
    # See README "Portfolio calculation assumption" for details.
    daily = prices.pct_change().fillna(0)
    strategy_returns = daily * signal.shift(1).fillna(1)  # react next day
    strategy_returns = strategy_returns - signal.shift(1).abs() * cost

    n_years = max((prices.index[-1] - prices.index[0]).days, 1) / 365.25
    return {
        "total_return": float((1 + strategy_returns).prod() - 1),
        "cagr": float((1 + strategy_returns).prod() ** (1 / n_years) - 1),
        "days_in_market": float(signal.mean()),
    }


# ------------------------------------------------------------------
# Strategy Backtester extensions
# ------------------------------------------------------------------

def align_to_benchmark(prices: pd.Series, benchmark: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return both price series on shared dates with non-missing prices."""
    aligned = pd.concat([prices, benchmark], axis=1, keys=["price", "benchmark"], join="inner")
    aligned = aligned.dropna().sort_index()
    return aligned["price"].rename(prices.name), aligned["benchmark"].rename(benchmark.name)


def ma_crossover_signal(prices: pd.Series, fast: int = 50, slow: int = 200) -> pd.Series:
    """0/1 signal: hold when ``fast`` MA > ``slow`` MA, else cash.

    During the warm-up window (fewer than ``slow`` observations) the slow
    moving average is not yet defined, so the strategy stays in cash.
    No data is fabricated; the warm-up simply reads as 0.
    """
    if fast <= 0 or slow <= 0 or fast >= slow:
        raise ValueError(f"Require 0 < fast < slow windows (got fast={fast}, slow={slow}).")
    if prices.empty:
        raise ValueError("Price series is empty.")
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    return (fast_ma > slow_ma).astype(float)


def backtest_strategy(prices: pd.Series, signal: pd.Series, cost: float = 0.001) -> dict:
    """Backtest a 0/1 market/cash strategy with full diagnostics.

    Look-ahead protection: the decision for day *t* is applied to the
    return of day *t+1* (``signal.shift(1)``), because today's close is
    only known at the end of the day.

    Returns a dict with:

    * ``annualised_return`` — CAGR of the strategy equity curve
    * ``cumulative_return`` — total return over the period
    * ``volatility`` — annualised stdev of the strategy's own daily returns
    * ``sharpe`` — (CAGR − risk-free) / volatility, rf default 4%
    * ``max_drawdown`` — worst peak-to-trough decline of the equity curve
    * ``trade_count`` — number of entries/exits actually taken
    * ``final_value`` — end value of a $1 portfolio
    * ``equity_curve`` — daily $ value path (starts at 1)
    * ``drawdown`` — daily drawdown series (<= 0)
    * ``positions`` — day-by-day holdings actually applied (0/1)
    """
    if not isinstance(signal, pd.Series) or len(signal) != len(prices):
        raise ValueError("Signal series must match the price series length.")
    if not signal.isin([0, 1]).all():
        raise ValueError("Signal must contain only 0s and 1s.")
    if prices.iloc[0] <= 0:
        raise ValueError("Prices must be positive.")
    if cost < 0:
        raise ValueError("Transaction cost must be non-negative.")

    daily_returns = prices.pct_change().fillna(0.0)
    position = signal.shift(1).fillna(0.0)  # apply yesterday's decision; day 1 = cash

    strategy_returns = daily_returns * position - position.abs() * cost

    equity_curve = (1 + pd.Series(strategy_returns, index=prices.index)).cumprod()
    drawdown = equity_curve / equity_curve.cummax() - 1.0

    n_years = max((prices.index[-1] - prices.index[0]).days, 1) / 365.25
    annualised = float(equity_curve.iloc[-1] ** (1 / n_years) - 1)
    volatility = float(pd.Series(strategy_returns).std() * np.sqrt(252))

    trade_count = int((signal.diff().abs() == 1).sum())
    if signal.iloc[0] == 1:
        trade_count += 1  # entering on day one counts as a trade

    return {
        "annualised_return": annualised,
        "cumulative_return": float(equity_curve.iloc[-1] - 1),
        "volatility": volatility,
        "sharpe": (annualised - 0.04) / volatility if volatility > 0 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "trade_count": trade_count,
        "final_value": float(equity_curve.iloc[-1]),
        "equity_curve": equity_curve,
        "drawdown": drawdown,
        "positions": position,
    }
