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
from src.calculations import defined_sharpe, return_volatility


def always_in(_prices: pd.Series) -> pd.Series:
    """Baseline strategy: be invested from day one."""
    return pd.Series(1.0, index=_prices.index)


def validate_price_history(prices: pd.Series) -> None:
    """Reject missing, invalid or unordered observations before generating signals."""
    if prices.empty or not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("Prices must have nonempty, unique, sorted dates.")
    if not np.isfinite(prices.to_numpy(dtype=float)).all() or (prices <= 0).any():
        raise ValueError("Prices must be finite and positive. Check for missing price points.")


def _strategy_returns(prices: pd.Series, signal: pd.Series, cost: float):
    """Apply yesterday's target at the start of each observed return interval.

    The risky asset and cash form a self-financing portfolio. Cash earns zero.
    Rebalance from the drifted pre-trade weight to the target post-cost weight.
    Fees are a fraction of traded notional, paid before the interval return.
    No forced liquidation occurs at the end of the sample.
    """
    validate_price_history(prices)
    if not isinstance(signal, pd.Series) or not signal.index.equals(prices.index):
        raise ValueError("Signal dates must match price dates.")
    if not signal.between(0, 1).all() or signal.isna().any():
        raise ValueError("Signal positions must be between 0 and 1.")
    if not np.isfinite(cost) or not 0 <= cost < 1:
        raise ValueError("Transaction cost must be finite and in [0, 1).")
    position = signal.shift(1).fillna(0.0)
    asset_returns = prices.pct_change().fillna(0.0)
    returns = pd.Series(0.0, index=prices.index)
    turnover = pd.Series(0.0, index=prices.index)
    pretrade_weight = 0.0
    for i in range(1, len(prices)):
        target = float(position.iloc[i])
        difference = target - pretrade_weight
        # Solve trade = target * (1 - fee * abs(trade)) - pretrade_weight.
        trade = difference / (1 + cost * target if difference >= 0 else 1 - cost * target)
        traded = abs(trade) if abs(difference) > 1e-14 else 0.0
        fee = cost * traded
        market_return = float(asset_returns.iloc[i])
        growth = 1 + target * market_return
        turnover.iloc[i] = traded
        returns.iloc[i] = (1 - fee) * growth - 1
        pretrade_weight = target * (1 + market_return) / growth
    return returns, position, turnover


def backtest(prices: pd.Series, signal: pd.Series, cost: float = 0.001) -> dict:
    """Run a backtest.

    Parameters
    ----------
    prices : price series (must be positive)
    signal : target exposure between 0 and 1, applied on the next day
    cost   : cost fraction per unit of position turnover (default 0.1%)

    Returns dict with strategy stats: total_return, cagr, win share
    of days in market.
    """
    # NOTE: signal.shift(1) means today's decision applies to tomorrow's
    # return, because today's close isn't known until the day ends.
    # See README "Portfolio calculation assumption" for details.
    strategy_returns, _, _ = _strategy_returns(prices, signal, cost)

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
    validate_price_history(prices)
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    return (fast_ma > slow_ma).astype(float)


def backtest_strategy(prices: pd.Series, signal: pd.Series, cost: float = 0.001) -> dict:
    """Backtest a market/cash strategy with target exposure between 0 and 1.

    Look-ahead protection: the decision for day *t* is applied to the
    return of day *t+1* (``signal.shift(1)``), because today's close is
    only known at the end of the day.

    Returns a dict with:

    * ``annualised_return`` — CAGR of the strategy equity curve
    * ``cumulative_return`` — total return over the period
    * ``volatility`` — annualised stdev of the strategy's own daily returns
    * ``sharpe`` — (CAGR − risk-free) / volatility, rf default 4%
    * ``max_drawdown`` — worst peak-to-trough decline of the equity curve
    * ``trade_count`` — number of applied position changes
    * ``final_value`` — end value of a $1 portfolio
    * ``equity_curve`` — daily $ value path (starts at 1)
    * ``drawdown`` — daily drawdown series (<= 0)
    * ``positions`` — day-by-day holdings actually applied (0/1)
    """
    strategy_returns, position, turnover = _strategy_returns(prices, signal, cost)

    equity_curve = (1 + pd.Series(strategy_returns, index=prices.index)).cumprod()
    drawdown = equity_curve / equity_curve.cummax() - 1.0

    n_years = max((prices.index[-1] - prices.index[0]).days, 1) / 365.25
    annualised = float(equity_curve.iloc[-1] ** (1 / n_years) - 1)
    volatility = return_volatility(strategy_returns)

    trade_count = int((turnover > 0).sum())

    return {
        "annualised_return": annualised,
        "cumulative_return": float(equity_curve.iloc[-1] - 1),
        "volatility": volatility,
        "sharpe": defined_sharpe(annualised, 0.04, volatility),
        "max_drawdown": float(drawdown.min()),
        "trade_count": trade_count,
        "final_value": float(equity_curve.iloc[-1]),
        "equity_curve": equity_curve,
        "drawdown": drawdown,
        "positions": position,
    }
