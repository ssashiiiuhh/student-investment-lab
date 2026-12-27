"""
Financial calculations
=======================
Pure math functions used by the app and by tests. No Streamlit here,
so each function can be unit-tested independently.

Conventions
-----------
All functions accept a *price* series (indexed by date) and return
plain floats. Returns are expressed as fractions: 0.12 means +12%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def session_intervals(index: pd.Index) -> pd.Series:
    """Elapsed weekdays per observation, using a Monday–Friday calendar.

    Exchange holidays are not known here and count as elapsed weekdays.
    Non-date indexes use one interval per observation.
    """
    if len(index) < 2:
        return pd.Series(np.nan, index=index, dtype=float)
    if isinstance(index, pd.DatetimeIndex):
        dates = np.array(index.date, dtype="datetime64[D]")
        gaps = np.busday_count(dates[:-1], dates[1:]).astype(float)
        if (index[1:] <= index[:-1]).any():
            raise ValueError("Dates must be unique and increasing.")
        gaps = np.maximum(gaps, 1.0)
    else:
        gaps = np.ones(len(index) - 1)
    return pd.Series(np.r_[np.nan, gaps], index=index)


def annualized_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Estimate covariance per year from simple returns over elapsed weekdays.

    Fit a constant per-session drift and weight residual products by inverse
    interval length. For consecutive sessions this is sample covariance × 252.
    """
    dt = session_intervals(returns.index)
    valid = returns.notna().all(axis=1) & dt.notna()
    r, dt = returns.loc[valid], dt.loc[valid]
    if len(r) < 2:
        return pd.DataFrame(np.nan, index=returns.columns, columns=returns.columns)
    drift = r.sum() / dt.sum()
    residual = r.sub(dt.to_numpy()[:, None] * drift.to_numpy(), axis=0)
    scaled = residual.div(np.sqrt(dt), axis=0)
    return scaled.T.dot(scaled) * (252 / (len(r) - 1))


def return_volatility(returns: pd.Series) -> float:
    """Annualized volatility of interval returns, accounting for date gaps."""
    cov = annualized_covariance(returns.to_frame("return"))
    return float(np.sqrt(cov.iloc[0, 0]))


def rolling_return_volatility(returns: pd.Series, window: int) -> pd.Series:
    """Rolling interval-aware annualized volatility over observed returns."""
    dt = session_intervals(returns.index).where(returns.notna())
    total = returns.rolling(window).sum()
    elapsed = dt.rolling(window).sum()
    squares = (returns.pow(2) / dt).rolling(window).sum()
    variance = (squares - total.pow(2) / elapsed).clip(lower=0) / (window - 1)
    return np.sqrt(252 * variance)


def defined_sharpe(annual_return: float, risk_free_rate: float, volatility: float) -> float:
    """Return NaN when the ratio has no meaningful volatility denominator."""
    if not np.isfinite(volatility) or np.isclose(volatility, 0, atol=1e-12):
        return float("nan")
    return float((annual_return - risk_free_rate) / volatility)


def total_return(prices: pd.Series) -> float:
    """Total return over the period: (end / start) - 1."""
    start, end = float(prices.iloc[0]), float(prices.iloc[-1])
    if start <= 0:
        raise ValueError("Prices must be positive for return calculations.")
    return end / start - 1


def cagr(prices: pd.Series) -> float:
    """Compound Annual Growth Rate.

    Answers: "how much did this grow per year, compounded?"
    Buying at 100 and ending at 121 over 2 years => 10% per year.
    """
    if prices.iloc[0] <= 0 or prices.iloc[-1] <= 0:
        raise ValueError("Prices must be positive for CAGR.")
    years = max((prices.index[-1] - prices.index[0]).days, 1) / 365.25
    return (prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1


def annual_volatility(prices: pd.Series) -> float:
    """Volatility of daily returns, annualized (daily std * sqrt(252)).

    Higher number = bigger price swings. Used to judge risk.
    """
    return return_volatility(prices.pct_change())


def sharpe(prices: pd.Series, risk_free_rate: float = 0.04) -> float:
    """Sharpe ratio: excess return per unit of risk.

    (CAGR - risk-free rate) / volatility. Above 1 is considered good.
    """
    vol = annual_volatility(prices)
    return defined_sharpe(cagr(prices), risk_free_rate, vol)


def max_drawdown(prices: pd.Series) -> float:
    """Worst peak-to-trough decline, as a fraction.

    E.g. -0.30 means at some point the price fell 30% from its high.
    """
    cumulative = (1 + prices.pct_change().fillna(0)).cumprod()
    drawdown = cumulative / cumulative.cummax() - 1
    return float(drawdown.min())
