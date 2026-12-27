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
    return float(prices.pct_change().std() * np.sqrt(252))


def sharpe(prices: pd.Series, risk_free_rate: float = 0.04) -> float:
    """Sharpe ratio: excess return per unit of risk.

    (CAGR - risk-free rate) / volatility. Above 1 is considered good.
    """
    vol = annual_volatility(prices)
    if vol == 0:
        return 0.0
    return float(cagr(prices) - risk_free_rate) / vol


def max_drawdown(prices: pd.Series) -> float:
    """Worst peak-to-trough decline, as a fraction.

    E.g. -0.30 means at some point the price fell 30% from its high.
    """
    cumulative = (1 + prices.pct_change().fillna(0)).cumprod()
    drawdown = cumulative / cumulative.cummax() - 1
    return float(drawdown.min())