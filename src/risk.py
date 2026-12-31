"""
Risk analytics
==============
Computes the risk dashboard for a set of holdings against a benchmark:

    risk_dashboard(prices, weights, benchmark, ...) -> dict

The result contains annualised return, annualised volatility,
max drawdown, Sharpe ratio, beta against the benchmark, a drawdown
series, rolling volatility, the correlation matrix, and interpretation
notes — all from *real* fetched prices, never from fill-ins.

Design rules honoured here
--------------------------
* Pure functions only (no Streamlit), so everything is unit-testable.
* Metrics reuse src.calculations (annual_volatility, cagr, max_drawdown)
  and src.portfolio.align_price_data — no duplicated maths.
* Alignment is the intersection of trading calendars (same rule as the
  rest of the app), so a stock that did not trade simply has no return
  that day; missing prices are never substituted with zeros.
* The risk-free rate is an explicit parameter (default 4%); it is never
  hidden inside the maths.
* Rolling volatility keeps NaN where the window is not yet full — no
  fabricated early values.
* Deterministic: no random numbers, no survivorship tricks. Same
  inputs always give the same outputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.calculations import (
    annualized_covariance, annual_volatility, cagr, max_drawdown, return_volatility,
    rolling_return_volatility,
)
from src.portfolio import METHOD_BUY_AND_HOLD, align_price_data, portfolio_analysis, validate_portfolio

# Pairs with correlation >= this value are flagged as highly correlated.
CORRELATION_FLAG_THRESHOLD = 0.80
# A single holding at/above this fraction of the portfolio is a
# concentration risk.
CONCENTRATION_THRESHOLD = 0.40

# Sentinel key used when aligning the benchmark alongside holdings.
BENCHMARK_KEY = "__benchmark__"


def _to_price_series(value) -> pd.Series:
    """Normalise a price input to a 1-D Series.

    yfinance returns ``(field, ticker)`` MultiIndex columns for single
    tickers; accept both plain Series and those DataFrames by pulling the
    Close column when present.
    """
    if isinstance(value, pd.DataFrame):
        if "Close" in value.columns:
            out = value["Close"]
            if isinstance(out, pd.DataFrame):
                if out.shape[1] != 1:
                    raise ValueError("Expected one Close series per ticker.")
                return out.iloc[:, 0]
            return out
        if value.shape[1] == 1:
            # A page already flattened to a single column (e.g. after
            # benchmark["Close"]); accept it rather than double-extracting.
            return value.iloc[:, 0]
        raise ValueError("DataFrame price input must contain a 'Close' column.")
    if not isinstance(value, pd.Series):
        raise ValueError("Price inputs must be pandas Series or DataFrames.")
    return value


def _validate_benchmark(benchmark) -> pd.Series:
    """Guard the benchmark series before any metric is computed."""
    if benchmark is None or (hasattr(benchmark, "empty") and benchmark.empty):
        raise ValueError("Benchmark series is missing or empty.")
    benchmark = _to_price_series(benchmark)
    if benchmark.empty:
        raise ValueError("Benchmark series is empty.")
    if not np.isfinite(benchmark.to_numpy(dtype=float)).all() or (benchmark <= 0).any():
        raise ValueError("Benchmark prices must be finite and positive.")
    if not benchmark.index.is_unique or not benchmark.index.is_monotonic_increasing:
        raise ValueError("Benchmark dates must be unique and sorted.")
    return benchmark


def risk_dashboard(
    prices: dict[str, pd.Series],
    weights: dict[str, float],
    benchmark: pd.Series,
    risk_free_rate: float = 0.04,
    rolling_window: int = 30,
    min_history_days: int = 20,
) -> dict:
    """Compute the risk dashboard for ``prices`` vs ``benchmark``.

    Parameters
    ----------
    prices : {ticker: price series} for the holdings being analysed.
    weights : fractions (0..1) per ticker; must sum to 1.0.
    benchmark : price series of the benchmark (e.g. SPY). Aligned on the
        *intersection* of trading dates, so the comparison starts on the
        first date every party has data.
    risk_free_rate : explicit input used for the Sharpe ratio.
    rolling_window : window (in trading days) for the rolling volatility.

    Returns
    -------
    dict with keys: annual_return, annual_volatility, max_drawdown,
    sharpe, beta, cumulative_return, value_path, drawdown_series,
    rolling_volatility, correlation, period (start/end/days),
    weights, interpretation.
    """
    if rolling_window < 2:
        raise ValueError("Rolling window must be at least 2 trading days.")
    benchmark = _validate_benchmark(benchmark)
    # Normalise any yfinance DataFrames to plain close-price series so the
    # alignment and maths below operate on simple 1-D series.
    prices = {t: _to_price_series(p) for t, p in prices.items()}

    # 1. Align everything (holdings + benchmark) on common dates.
    aligned = align_price_data({**prices, BENCHMARK_KEY: benchmark})
    aligned_holdings = {t: aligned[t] for t in prices}

    # 2. Portfolio analysis: reuse the single source of truth in
    #    src/portfolio.py (buy-and-hold value path, drawdown, etc.).
    portfolio = _portfolio_summary(aligned_holdings, weights, min_history_days, risk_free_rate)

    value_path = portfolio["value_path"]
    benchmark_returns = aligned[BENCHMARK_KEY].pct_change()

    # 3. Portfolio daily returns. NOTE: annual_volatility() applies
    #    pct_change internally, so pass *prices* (value_path), not returns.
    port_returns = value_path.pct_change()
    annual_vol = return_volatility(port_returns)

    # 4. Beta against the benchmark: cov(portfolio, benchmark) / var(benchmark)
    #    on aligned daily returns. pandas' cov skips NaN pairwise, so the
    #    first row (which is NaN after pct_change) does not poison the result.
    #    If the benchmark never moves, beta is undefined -> NaN.
    cov = annualized_covariance(pd.DataFrame({"portfolio": port_returns, "benchmark": benchmark_returns}))
    benchmark_var = float(cov.loc["benchmark", "benchmark"])
    beta = float(cov.loc["portfolio", "benchmark"] / benchmark_var) if benchmark_var > 1e-24 else float("nan")

    # 5. Rolling volatility: windowed std of daily returns, annualised.
    #    The first (window - 1) values stay NaN so nothing is invented.
    rolling_vol = rolling_return_volatility(port_returns, rolling_window)

    return {
        "annual_return": float(cagr(value_path)),
        "annual_volatility": annual_vol,
        "max_drawdown": float(max_drawdown(value_path)),
        "sharpe": portfolio["sharpe"],
        "beta": beta,
        "cumulative_return": float(value_path.iloc[-1] - 1),
        "value_path": value_path,
        "benchmark_prices": aligned[BENCHMARK_KEY],
        "asset_volatility": {ticker: annual_volatility(series)
                             for ticker, series in aligned_holdings.items()},
        "drawdown_series": drawdown_series(value_path),
        "rolling_volatility": rolling_vol,
        "correlation": portfolio["correlation"],
        "period": {
            "start": str(value_path.index[0].date()),
            "end": str(value_path.index[-1].date()),
            "aligned_days": len(value_path),
        },
        "weights": {t: float(w) for t, w in weights.items()},
        "interpretation": interpret_risks(
            annual_volatility=annual_vol,
            beta=beta,
            correlation=portfolio["correlation"],
            weights={t: float(w) for t, w in weights.items()},
        ),
    }


def _portfolio_summary(prices: dict[str, pd.Series], weights: dict[str, float],
                       min_history_days: int, risk_free_rate: float = 0.04) -> dict:
    """Thin wrapper so risk_dashboard reuses the single portfolio_analysis."""
    return portfolio_analysis(prices, weights, method=METHOD_BUY_AND_HOLD,
                              min_history_days=min_history_days, risk_free_rate=risk_free_rate)


def drawdown_series(value_path: pd.Series) -> pd.Series:
    """Time series of drawdown from the running peak of ``value_path``.

    0 at every new high; negative in between. Same definition as
    :func:`src.calculations.max_drawdown`, but kept as a series so the
    drawdown chart can show *when* the worst drop happened.
    """
    return value_path / value_path.cummax() - 1.0


def interpret_risks(
    annual_volatility: float,
    beta: float,
    correlation: pd.DataFrame,
    weights: dict[str, float],
) -> list[str]:
    """Turn dashboard numbers into plain-language notes.

    Returns a list of interpretation strings covering:
      * highly correlated pairs (diversification limits),
      * concentration risks,
      * what beta means for this portfolio.
    """
    notes: list[str] = []

    # --- Highly correlated holdings -------------------------------
    if correlation is not None and correlation.shape[0] >= 2:
        flagged = []
        for a in correlation.columns:
            for b in correlation.columns:
                if a >= b:
                    continue
                c = correlation.loc[a, b]
                if pd.notna(c) and c >= CORRELATION_FLAG_THRESHOLD:
                    flagged.append(f"{a} & {b} ({c:.2f})")
        if flagged:
            notes.append(
                "Highly correlated holdings: " + ", ".join(flagged)
                + ". These pairs move together, so they provide less "
                "diversification benefit than it appears."
            )

    # --- Concentration ------------------------------------------
    for ticker, w in weights.items():
        if w >= CONCENTRATION_THRESHOLD:
            notes.append(
                f"{ticker} is {w:.0%} of the portfolio — a concentration "
                "risk. If it falls, the portfolio falls with it."
            )

    # --- Beta -------------------------------------------------
    if pd.isna(beta):
        notes.append(
            "Beta is undefined here because the benchmark's returns do not "
            "vary over this period (zero variance)."
        )
    elif beta > 1.2:
        notes.append(
            f"Beta {beta:.2f}: the portfolio tends to amplify market moves — "
            "expect bigger swings than the benchmark in both directions."
        )
    elif beta < 0.8:
        notes.append(
            f"Beta {beta:.2f}: the portfolio is more defensive than the "
            "benchmark — smaller swings, but also less upside in rallies."
        )
    else:
        notes.append(
            f"Beta {beta:.2f}: the portfolio tends to move roughly with the "
            "benchmark."
        )

    return notes
