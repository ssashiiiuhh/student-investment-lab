"""
Portfolio analysis
==================
Builds a weighted portfolio from tickers + weights and reports basic
portfolio statistics.

Why weights must sum to 100%:
    Weights are fractions of your capital assigned to each position
    (e.g. AAPL 60% + MSFT 40%). If they do not sum to 100%, the
    portfolio is either over- or under-invested relative to budget.

ASSUMPTION: REBALANCING
----------------------
Two methods are supported and clearly labelled:

buy_and_hold (DEFAULT)
    Each asset is bought once at the start with weight w_i and never
    traded again. The portfolio value path is:

        V(t) = sum_i w_i * P_i(t) / P_i(t0)

    Weights drift naturally with prices — the winner grows past its
    target share. This is the method required by the project spec.

daily_rebalanced
    Every day the portfolio is forced back to target weights.
    Returns are the weighted sum of daily returns, compounded.
    This lowers volatility but caps upside.

Individual stock contributions are reported for both methods so the
user can see which holdings drive performance.
"""
from __future__ import annotations

import pandas as pd

from src.calculations import annualized_covariance, cagr, defined_sharpe, return_volatility
import numpy as np
from src.market_data import validate_ticker

METHOD_BUY_AND_HOLD = "buy_and_hold"
METHOD_DAILY_REBALANCED = "daily_rebalanced"
METHODS = (METHOD_BUY_AND_HOLD, METHOD_DAILY_REBALANCED)

# Minimum number of aligned trading days required before annualised
# metrics are computed. Prevents meaningless CAGR/volatility on tiny samples.
MIN_ANALYSIS_DAYS = 20


def parse_portfolio_entries(text: str) -> list[tuple[str, float]]:
    """Parse a holdings string like ``"AAPL:60, MSFT:40"``.

    Returns a list of ``(ticker, weight_percent)`` pairs. Raises
    ValueError with a clear message for malformed input.
    """
    if not text or not text.strip():
        raise ValueError("Enter at least one holding, e.g. 'AAPL:60, MSFT:40'.")

    entries: list[tuple[str, float]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                f"Each holding must be 'TICKER:WEIGHT', got '{part}'. "
                "Example: 'AAPL:60, MSFT:40'."
            )
        ticker, weight_text = part.split(":", 1)
        try:
            weight = float(weight_text)
        except ValueError:
            raise ValueError(
                f"Weight '{weight_text}' for '{ticker.strip()}' is not a number."
            ) from None
        if weight <= 0:
            raise ValueError(
                f"Weight for '{ticker.strip()}' must be positive, got {weight}."
            )
        symbol = validate_ticker(ticker)
        if any(t == symbol for t, _ in entries):
            raise ValueError(f"Duplicate ticker: {symbol}.")
        entries.append((symbol, weight))

    if not entries:
        raise ValueError("No holdings found. Enter e.g. 'AAPL:60, MSFT:40'.")
    return entries


def validate_portfolio(tickers: list[str], weights: list[float]) -> dict[str, float]:
    """Validate tickers + weights.

    Rules:
      - every ticker must pass ``validate_ticker``
      - every weight must be positive ( > 0 )
      - weights must sum to 100 (within tolerance)

    Returns weights as fractions (0..1) so downstream maths is exact.
    """
    if not tickers:
        raise ValueError("Portfolio needs at least one ticker.")
    if len(tickers) != len(weights):
        raise ValueError("One weight is missing for some ticker.")

    normalized = [validate_ticker(t) for t in tickers]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Duplicate tickers are not allowed.")

    for t, w in zip(tickers, weights):
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ValueError(f"Weight for '{t}' must be a number, got {type(w).__name__}.")
        if not np.isfinite(w) or w <= 0:
            raise ValueError(f"Weight for '{t}' must be positive, got {w}.")

    total = sum(weights)
    if abs(total - 100.0) > 1e-6:
        raise ValueError(
            f"Portfolio weights must sum to 100%, got {total:.2f}%."
        )
    return {t: w / 100.0 for t, w in zip(tickers, weights)}


def align_price_data(prices: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Align every price series to the intersection of trading dates.

    Missing dates are *not* filled with zeros — a stock simply has no
    return on days it did not trade. Alignment keeps every series on
    the same calendar so comparisons are honest.
    """
    if not prices:
        raise ValueError("No price series provided.")

    common: pd.Index | None = None
    for name, series in prices.items():
        if series is None or series.empty:
            raise ValueError(f"No price data for '{name}'.")
        common = series.index if common is None else common.intersection(series.index)

    if common is None or len(common) < 2:
        raise ValueError("Need at least 2 aligned trading days to compare holdings.")
    return {name: series.loc[common] for name, series in prices.items()}


def portfolio_analysis(
    prices: dict[str, pd.Series],
    weights: dict[str, float] | list[float],
    method: str = METHOD_BUY_AND_HOLD,
    risk_free_rate: float = 0.04,
    min_history_days: int = MIN_ANALYSIS_DAYS,
    transaction_cost_bps: float = 0.0,
) -> dict:
    """Compute portfolio metrics for one method.

    Parameters
    ----------
    prices : {ticker: price series}
    weights : {ticker: fraction 0..1}, must sum to 1.0
    method : 'buy_and_hold' (default) or 'daily_rebalanced'
    risk_free_rate : used for the Sharpe ratio
    transaction_cost_bps : proportional fee per unit of bought or sold notional.
        Purchases are funded from initial capital. Rebalanced portfolios trade
        at every common close, including the final close. Fees reduce wealth
        before new target holdings are established. The initial fee is paid
        at time zero and is excluded from interval volatility.

    Returns
    -------
    dict with keys:
        method, cumulative_return, annual_return, volatility,
        max_drawdown, sharpe, contributions (per-ticker series),
        correlation (DataFrame), value_path (normalized series)
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Use one of {METHODS}.")
    if not np.isfinite(transaction_cost_bps) or not 0 <= transaction_cost_bps < 10000:
        raise ValueError("Transaction cost must be finite and satisfy 0 <= bps < 10,000.")
    fee_rate = transaction_cost_bps / 10000

    # yfinance may return a DataFrame per ticker; reduce each input to a
    # single adjusted-close Series so dict construction stays valid.
    normalized_prices: dict[str, pd.Series] = {}
    for t, p in prices.items():
        series = p["Close"] if isinstance(p, pd.DataFrame) else p
        if isinstance(series, pd.DataFrame):  # e.g. MultiIndex columns
            series = series.iloc[:, 0]
        normalized_prices[t] = series
    prices = normalized_prices

    if isinstance(weights, dict):
        if set(weights) != set(prices):
            raise ValueError("Weight tickers must match price tickers.")
        tickers = list(weights.keys())
        weight_values = list(weights.values())
    else:
        # Allow a plain list aligned with the order of `prices`.
        if len(weights) != len(prices):
            raise ValueError(
                "Weights list must match the number of tickers in prices."
            )
        tickers = list(prices.keys())
        weight_values = list(weights)
    # validate_portfolio works in percent units (matching user input);
    # convert fractions to percent here so the sum check is consistent.
    weights = validate_portfolio(tickers, [w * 100 for w in weight_values])
    aligned = align_price_data(prices)
    for ticker, series in aligned.items():
        if not series.index.is_unique or not series.index.is_monotonic_increasing:
            raise ValueError(f"Dates for '{ticker}' must be unique and sorted.")
        if not np.isfinite(series.to_numpy(dtype=float)).all() or (series <= 0).any():
            raise ValueError(f"Prices for '{ticker}' must be finite and positive on all aligned dates.")

    if len(aligned[next(iter(aligned))]) < min_history_days:
        raise ValueError(
            f"Not enough history: only {len(next(iter(aligned.values())))} aligned days, "
            f"need at least {MIN_ANALYSIS_DAYS}. Choose a longer period."
        )

    # Daily returns on the aligned calendar (NaN on the first day).
    returns = pd.DataFrame({t: p.pct_change() for t, p in aligned.items()})

    if method == METHOD_BUY_AND_HOLD:
        # Normalize each asset to its first price, then take the weighted
        # sum: no trading after day one, so weights drift with prices.
        normalized = pd.concat(
            [ (p / p.iloc[0]).rename(t) for t, p in aligned.items() ], axis=1
        )
        port_value = (normalized * pd.Series(weights)).sum(axis=1)
        # Contribution of each asset = its own total return * weight.
        contributions = {
            t: w * (aligned[t].iloc[-1] / aligned[t].iloc[0] - 1)
            for t, w in weights.items()
        }
    else:  # daily_rebalanced
        # Each day: weighted return across assets, then compound.
        daily_rebal = returns.mul(pd.Series(weights), axis=1).sum(axis=1)
        port_value = (1 + daily_rebal).cumprod()
        # Daily contributions = weight * daily return; summing them gives
        # the pre-compounding attribution (documented in README).
        contributions = {t: returns[t] * w for t, w in weights.items()}

    # Invest the initial dollar after paying the purchase fee. The purchase
    # notional is 1 / (1 + fee_rate), since the fee is paid from the same dollar.
    initial_value = 1 / (1 + fee_rate)
    total_cost = 1 - initial_value
    if fee_rate:
        if method == METHOD_BUY_AND_HOLD:
            port_value = port_value * initial_value
            contributions = {
                t: w * (initial_value * aligned[t].iloc[-1] / aligned[t].iloc[0] - 1)
                for t, w in weights.items()
            }
        else:
            # Rebalance at each observed close, including the final close.
            # Fees reduce wealth before computing the new target holdings.
            targets = np.array([weights[t] for t in returns.columns], dtype=float)
            asset_returns = returns.iloc[1:].to_numpy()
            values = [initial_value]
            net_contributions = np.full(returns.shape, np.nan)
            net_contributions[0] = -total_cost * targets
            for i, r in enumerate(asset_returns, start=1):
                gross_return = float(targets @ r)
                growth = 1 + gross_return
                drifted = targets * (1 + r) / growth
                # Solve fee = rate * sum(abs(post-fee target - drifted weight)).
                # The fee is measured against pre-trade wealth.
                fee = 0.0
                if np.max(np.abs(targets - drifted)) > 1e-14:
                    low, high = 0.0, 1.0
                    for _ in range(50):
                        fee = (low + high) / 2
                        required = fee_rate * np.abs((1 - fee) * targets - drifted).sum()
                        if fee < required:
                            low = fee
                        else:
                            high = fee
                    fee = (low + high) / 2
                pretrade_value = values[-1] * growth
                total_cost += pretrade_value * fee
                values.append(pretrade_value * (1 - fee))
                net_contributions[i] = (1 - fee) * targets * r - fee * targets
            port_value = pd.Series(values, index=returns.index)
            contributions = {
                t: pd.Series(net_contributions[:, i], index=returns.index)
                for i, t in enumerate(returns.columns)
            }

    daily = port_value.pct_change()
    volatility = return_volatility(daily)
    covariance = annualized_covariance(returns)
    scale = np.sqrt(np.diag(covariance))
    correlation = covariance.div(scale, axis=0).div(scale, axis=1)
    # CAGR and drawdown include the initial purchase fee relative to the
    # original dollar, even though the first plotted value is post-fee.
    if fee_rate:
        years = max((port_value.index[-1] - port_value.index[0]).days, 1) / 365.25
        annual_return = float(port_value.iloc[-1] ** (1 / years) - 1)
    else:
        annual_return = float(cagr(port_value))
    drawdown = port_value / port_value.cummax().clip(lower=1.0) - 1
    return {
        "method": method,
        "cumulative_return": float(port_value.iloc[-1] - 1),
        "annual_return": annual_return,
        "volatility": volatility,
        "max_drawdown": float(drawdown.min()),
        "drawdown": drawdown,
        "sharpe": defined_sharpe(annual_return, risk_free_rate, volatility),
        "transaction_cost_bps": transaction_cost_bps,
        "total_transaction_cost": float(total_cost),
        "contributions": contributions,
        "correlation": correlation,
        "value_path": port_value,
    }
