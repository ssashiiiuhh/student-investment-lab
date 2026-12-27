"""
Valuation
=========
Basic valuation helpers. The first real metric lives here: intrinsic
value via the Gordon Growth dividend model, which is easy to explain:

    fair_value = dividend_next_year / (required_return - growth_rate)

Meaning: a stock worth its dividends grows them at ``growth`` forever;
you demand at least ``required_return`` per year, so higher
dividends with lower required return => higher fair value.

Later phases will add P/E and P/B screens without touching the app.
"""
from __future__ import annotations


def gordon_growth_value(dividend: float, growth: float, required_return: float) -> float:
    """Fair value estimate per the Gordon Growth model."""
    if dividend <= 0:
        raise ValueError("Dividend must be positive.")
    if growth >= required_return:
        raise ValueError(
            "Growth rate must be lower than required return "
            "(otherwise the formula diverges)."
        )
    if growth < 0:
        raise ValueError("Growth rate cannot be negative.")
    return float((dividend * (1 + growth)) / (required_return - growth))


def pe_ratio(price: float, earnings: float) -> float:
    """Price-to-Earnings ratio. Returns NaN when earnings are missing."""
    if price <= 0 or earnings <= 0:
        return float("nan")
    return float(price / earnings)


def pb_ratio(price: float, book_value: float) -> float:
    """Price-to-Book ratio."""
    if price <= 0 or book_value <= 0:
        return float("nan")
    return float(price / book_value)