"""
Company research
================
Company overview, financial statements, profitability and valuation for a
single ticker, built on Yahoo Finance data.

Design rules (same spirit as src/risk.py):
- Pure functions only: no Streamlit rendering here, so every calculation
  can be unit-tested independently.
- Missing values are never zero-filled: a metric that Yahoo does not
  report stays ``NaN`` and is labelled "Not available" in the UI.
- Trailing vs forward metrics are kept separate: trailing figures come
  from the *reported* statements, forward figures from analyst consensus
  (``forwardPE`` / ``forwardEps``) and are labelled as estimates.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import yfinance as yf

from src.market_data import validate_ticker

#: Placeholder shown in the UI when Yahoo does not report a value.
NOT_AVAILABLE = "Not available"

#: Preferred income-statement line items (first match wins).
_REVENUE_ROWS = ("Total Revenue", "Operating Revenue")
_GROSS_PROFIT = "Gross Profit"
_OPERATING_INCOME = "Operating Income"
_NET_INCOME = ("Net Income", "Net Income From Continuing Operations")
_EPS = ("Diluted EPS", "Basic EPS")
_EQUITY = ("Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest")


def _first_present(statements: pd.DataFrame, names: tuple[str, ...]) -> pd.Series | None:
    """Return the first row whose label matches, or None if absent."""
    for name in names:
        if name in statements.index:
            return statements.loc[name]
    return None


def get_company_profile(ticker: str) -> dict:
    """Return the company overview for one ticker.

    Contains name, sector, industry, business description, quote type,
    reporting currency and the retrieval date so the reader knows when the
    snapshot was taken. Missing fields are reported as ``None`` — never
    invented.
    """
    ticker = validate_ticker(ticker)
    info = yf.Ticker(ticker).info or {}
    return {
        "ticker": ticker,
        "name": info.get("shortName") or info.get("longName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "description": info.get("longBusinessSummary"),
        "quote_type": info.get("quoteType"),
        "currency": info.get("financialCurrency") or info.get("currency"),
        "price": info.get("currentPrice") or info.get("regularMarketPrice"),
        "shares_outstanding": info.get("sharesOutstanding"),
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "price_to_book": info.get("priceToBook"),
        "retrieved_at": dt.date.today().isoformat(),
    }


def annual_statements(ticker: str) -> pd.DataFrame:
    """Annual income statement for one ticker (most recent first, as Yahoo returns)."""
    statements = yf.Ticker(ticker).income_stmt
    if statements is None or statements.empty:
        raise ValueError(f"No annual financial statements returned for '{ticker}'.")
    return statements


def annual_balance_sheet(ticker: str) -> pd.DataFrame:
    """Annual balance sheet for one ticker (most recent first, as Yahoo returns)."""
    balance = yf.Ticker(ticker).balance_sheet
    if balance is None or balance.empty:
        return pd.DataFrame()
    return balance


def financial_history(statements: pd.DataFrame) -> pd.DataFrame:
    """Annual revenue, net income, EPS and their year-over-year growth.

    Returns a frame indexed by fiscal-year end date with columns:
    ``revenue``, ``net_income``, ``eps``, ``revenue_growth``,
    ``earnings_growth``. Growth uses the previous *reported* year; when a
    year is missing the growth stays NaN instead of being fabricated.
    """
    ordered = statements.sort_index()  # oldest -> newest
    revenue = _first_present(ordered, _REVENUE_ROWS)
    net_income = _first_present(ordered, _NET_INCOME)
    eps = _first_present(ordered, _EPS)

    if revenue is None and net_income is None and eps is None:
        # Nothing reported at all — return an empty frame rather than
        # filling with zeros.
        return pd.DataFrame(columns=["revenue", "net_income", "eps",
                                     "revenue_growth", "earnings_growth", "net_margin"])

    revenue_growth = revenue.pct_change() if revenue is not None else None
    earnings_growth = net_income.pct_change() if net_income is not None else None
    net_margin = net_income / revenue if net_income is not None else None

    return pd.DataFrame(
        {
            "revenue": revenue,
            "net_income": net_income,
            "eps": eps,
            "revenue_growth": revenue_growth,
            "earnings_growth": earnings_growth,
            "net_margin": net_margin,
        }
    ).sort_index()


def profitability(statements: pd.DataFrame, equity: pd.Series | None = None) -> pd.DataFrame:
    """Gross / operating / net margins and return on equity.

    ``equity`` is total shareholders' equity from the balance sheet. When it
    is missing, ROE is NaN rather than a guess.
    """
    revenue = _first_present(statements, _REVENUE_ROWS)
    gross_profit = _first_present(statements, (_GROSS_PROFIT,))
    operating_income = _first_present(statements, (_OPERATING_INCOME,))
    net_income = _first_present(statements, _NET_INCOME)
    equity_total = equity if equity is not None else _first_present(statements, _EQUITY)
    if equity_total is not None and not isinstance(equity_total, pd.Series):
        equity_total = None  # non-series input → ROE unavailable rather than wrong

    if revenue is None:
        # Nothing reported at all — keep the frame empty rather than
        # filling zeros so the chart shows gaps.
        return pd.DataFrame(columns=["gross_margin", "operating_margin", "net_margin", "roe"])

    def _ratio(numerator):
        return numerator / revenue if numerator is not None else float("nan")

    return pd.DataFrame(
        {
            "gross_margin": _ratio(gross_profit),
            "operating_margin": _ratio(operating_income),
            "net_margin": _ratio(net_income),
            # ROE only when equity is a real series; never a silent zero.
            "roe": net_income / equity_total if equity_total is not None else float("nan"),
        }
    )


def valuation_snapshot(profile: dict) -> dict:
    """P/E, P/B and earnings yield, clearly split trailing vs forward.

    Trailing metrics describe the last reported fiscal year; forward
    metrics are analyst consensus estimates and are labelled as such.
    """
    price = profile.get("price")
    trailing_pe = profile.get("trailing_pe")
    forward_pe = profile.get("forward_pe")
    pb = profile.get("price_to_book")

    # Forward EPS implied by the forward P/E (price / forwardPE). Only
    # reported when both price and forward P/E exist — never invented.
    forward_eps = price / forward_pe if price and forward_pe else None

    return {
        "price": price,
        "trailing_pe": trailing_pe,
        "forward_pe": forward_pe,
        "forward_eps": forward_eps,
        "pb_ratio": pb,
        "earnings_yield": 1.0 / trailing_pe if trailing_pe else None,
    }


def interpret_company(profile: dict, history: pd.DataFrame) -> dict:
    """Research interpretation: strengths, weaknesses and risks.

    Deterministic, rules-based reading of the *reported* numbers so a student
    can see why each statement was made. Missing inputs simply produce no
    claim (never a zero).
    """
    strengths: list[str] = []
    weaknesses: list[str] = []
    risks: list[str] = []

    def _last(frame: pd.DataFrame, column: str) -> float | None:
        """Last non-NaN value of a column, or None if absent."""
        if column not in frame.columns:
            return None
        series = frame[column].dropna()
        return float(series.iloc[-1]) if len(series) else None

    latest_growth = _last(history, "revenue_growth")
    latest_margin = _last(history, "net_margin")

    if latest_growth is not None:
        if latest_growth >= 0.10:
            strengths.append(f"Revenue grew {latest_growth:.0%} in the latest fiscal year.")
        elif latest_growth < 0:
            weaknesses.append(f"Revenue declined {abs(latest_growth):.0%} in the latest fiscal year.")

    if latest_margin is not None:
        if latest_margin >= 0.15:
            strengths.append(f"Net margin of {latest_margin:.0%} shows pricing power.")
        elif latest_margin < 0.05:
            weaknesses.append(f"Thin net margin ({latest_margin:.0%}) leaves little cushion.")

    forward_pe = profile.get("forward_pe")
    if forward_pe is not None:
        if forward_pe > 30:
            risks.append(
                f"Forward P/E of {forward_pe:.1f} is expensive versus the broad market; "
                "expectations may be priced in."
            )
        elif forward_pe < 12:
            weaknesses.append(f"Forward P/E of {forward_pe:.1f} suggests low growth expectations.")

    if profile.get("quote_type") and str(profile["quote_type"]).upper() not in {"EQUITY", "ETF"}:
        risks.append(
            f"Quote type is '{profile['quote_type']}' — fundamentals may differ from a plain stock."
        )

    return {"strengths": strengths, "weaknesses": weaknesses, "risks": risks}


# ----------------------------------------------------------------------
# Financial fundamentals (FEATURE 1) — annual statements + cash flow
# ----------------------------------------------------------------------

#: Canonical fundamentals line items. Each maps to the first matching row
#: label in the relevant Yahoo Finance statement (first match wins, so
#: tickers that report "Operating Revenue" instead of "Total Revenue" still
#: resolve). ``None`` means the line is simply not reported — it is never
#: zero-filled.
FUNDAMENTAL_LINES = {
    "revenue": ("Total Revenue", "Operating Revenue"),
    "gross_profit": ("Gross Profit",),
    "operating_income": ("Operating Income",),
    "net_income": ("Net Income", "Net Income From Continuing Operations"),
    "diluted_eps": ("Diluted EPS",),
    "total_assets": ("Total Assets",),
    "total_liabilities": ("Total Liabilities Net Minority Interest", "Total Liabilities"),
    "shareholders_equity": ("Stockholders Equity", "Common Stock Equity",
                           "Total Equity Gross Minority Interest"),
    "operating_cash_flow": ("Operating Cash Flow",),
    "capital_expenditure": ("Capital Expenditure",),
    "free_cash_flow": ("Free Cash Flow",),
}

#: Which statement each fundamentals line comes from.
_FUNDAMENTAL_SOURCE = {
    "revenue": "income",
    "gross_profit": "income",
    "operating_income": "income",
    "net_income": "income",
    "diluted_eps": "income",
    "total_assets": "balance",
    "total_liabilities": "balance",
    "shareholders_equity": "balance",
    "operating_cash_flow": "cashflow",
    "capital_expenditure": "cashflow",
    "free_cash_flow": "cashflow",
}


def annual_cashflow_statements(ticker: str) -> pd.DataFrame:
    """Annual cash-flow statement for one ticker (most recent first, as Yahoo returns)."""
    flow = yf.Ticker(ticker).cashflow
    if flow is None or flow.empty:
        return pd.DataFrame()
    return flow


def financial_statements_from_frames(income: pd.DataFrame, balance: pd.DataFrame,
                                    cashflow: pd.DataFrame) -> pd.DataFrame:
    """Merge the three statement frames into one fundamentals frame.

    Pure function: no network access, so it is unit-testable. Raises
    ``ValueError`` when none of the three statements has any usable line.
    """
    rows: dict[str, pd.Series] = {}
    sources = {"income": income, "balance": balance, "cashflow": cashflow}
    for name, line_labels in FUNDAMENTAL_LINES.items():
        frame = sources[_FUNDAMENTAL_SOURCE[name]]
        if frame is not None and not frame.empty:
            row = _first_present(frame, line_labels)
            if row is not None:
                rows[name] = row
    if not rows:
        raise ValueError("No financial statements available to merge.")
    return pd.DataFrame(rows).sort_index()


def financial_statements(ticker: str, quarterly: bool = False) -> pd.DataFrame:
    """Fundamentals frame for one ticker: income statement + balance sheet + cash flow.

    Returns a DataFrame indexed by fiscal-period end dates with columns:
    ``revenue``, ``gross_profit``, ``operating_income``, ``net_income``,
    ``diluted_eps``, ``total_assets``, ``total_liabilities``,
    ``shareholders_equity``, ``operating_cash_flow``,
    ``capital_expenditure``, ``free_cash_flow``.

    ``quarterly=False`` (default) returns reported annual figures;
    ``quarterly=True`` returns the quarterly statements so the UI can
    label them separately. A line Yahoo does not report stays NaN — the
    frame never fabricates it. Raises ``ValueError`` only when *nothing*
    is reported at all.
    """
    ticker = validate_ticker(ticker)
    t = yf.Ticker(ticker)
    income = t.quarterly_income_stmt if quarterly else t.income_stmt
    balance = t.quarterly_balance_sheet if quarterly else t.balance_sheet
    cashflow = t.quarterly_cashflow if quarterly else t.cashflow
    return financial_statements_from_frames(income, balance, cashflow)


def financial_ratios(statements: pd.DataFrame) -> pd.DataFrame:
    """Core fundamentals ratios from a :func:`financial_statements` frame.

    Computes per fiscal period: revenue growth, earnings growth, gross
    margin, operating margin, net margin, ROE, debt-to-equity and free
    cash flow margin. Each ratio is ``NaN`` when its inputs are missing or
    its denominator is zero — never invented. Growth ratios use the
    previous *reported* period, so the first period is NaN (as with a
    single-year history).
    """
    if statements is None or statements.empty:
        return pd.DataFrame(columns=list(FUNDAMENTAL_LINES.keys()) + ["_ratio_notes"])

    revenue = statements.get("revenue")
    gross_profit = statements.get("gross_profit")
    operating_income = statements.get("operating_income")
    net_income = statements.get("net_income")
    equity = statements.get("shareholders_equity")
    liabilities = statements.get("total_liabilities")
    fcf = statements.get("free_cash_flow")

    def _safe_div(numerator, denominator):
        """Divide, mapping zero denominators to NaN (not inf)."""
        if numerator is None or denominator is None:
            return None
        return numerator / denominator.replace(0, float("nan"))

    ratios = pd.DataFrame(index=statements.index)
    ratios["revenue_growth"] = revenue.pct_change() if revenue is not None else None
    if net_income is not None:
        growth = net_income.pct_change()
        # Growth between two negative or two positive years is meaningful; a
        # sign flip (e.g. -10 -> +5) makes the percentage misleading, so it
        # stays NaN and ratio_explanations says why.
        prior = net_income.shift(1)
        ratios["earnings_growth"] = growth.where((net_income >= 0) & (prior >= 0))
    else:
        ratios["earnings_growth"] = None
    ratios["gross_margin"] = _safe_div(gross_profit, revenue)
    ratios["operating_margin"] = _safe_div(operating_income, revenue)
    ratios["net_margin"] = _safe_div(net_income, revenue)
    ratios["roe"] = _safe_div(net_income, equity)
    ratios["debt_to_equity"] = _safe_div(liabilities, equity)
    ratios["fcf_margin"] = _safe_div(fcf, revenue)
    return ratios


def ratio_explanations(ratios: pd.DataFrame, statements: pd.DataFrame | None = None) -> list[str]:
    """Explain, per ratio column, why a value may be missing.

    Returns one note per ratio whose latest value is unavailable, so the
    UI can state *why* instead of silently showing a blank. When
    ``statements`` is given, the note distinguishes "line not reported"
    from "reported but ambiguous" (e.g. earnings growth across a sign flip).
    """
    notes: list[str] = []
    if ratios is None or ratios.empty:
        return notes

    inputs = {
        "revenue_growth": "revenue",
        "earnings_growth": "net_income",
        "gross_margin": "gross_profit",
        "operating_margin": "operating_income",
        "net_margin": "net_income",
        "roe": "net_income + shareholders_equity",
        "debt_to_equity": "total_liabilities + shareholders_equity",
        "fcf_margin": "free_cash_flow",
    }
    for ratio, rationale in inputs.items():
        if ratio not in ratios.columns:
            continue
        if ratios[ratio].notna().any():
            continue
        if statements is not None and ratio == "earnings_growth":
            ni = statements.get("net_income")
            if ni is not None and ni.notna().any() and (ni < 0).any():
                notes.append(
                    "earnings growth: not meaningful where net income crosses "
                    "between profit and loss — left blank rather than misleading."
                )
                continue
        notes.append(f"{ratio.replace('_', ' ')}: not calculable — {rationale} not reported.")
    return notes