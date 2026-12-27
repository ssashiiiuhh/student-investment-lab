# Student Investment Research Lab

A Python and Streamlit application for exploring company fundamentals, hypothetical portfolios, risk, valuation and trading signals. The lab provides an interactive setting for learning how financial assumptions affect research outputs.

## Research objectives

- Examine reported financial statements alongside market prices and valuation ratios.
- Compare portfolio construction methods and evaluate exposure to market risk.
- Explore how discount rates and growth assumptions affect intrinsic value estimates.
- Evaluate a moving-average strategy using historical prices and explicit timing assumptions.

## Features

| Module | Capabilities |
| --- | --- |
| Market overview | Explore historical prices and return, volatility and drawdown measures for a ticker. |
| Company Research | Review company profiles, financial statements, profitability, financial ratios and trailing or forward valuation measures. |
| Portfolio Builder | Enter holdings and weights, choose buy-and-hold or daily rebalancing, and examine allocation, returns, correlations and contributions. |
| Risk Analytics | Compare a portfolio with a benchmark using volatility, drawdown, beta, correlation and rolling volatility. |
| DCF Valuation | Estimate value using discounted free cash flow to the firm (FCFF), adjust forecast assumptions and inspect sensitivity to WACC and terminal growth. |
| Strategy Backtester | Test a moving-average crossover with configurable windows, compare with buy-and-hold and an optional benchmark, and inspect equity and drawdown paths. |

## Technology and architecture

- **Python** implements the financial calculations and input validation.
- **Streamlit** provides the multipage interface and caches price-history requests.
- **pandas and NumPy** handle time series and numerical operations.
- **Plotly** renders interactive charts.
- **yfinance** retrieves market data and company information from Yahoo Finance.
- **pytest** runs the automated tests.

The entry point and pages collect inputs and display results. Modules in `src/` separate data retrieval, financial calculations and chart construction. Tests exercise the underlying calculations and validation independently of the interface.

## macOS setup

Install Python 3 and Git, then clone the repository and create a virtual environment from its root.

```bash
git clone https://github.com/ssashiiiuhh/student-investment-lab.git
cd student-investment-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dependencies are pinned in `requirements.txt`. Use a Python version supported by those packages.

## Launch and test

Start the application from the project root with the virtual environment active.

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, usually http://localhost:8501. Enter a ticker such as `AAPL`, `MSFT` or `KO` and use the sidebar to navigate between pages.

Run the full test suite from the project root.

```bash
python -m pytest
```

Some data retrieval checks may require network access.

## Financial methodology and assumptions

- **Returns and risk:** Total return compares ending and starting prices. CAGR uses elapsed calendar time. Volatility and covariance use 252 sessions per year. For gaps, the estimator scales return residuals by elapsed weekdays, using a constant per-session drift. The calendar assumes Monday–Friday and does not know exchange holidays. Sharpe uses CAGR less the risk-free rate divided by annualized volatility and is undefined when volatility is zero. Drawdown measures the decline from a running peak.
- **Portfolios:** Holdings are aligned on common dates. Buy-and-hold allows weights to drift; daily rebalancing resets target weights at each observed common close. With missing dates, this is a common-observation rebalancing model. These portfolios do not model execution costs.
- **Risk:** Beta measures sensitivity to benchmark returns using covariance divided by benchmark variance. Results depend on the benchmark, observation window and risk-free rate.
- **DCF:** FCFF combines after-tax operating profit, depreciation and amortization, capital expenditure and changes in working capital. Forecast cash flows and a perpetual-growth terminal value are discounted at WACC. WACC must exceed terminal growth. Missing cash or debt inputs may be treated as zero with a warning.
- **Backtesting:** A close-based signal sets the target exposure for the next observed return interval. The model rebalances from the drifted stock weight to the target, pays proportional fees on traded notional before the interval return, and assumes cash earns zero. It does not force liquidation at the end or model slippage, spreads or market impact.

## Data sources and limitations

Yahoo Finance data is accessed through the unofficial `yfinance` library. Price history requests use adjusted prices and are cached for one hour. Availability, coverage, reporting conventions and data quality may vary by ticker. Missing fields can limit valuation and ratio analysis.

Historical results do not predict future returns. DCF outputs depend heavily on assumptions. The application is intended for education and research and does not provide personalized investment advice.

## Project structure

```text
app.py                       Streamlit entry point and portfolio builder
pages/
  company_research.py        Company research interface
  risk_analysis.py           Risk dashboard
  dcf_valuation.py           DCF interface
  4_Strategy_Backtester.py    Strategy backtesting interface
src/
  market_data.py             Data retrieval and input validation
  company_research.py        Fundamentals and financial ratios
  calculations.py            Return and risk calculations
  portfolio.py               Portfolio construction and analysis
  risk.py                    Benchmark and risk analytics
  dcf.py                     FCFF valuation and sensitivity
  valuation.py               Valuation helpers
  backtest.py                Signals and backtesting
  charts.py                  Chart construction
tests/                       Automated tests
requirements.txt             Python dependencies
```

## Future development

Potential extensions include:

- Add slippage and market-impact assumptions to execution.
- Support exchange-specific calendars for interval estimation.
- Expand deterministic data fixtures for offline testing.
- Add more strategy rules and out-of-sample evaluation.
- Improve data provenance and expose additional valuation scenarios.
