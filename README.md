# Student Investment Research Lab

A financial research platform for analysing stocks, constructing
hypothetical portfolios, evaluating investment risk and backtesting
strategies.

Built with **Python + Streamlit + Pandas + NumPy + Plotly + yfinance**.

---

## 1. Setup

### Create a virtual environment

A virtual environment keeps this project's packages separate from other
Python projects on your machine:

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Run the app

```bash
streamlit run app.py
```

Your browser opens automatically at http://localhost:8501. Enter a ticker
(e.g. `AAPL`, `MSFT`, `KO`) in the sidebar and pick a period.

## 3. Run the tests

```bash
pytest
```

Tests cover the math (returns, CAGR, volatility, drawdown) and input
validation. They need no network access.

---

## Project structure

```
student-investment-lab/
├── app.py                 # Streamlit entry point (the only file you run)
├── requirements.txt     # Python dependencies
├── src/
│   ├── market_data.py   # fetches price history from Yahoo Finance + validation
│   ├── calculations.py  # pure math: returns, CAGR, volatility, drawdown
│   ├── portfolio.py      # weighted portfolio analysis
│   ├── backtest.py      # strategy backtesting (signal-based)
│   └── valuation.py      # Gordon Growth fair value, P/E, P/B
└── tests/
    ├── test_calculations.py
    ├── test_validation.py
    └── test_backtest_valuation.py
```

**Why this split?** Each module does one job, so charts and logic
never reach into the API directly, and the math can be tested without
Streamlit.

## Notes

- Market data comes from Yahoo Finance via `yfinance`; results are cached
  for 1 hour by Streamlit to avoid repeated API calls.
- Sections for portfolio builder, backtests and valuation are visible
  placeholders — they fill in as the project grows.

## Portfolio calculation assumption (daily rebalancing)

`src/portfolio.py` computes portfolio returns assuming the portfolio is
**rebalanced to target weights every day**: each asset contributes
exactly its weight to that day's return, and the excess is reset.

How this differs from **buy-and-hold**:

- *Buy-and-hold*: you buy once and never trade. Weights drift with
  prices — the winner grows past its target share and the loser
  shrinks. Returns come only from each asset's own price path.
- *Daily rebalancing* (this project): every day you force weights back
  to target, trimming the winner and topping up the loser. This cuts
  volatility but caps upside.

So portfolio figures here are a **stylized benchmark**, not identical to
simply holding the assets. The same assumption also applies to
`src/backtest.py` signal execution (decisions act on the next day).