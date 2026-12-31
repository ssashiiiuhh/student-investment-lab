"""Tests for src/risk.py — the Risk Analytics module.

Covers: dashboard metrics against known series, beta correctness,
missing-data handling (no zero substitution), interpretation flags,
validation errors, and determinism.
"""
import numpy as np
import pandas as pd
import pytest

from src.risk import (
    CONCENTRATION_THRESHOLD,
    CORRELATION_FLAG_THRESHOLD,
    drawdown_series,
    interpret_risks,
    risk_dashboard,
)


def series(*values) -> pd.Series:
    return pd.Series([float(v) for v in values], index=pd.date_range("2021-01-01", periods=len(values)))


def two_stock_prices() -> dict[str, pd.Series]:
    """Deterministic pair: one gainer, one loser."""
    dates = pd.date_range("2021-01-01", periods=60, freq="B")
    a = pd.Series(np.linspace(100, 150, 60), index=dates)
    b = pd.Series(np.linspace(100, 80, 60), index=dates)
    return {"AAA": a, "BBB": b}


# ------------------------------------------------------------- basics

def test_dashboard_returns_all_metrics():
    result = risk_dashboard(two_stock_prices(), {"AAA": 0.5, "BBB": 0.5},
                            two_stock_prices()["AAA"])
    for key in ("annual_return", "annual_volatility", "max_drawdown", "sharpe",
                "beta", "cumulative_return", "value_path", "drawdown_series",
                "rolling_volatility", "correlation", "period", "weights", "interpretation"):
        assert key in result, f"missing key {key}"


def test_beta_is_one_when_portfolio_equals_benchmark():
    """If the portfolio *is* the benchmark, beta must be ~1."""
    bench = series(100, 110, 90, 120, 130)
    result = risk_dashboard({"AAPL": bench}, {"AAPL": 1.0}, bench, min_history_days=1)
    assert result["beta"] == pytest.approx(1.0, abs=1e-9)


def test_beta_is_negative_for_inverse_portfolio():
    """A portfolio whose daily returns mirror the benchmark has beta = -1.

    The inverse price series is built as cumprod(1 - r) where r are the
    benchmark's returns, so its daily return is exactly -benchmark_ret.
    """
    dates = pd.date_range("2021-01-01", periods=40)
    bench = pd.Series(np.linspace(100, 130, 40), index=dates)
    bench_ret = bench.pct_change()
    inverse = pd.Series(np.cumprod(1.0 - bench_ret.fillna(0.0)) * 100, index=dates)
    result = risk_dashboard({"X": inverse}, {"X": 1.0}, bench, min_history_days=1)
    assert result["beta"] == pytest.approx(-1.0, abs=1e-9)


def test_beta_is_nan_when_benchmark_is_constant():
    bench = pd.Series([100.0] * 30, index=pd.date_range("2021-01-01", periods=30))
    result = risk_dashboard({"A": bench, "B": bench}, {"A": 0.5, "B": 0.5}, bench)
    assert np.isnan(result["beta"])


def test_anti_correlated_holdings_give_negative_correlation():
    r = pd.Series(np.linspace(0.01, 0.02, 30), index=pd.date_range("2021-01-01", periods=30))
    prices = {"A": (1 + r).cumprod() * 100, "B": (1 - r).cumprod() * 100}
    result = risk_dashboard(prices, {"A": 0.5, "B": 0.5}, r * 100 + 100)
    assert result["correlation"].iloc[0, 1] == pytest.approx(-1.0)


# ----------------------------------------------------- alignment

def test_dates_are_aligned_not_filled():
    """Absent benchmark dates are aligned without filling prices."""
    a = series(100, 105, 110, 115)
    b = pd.Series([100.0, 108.0, 112.0], index=a.index[[0, 2, 3]])
    aligned_a = a.loc[a.index.intersection(b.index)]
    assert aligned_a is not None and len(aligned_a) == 3
    # risk_dashboard aligns internally; verify its value_path length equals
    # the intersection size for a single holding + benchmark.
    result = risk_dashboard({"A": a}, {"A": 1.0}, b, min_history_days=1)
    assert len(result["value_path"]) == 3


def test_period_is_disclosed():
    result = risk_dashboard(two_stock_prices(), {"AAA": 0.5, "BBB": 0.5},
                            two_stock_prices()["AAA"])
    assert result["period"]["start"] == "2021-01-01"
    assert result["period"]["end"] == result["value_path"].index[-1].strftime("%Y-%m-%d")
    assert result["period"]["aligned_days"] == 60


# ---------------------------------------------------- drawdown

def test_drawdown_series_is_zero_or_negative():
    prices = two_stock_prices()
    result = risk_dashboard(prices, {"AAA": 0.6, "BBB": 0.4}, prices["AAA"])
    dd = result["drawdown_series"]
    assert (dd <= 1e-12).all()


def test_drawdown_series_detects_crash():
    """Peak 100 -> 150 -> 75 must show a -50% drawdown."""
    v = pd.Series([100.0, 150.0, 75.0], index=pd.date_range("2021-01-01", periods=3))
    result = risk_dashboard({"A": v}, {"A": 1.0}, v, min_history_days=1)
    assert result["max_drawdown"] == pytest.approx(-0.5)
    assert result["drawdown_series"].min() == pytest.approx(-0.5)


def test_drawdown_series_helper_matches_manual():
    v = pd.Series([100.0, 120.0, 90.0], index=pd.date_range("2021-01-01", periods=3))
    dd = drawdown_series(v)
    assert dd.iloc[-1] == pytest.approx(90 / 120 - 1)


# ------------------------------------------- rolling volatility

def test_rolling_volatility_has_expected_window():
    prices = two_stock_prices()
    result = risk_dashboard(prices, {"AAA": 0.5, "BBB": 0.5}, prices["AAA"], rolling_window=10)
    vol = result["rolling_volatility"]
    # The first point has no prior return, and each rolling window of 10
    # needs 10 observations, so the first 10 values stay NaN.
    assert vol.isna().sum() == 10
    assert vol.notna().sum() == 50


def test_rolling_volatility_is_non_negative():
    single = {"AAA": two_stock_prices()["AAA"]}
    result = risk_dashboard(single, {"AAA": 1.0}, single["AAA"], rolling_window=5)
    assert (result["rolling_volatility"].dropna() >= 0).all()


# ------------------------------------------------ interpretation

def test_interpretation_flags_high_correlation():
    prices = two_stock_prices()
    result = risk_dashboard(prices, {"AAA": 0.5, "BBB": 0.5}, prices["AAA"])
    notes = " ".join(result["interpretation"])
    # Perfectly correlated pair must be mentioned.
    assert "AAA" in notes and "BBB" in notes


def test_interpretation_flags_concentration():
    result = risk_dashboard(two_stock_prices(), {"AAA": 0.7, "BBB": 0.3}, two_stock_prices()["AAA"])
    assert any("AAA" in n and "concentration" in n.lower() for n in result["interpretation"])


def test_interpretation_below_threshold_not_flagged():
    corr = pd.DataFrame([[1.0, 0.3], [0.3, 1.0]], index=["A", "B"], columns=["A", "B"])
    notes = interpret_risks(0.15, 1.0, corr, {"A": 0.3, "B": 0.7})
    assert not any("A & B" in n for n in notes)


def test_thresholds_exist():
    assert CORRELATION_FLAG_THRESHOLD == 0.80
    assert CONCENTRATION_THRESHOLD == 0.40


# -------------------------------------------------- validation

def test_missing_holdings_raise():
    with pytest.raises(ValueError):
        risk_dashboard({}, {"A": 1.0}, series(100, 110))


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        risk_dashboard(two_stock_prices(), {"AAA": 0.6, "BBB": 0.5}, series(100, 110))


def test_empty_benchmark_raises():
    with pytest.raises(ValueError):
        risk_dashboard(two_stock_prices(), {"AAA": 0.5, "BBB": 0.5}, pd.Series(dtype=float))


def test_negative_benchmark_raises():
    bench = pd.Series([-5.0, 10.0, 12.0], index=pd.date_range("2021-01-01", periods=3))
    with pytest.raises(ValueError):
        risk_dashboard({"A": bench}, {"A": 1.0}, bench)


def test_short_history_raises():
    prices = {"A": series(100, 101)}
    with pytest.raises(ValueError):
        risk_dashboard(prices, {"A": 1.0}, series(100, 102))


def test_bad_rolling_window_raises():
    with pytest.raises(ValueError):
        risk_dashboard(two_stock_prices(), {"AAA": 0.5, "BBB": 0.5},
                      two_stock_prices()["AAA"], rolling_window=1)


# ------------------------------------------------- determinism

def test_results_are_deterministic():
    prices = two_stock_prices()
    r1 = risk_dashboard(prices, {"AAA": 0.5, "BBB": 0.5}, prices["AAA"])
    r2 = risk_dashboard(prices, {"AAA": 0.5, "BBB": 0.5}, prices["AAA"])
    assert r1["annual_return"] == r2["annual_return"]
    assert r1["max_drawdown"] == r2["max_drawdown"]
    assert r1["beta"] == r2["beta"]
    pd.testing.assert_series_equal(r1["drawdown_series"], r2["drawdown_series"])


def test_weighted_portfolio_is_between_holdings():
    """A 50/50 portfolio return cannot exceed the better holding nor fall below the worse."""
    prices = two_stock_prices()
    result = risk_dashboard(prices, {"AAA": 0.5, "BBB": 0.5}, prices["AAA"])
    a_ret = prices["AAA"].iloc[-1] / prices["AAA"].iloc[0] - 1
    b_ret = prices["BBB"].iloc[-1] / prices["BBB"].iloc[0] - 1
    assert min(a_ret, b_ret) <= result["cumulative_return"] <= max(a_ret, b_ret)


@pytest.mark.parametrize("multi", [False, True])
def test_ohlc_uses_close_for_risk_metrics(multi):
    dates = pd.bdate_range("2024-01-01", periods=4)
    close = pd.Series([100., 110., 99., 108.9], index=dates)
    frame = pd.DataFrame({"Open": [900., 800., 700., 600.], "Close": close})
    if multi:
        frame.columns = pd.MultiIndex.from_tuples([(c, "AAA") for c in frame.columns])
    result = risk_dashboard({"AAA": frame}, {"AAA": 1}, frame, min_history_days=2)
    pd.testing.assert_series_equal(result["benchmark_prices"], close, check_names=False)
    assert result["beta"] == pytest.approx(1)
    assert result["asset_volatility"]["AAA"] == pytest.approx(np.sqrt(.013333333333333334 * 252))


def test_asset_volatility_uses_aligned_interval_helper():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03",
                            "2024-01-04", "2024-01-05"])
    holding = pd.Series([100., 110., 999., 110., 121.], index=dates)
    benchmark = pd.Series([100., 101., 102., 103.], index=dates[[0, 1, 3, 4]])
    result = risk_dashboard({"A": holding}, {"A": 1}, benchmark, min_history_days=2)
    # Returns .1, 0, .1 span 1, 2, 1 weekdays. Drift = .2 / 4.
    variance = ((.1 - .05) ** 2 + (0 - 2 * .05) ** 2 / 2
                + (.1 - .05) ** 2) / 2
    assert result["asset_volatility"]["A"] == pytest.approx(np.sqrt(252 * variance))
    pd.testing.assert_series_equal(result["benchmark_prices"], benchmark)


def test_risk_page_charts_use_aligned_data_and_explain_negative_beta():
    from pathlib import Path
    from unittest.mock import patch
    from streamlit.testing.v1 import AppTest
    from src.calculations import annual_volatility
    from src.charts import cumulative_performance_chart, asset_volatility_chart

    dates = pd.bdate_range("2024-01-01", periods=50)
    holding = pd.DataFrame({"Open": 500., "Close": 100 + np.arange(50) ** 1.2}, index=dates)
    benchmark = pd.DataFrame({"Open": 900., "Close": 100 + np.arange(50)}, index=dates).drop(dates[10])
    page = Path(__file__).resolve().parents[1] / "pages/risk_analysis.py"
    with patch("src.market_data.get_price_history_cached",
               side_effect=lambda ticker, **kw: benchmark if ticker == "SPY" else holding), \
         patch("src.charts.cumulative_performance_chart", wraps=cumulative_performance_chart) as perf, \
         patch("src.charts.asset_volatility_chart", wraps=asset_volatility_chart) as vol:
        app = AppTest.from_file(page).run()
        app.text_input[0].set_value("AAPL:100")
        next(b for b in app.button if b.label == "Analyse risk").click().run()
    assert not app.exception
    assert not app.error
    paths = perf.call_args.args[0]
    assert paths["Benchmark"].index.equals(paths["Portfolio"].index)
    pd.testing.assert_series_equal(paths["Benchmark"], benchmark["Close"])
    assert vol.call_args.args[0]["AAPL"] == pytest.approx(
        annual_volatility(holding.loc[benchmark.index, "Close"])
    )
    assert any("inverse sensitivity" in c.value and "below −1" in c.value for c in app.caption)
