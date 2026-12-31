import pandas as pd

from src.backtest import align_to_benchmark
from src.backtest import ma_crossover_signal
import pytest


def test_alignment_keeps_only_shared_nonmissing_dates():
    dates = pd.date_range("2024-01-01", periods=4)
    prices = pd.Series([10.0, 11.0, None], index=dates[:3], name="stock")
    benchmark = pd.Series([20.0, 21.0, 22.0], index=dates[1:], name="benchmark")

    stock, bench = align_to_benchmark(prices, benchmark)

    pd.testing.assert_series_equal(stock, prices.iloc[1:2])
    pd.testing.assert_series_equal(bench, benchmark.iloc[:1])


def test_alignment_with_no_shared_dates():
    prices = pd.Series([10.0], index=pd.to_datetime(["2024-01-01"]))
    benchmark = pd.Series([20.0], index=pd.to_datetime(["2024-01-02"]))
    stock, bench = align_to_benchmark(prices, benchmark)
    assert stock.empty and bench.empty


def test_trailing_crossover_and_missing_prices():
    dates = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.Series([100., 110., 120., 90., 100.], index=dates)
    assert ma_crossover_signal(prices, 2, 3).tolist() == [0, 0, 1, 0, 0]
    prices.iloc[2] = float("nan")
    with pytest.raises(ValueError, match="missing"):
        ma_crossover_signal(prices, 2, 3)


def test_benchmark_does_not_change_stock_results():
    from pathlib import Path
    from unittest.mock import patch
    from streamlit.testing.v1 import AppTest
    from src.backtest import backtest_strategy

    dates = pd.bdate_range("2022-01-03", periods=350)
    stock = pd.DataFrame({"Close": 100 + pd.Series(range(350), index=dates) % 47}, index=dates)
    benchmark = stock.iloc[30:].drop(dates[::10], errors="ignore").copy()
    page = Path(__file__).resolve().parents[1] / "pages/4_Strategy_Backtester.py"
    results = []
    with patch("src.market_data.get_price_history_cached",
               side_effect=lambda ticker, **kw: benchmark.copy() if ticker == "SPY" else stock.copy()), \
         patch("src.backtest.backtest_strategy", wraps=backtest_strategy) as run:
        for enabled in (False, True):
            app = AppTest.from_file(page).run()
            app.checkbox[0].set_value(enabled)
            run.reset_mock()
            app.run()
            assert not app.exception
            prices, signal = run.call_args_list[0].args[:2]
            results.append((prices.copy(), signal.copy(), backtest_strategy(prices, signal)))
    pd.testing.assert_series_equal(results[0][0], results[1][0])
    pd.testing.assert_series_equal(results[0][1], results[1][1])
    pd.testing.assert_series_equal(results[0][2]["equity_curve"], results[1][2]["equity_curve"])


@pytest.mark.parametrize("missing", [False, True])
def test_page_handles_short_or_missing_history(missing):
    from pathlib import Path
    from unittest.mock import patch
    from streamlit.testing.v1 import AppTest

    dates = pd.bdate_range("2024-01-01", periods=10)
    data = pd.DataFrame({"Close": [100.] * 10}, index=dates)
    if missing:
        data.iloc[3, 0] = float("nan")
    page = Path(__file__).resolve().parents[1] / "pages/4_Strategy_Backtester.py"
    with patch("src.market_data.get_price_history_cached", return_value=data):
        app = AppTest.from_file(page).run()
    assert not app.exception
    assert any("missing" in e.value for e in app.error) if missing else bool(app.warning)
    assert not app.metric
