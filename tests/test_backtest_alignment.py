import pandas as pd

from src.backtest import align_to_benchmark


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
