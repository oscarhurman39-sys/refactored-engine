import unittest

import pandas as pd

from backtest_harness import BacktestHarness


class BacktestAccountingTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2026-01-01", periods=4, freq="D")
        self.data = pd.DataFrame({
            "Close": [100.0, 110.0, 99.0, 99.0],
            "Volume": [1000, 1000, 1000, 1000],
        }, index=index)

    def test_entry_cost_is_charged(self):
        harness = BacktestHarness(initial_capital=100.0, commission=0.01, slippage_bps=0)
        signals = pd.Series([1.0, 1.0, 1.0, 1.0], index=self.data.index)
        result = harness.run_backtest(self.data, signals, lag_signal=False)
        self.assertAlmostEqual(result["equity_curve"].iloc[0], 99.0)

    def test_flip_has_single_market_return_and_two_sided_turnover(self):
        harness = BacktestHarness(initial_capital=100.0, commission=0.0, slippage_bps=0)
        signals = pd.Series([1.0, -1.0, -1.0, 0.0], index=self.data.index)
        result = harness.run_backtest(self.data, signals, lag_signal=True)
        # +10% while long, then +10% while short; no duplicated transition return.
        self.assertAlmostEqual(result["final_value"], 121.0)


if __name__ == "__main__":
    unittest.main()
