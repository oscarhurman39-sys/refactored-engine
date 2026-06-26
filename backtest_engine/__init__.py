"""
backtest_engine
===============
Honest backtesting harness.  Every strategy is guilty until proven innocent.

Quick start
-----------
    from backtest_engine.core import load_data, EFFECTIVE_COMMISSION, INITIAL_CASH
    from backtest_engine.bots import TrendFollowing, BuyAndHold
    from backtest_engine.reports import compute_metrics, generate_report
    from backtesting import Backtest

    data = load_data("SPY", "2010-01-01", "2023-12-31")
    res  = Backtest(data, TrendFollowing, cash=INITIAL_CASH,
                    commission=EFFECTIVE_COMMISSION).run()
    print(compute_metrics(res))
"""

__version__ = "0.1.0"
