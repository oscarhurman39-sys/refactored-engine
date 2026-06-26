"""All strategy classes, importable from ``backtest_engine.bots``."""
from backtest_engine.bots.bot1_trend import BuyAndHold, TrendFollowing
from backtest_engine.bots.bot2_meanrev import MeanReversion
from backtest_engine.bots.bot3_breakout import Breakout
from backtest_engine.bots.bot4_pairs import PairsTrading, find_cointegrated_pair
from backtest_engine.bots.bot5_voltarget import VolTarget
from backtest_engine.bots.bot6_ml import MLSignal, MLSignal_WalkForward
from backtest_engine.bots.ensemble import Ensemble, RiskManagedStrategy, RiskManagedTrend

__all__ = [
    "BuyAndHold",
    "TrendFollowing",
    "MeanReversion",
    "Breakout",
    "PairsTrading",
    "find_cointegrated_pair",
    "VolTarget",
    "MLSignal",
    "MLSignal_WalkForward",
    "Ensemble",
    "RiskManagedStrategy",
    "RiskManagedTrend",
]
