"""
ENHANCED PAIRS TRADING MODULE
Integrates with the unified backtest engine for Bot 4.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import logging

try:
    import statsmodels.api as sm
    from statsmodels.tsa.stattools import coint
except ImportError:
    sm = None

logger = logging.getLogger(__name__)


@dataclass
class PairsConfig:
    """Configuration for pairs trading strategy."""
    ticker1: str = "SPY"
    ticker2: str = "QQQ"
    start: str = "2010-01-01"
    end: str = "2023-01-01"
    lookback: int = 60                # rolling regression window
    entry_z: float = 2.0              # z-score for entry threshold
    exit_z: float = 0.5               # z-score for exit threshold
    slippage_bps: float = 5.0         # basis points per side
    initial_capital: float = 100_000.0
    min_commission: float = 0.0


class EnhancedPairsTrader:
    """
    Enhanced pairs trading with:
    - Cointegration testing (Johansen test option)
    - Rolling hedge ratio via OLS
    - Stateful position management
    - Dual-leg slippage & commissions
    - Market-neutral long/short mechanics
    """
    
    def __init__(self, config: PairsConfig, data1: Optional[pd.DataFrame] = None, 
                 data2: Optional[pd.DataFrame] = None):
        """
        Initialize pairs trader.
        If data1/data2 not provided, they will be fetched via yfinance.
        """
        self.config = config
        self.data1 = data1
        self.data2 = data2
        self.spread = None
        self.hedge_ratio = None
        self.zscore = None
        self.signal = None
        
    def fetch_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch historical data for both tickers."""
        if self.data1 is None or self.data2 is None:
            import yfinance as yf
            logger.info(f"Downloading {self.config.ticker1} and {self.config.ticker2}...")
            self.data1 = yf.download(self.config.ticker1, start=self.config.start, 
                                     end=self.config.end, progress=False)
            self.data2 = yf.download(self.config.ticker2, start=self.config.start,
                                     end=self.config.end, progress=False)
            
            # Clean multi-index columns
            if isinstance(self.data1.columns, pd.MultiIndex):
                self.data1.columns = self.data1.columns.droplevel(1)
            if isinstance(self.data2.columns, pd.MultiIndex):
                self.data2.columns = self.data2.columns.droplevel(1)
            
            self.data1 = self.data1[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            self.data2 = self.data2[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        
        # Align on common dates
        common = self.data1.index.intersection(self.data2.index)
        self.data1 = self.data1.loc[common]
        self.data2 = self.data2.loc[common]
        
        return self.data1, self.data2
    
    def test_cointegration(self) -> Tuple[float, float, bool]:
        """
        Engle-Granger cointegration test.
        Returns (coint_stat, crit_value_5pct, is_cointegrated).
        """
        if sm is None:
            logger.warning("statsmodels not available, skipping cointegration test")
            return np.nan, np.nan, False
        
        prices1 = self.data1['Close'].values
        prices2 = self.data2['Close'].values
        
        try:
            score, pvalue, _ = coint(prices1, prices2)
            # At 5% significance level, coint pvalue < 0.05 indicates cointegration
            is_coint = pvalue < 0.05
            return score, pvalue, is_coint
        except Exception as e:
            logger.warning(f"Cointegration test failed: {e}")
            return np.nan, np.nan, False
    
    def calculate_spread_and_hedge(self) -> pd.DataFrame:
        """
        Calculate rolling hedge ratio via OLS and resulting spread.
        Returns DataFrame with spread, hedge_ratio, zscore columns.
        """
        if sm is None:
            logger.error("statsmodels required for pairs trading")
            raise ImportError("statsmodels not available")
        
        prices1 = self.data1['Close']
        prices2 = self.data2['Close']
        
        log1 = np.log(prices1)
        log2 = np.log(prices2)
        
        spread = pd.Series(index=prices1.index, dtype=float, name='Spread')
        hedge = pd.Series(index=prices1.index, dtype=float, name='Hedge_Ratio')
        zscore = pd.Series(index=prices1.index, dtype=float, name='ZScore')
        
        for i in range(self.config.lookback, len(prices1)):
            try:
                # Rolling OLS: log(price1) ~ log(price2)
                x = sm.add_constant(log2.iloc[i - self.config.lookback:i].values)
                y = log1.iloc[i - self.config.lookback:i].values
                model = sm.OLS(y, x).fit()
                
                # Extract hedge ratio (slope)
                beta = model.params.iloc[1]
                alpha = model.params.iloc[0]
                hedge.iloc[i] = beta
                
                # Calculate residual (spread)
                spread.iloc[i] = log1.iloc[i] - beta * log2.iloc[i] - alpha
            except Exception as e:
                logger.debug(f"OLS fit failed at index {i}: {e}")
                continue
        
        # Calculate z-scores of the spread
        for i in range(self.config.lookback, len(spread)):
            win = spread.iloc[i - self.config.lookback:i].dropna()
            if len(win) < 10:
                continue
            mu = win.mean()
            sigma = win.std()
            if sigma > 0:
                zscore.iloc[i] = (spread.iloc[i] - mu) / sigma
        
        self.spread = spread
        self.hedge_ratio = hedge
        self.zscore = zscore
        
        return pd.DataFrame({'Spread': spread, 'Hedge_Ratio': hedge, 'ZScore': zscore})
    
    def generate_signals(self) -> pd.Series:
        """
        Generate trading signals based on z-score.
        Returns Series: 1 (long t1 short t2), -1 (short t1 long t2), 0 (flat).
        """
        signal = pd.Series(0, index=self.zscore.index, dtype=int, name='Signal')
        
        for i in range(1, len(signal)):
            z = self.zscore.iloc[i]
            prev_signal = signal.iloc[i - 1]
            
            if np.isnan(z):
                signal.iloc[i] = 0
                continue
            
            # Entry logic
            if prev_signal == 0:
                if z > self.config.entry_z:
                    signal.iloc[i] = 1   # spread high: short t1, long t2
                elif z < -self.config.entry_z:
                    signal.iloc[i] = -1  # spread low: long t1, short t2
                else:
                    signal.iloc[i] = 0
            # Exit logic
            else:
                if abs(z) < self.config.exit_z:
                    signal.iloc[i] = 0   # close position
                else:
                    signal.iloc[i] = prev_signal  # stay in position
        
        self.signal = signal
        return signal
    
    def run(self) -> pd.DataFrame:
        """
        Execute full pairs backtest pipeline.
        Returns DataFrame with Strategy_Equity, Benchmark_Equity, and associated metrics.
        """
        logger.info(f"Pairs Trading: {self.config.ticker1} vs {self.config.ticker2}")
        
        # Fetch data
        self.fetch_data()
        
        # Cointegration check (informational)
        coint_stat, pvalue, is_coint = self.test_cointegration()
        logger.info(f"Cointegration: stat={coint_stat:.4f}, pvalue={pvalue:.4f}, cointegrated={is_coint}")
        
        # Calculate spread and hedge ratio
        self.calculate_spread_and_hedge()
        
        # Generate signals
        self.generate_signals()
        
        # Build returns
        prices1 = self.data1['Close']
        prices2 = self.data2['Close']
        ret1 = prices1.pct_change().fillna(0)
        ret2 = prices2.pct_change().fillna(0)
        
        # Strategy return: market-neutral combination
        # Signal 1: short t1 (-ret1), long t2 (+ret2)
        # Signal -1: long t1 (+ret1), short t2 (-ret2)
        strat_gross_ret = pd.Series(0.0, index=prices1.index)
        strat_gross_ret[self.signal == 1] = -ret1[self.signal == 1] + ret2[self.signal == 1]
        strat_gross_ret[self.signal == -1] = ret1[self.signal == -1] - ret2[self.signal == -1]
        
        # Friction costs (two legs)
        pos_change = np.abs(self.signal.diff()).fillna(0)
        slippage_cost = pos_change * self.config.slippage_bps / 10000.0 * 2  # two sides
        commission = (pos_change > 0) * self.config.min_commission * 2 / self.config.initial_capital
        
        strat_net_ret = strat_gross_ret - slippage_cost - commission
        
        # Benchmark: equal-weight buy-and-hold of both legs
        bench_ret = (ret1 + ret2) / 2
        
        # Equity curves
        strat_equity = self.config.initial_capital * (1 + strat_net_ret).cumprod()
        bench_equity = self.config.initial_capital * (1 + bench_ret).cumprod()
        
        # Assemble result DataFrame
        result = pd.DataFrame({
            'Close_T1': prices1,
            'Close_T2': prices2,
            'Spread': self.spread,
            'ZScore': self.zscore,
            'Signal': self.signal,
            'Strategy_Gross_Ret': strat_gross_ret,
            'Slippage_Cost': slippage_cost,
            'Commission': commission,
            'Strategy_Net_Simple_Ret': strat_net_ret,
            'Benchmark_Simple_Ret': bench_ret,
            'Strategy_Equity': strat_equity,
            'Benchmark_Equity': bench_equity,
            'Trade_Indicator': pos_change > 0
        })
        
        logger.info(f"Pairs backtest completed. Final equity: ${strat_equity.iloc[-1]:,.0f}")
        return result


def run_pairs_4(harness_config) -> pd.DataFrame:
    """
    Wrapper function to integrate EnhancedPairsTrader with the unified harness.
    Accepts a harness_config object with ticker, start_date, end_date, slippage_bps.
    """
    pc = PairsConfig(
        ticker1="SPY",
        ticker2="QQQ",
        start=harness_config.start_date,
        end=harness_config.end_date,
        slippage_bps=harness_config.slippage_bps,
        initial_capital=harness_config.initial_capital,
        lookback=harness_config.pairs_lookback,
        entry_z=harness_config.pairs_entry_z,
        exit_z=harness_config.pairs_exit_z
    )
    trader = EnhancedPairsTrader(pc)
    return trader.run()
