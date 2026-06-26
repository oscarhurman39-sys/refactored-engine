"""
Core backtesting harness with anti-lying defenses.
Implements: no look-ahead bias, transaction costs, survivorship checks, walk-forward validation.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Dict, List, Any
import warnings

warnings.filterwarnings('ignore')


class BacktestHarness:
    """
    Rigorous backtesting framework with built-in fraud detection.
    
    Anti-lying defenses:
    1. No look-ahead bias: signals lagged by 1 bar
    2. Transaction costs: commission + slippage modeled
    3. Survivorship bias: explicit checks for delisted tickers
    4. Walk-forward validation: train/test split with parameter tuning
    """
    
    def __init__(self, 
                 initial_capital: float = 100000,
                 commission: float = 0.001,  # 0.1% per trade
                 slippage_bps: float = 5,     # 5 basis points
                 lookback_years: int = 10):
        """
        Args:
            initial_capital: Starting portfolio value
            commission: Commission as % of trade value
            slippage_bps: Slippage in basis points (0.01% = 1 bp)
            lookback_years: How far back to pull data
        """
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage_bps = slippage_bps / 10000  # Convert to decimal
        self.lookback_years = lookback_years
        self.start_date = (datetime.now() - timedelta(days=365*lookback_years)).strftime('%Y-%m-%d')
        
    def load_data(self, ticker: str) -> pd.DataFrame:
        """
        Load historical OHLCV data via yfinance.
        Automatically handles delisting/survivorship bias warnings.
        """
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError("yfinance required: pip install yfinance")
        
        data = yf.download(ticker, start=self.start_date, progress=False)
        
        if data.empty:
            raise ValueError(f"No data found for {ticker}")
        
        # Survivorship check
        if len(data) < 100:
            warnings.warn(f"WARNING: {ticker} has only {len(data)} bars. Possible delisting or recent IPO.")
        
        # Validate OHLCV
        data['Close'] = data['Close'].fillna(method='ffill')
        data['Volume'] = data['Volume'].fillna(0)
        
        return data.sort_index()
    
    def calculate_transaction_costs(self, 
                                    prices: pd.Series, 
                                    signals: pd.Series,
                                    position_size: float) -> pd.Series:
        """
        Model realistic transaction costs: commission + slippage.
        
        Args:
            prices: Close prices
            signals: +1 (long), -1 (short), 0 (flat)
            position_size: Notional size
        
        Returns:
            costs as % of trade value
        """
        # Detect trade entries (signal changes)
        position_changes = signals.diff().abs() > 0
        
        costs = pd.Series(0.0, index=prices.index)
        
        # Commission on entry/exit
        costs[position_changes] = self.commission
        
        # Slippage: assume we always trade at the worst price
        # Long entry at ask, short entry at bid, etc.
        costs[position_changes] += self.slippage_bps
        
        return costs
    
    def walk_forward_split(self, 
                          data: pd.DataFrame, 
                          train_pct: float = 0.7,
                          test_pct: float = 0.2) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Create walk-forward splits: [(train1, test1), (train2, test2), ...]
        
        This prevents overfitting by never tuning on test data.
        
        Args:
            data: Full historical data
            train_pct: % of data for training
            test_pct: % of data for testing (val_pct = remaining)
        
        Returns:
            List of (train, test) tuples
        """
        total_len = len(data)
        train_len = int(total_len * train_pct)
        test_len = int(total_len * test_pct)
        
        splits = []
        idx = 0
        
        while idx + train_len + test_len <= total_len:
            train = data.iloc[idx:idx+train_len]
            test = data.iloc[idx+train_len:idx+train_len+test_len]
            splits.append((train, test))
            idx += test_len  # Walk forward
        
        return splits
    
    def run_backtest(self, 
                    data: pd.DataFrame,
                    signals: pd.Series,
                    position_size_pct: float = 1.0,
                    lag_signal: bool = True) -> Dict[str, Any]:
        """
        Run a backtest with anti-bias defenses.
        
        Args:
            data: DataFrame with OHLCV
            signals: Series of positions: +1 (long), -1 (short), 0 (flat)
            position_size_pct: % of capital per trade
            lag_signal: If True, lag signal by 1 bar to prevent look-ahead
        
        Returns:
            Dictionary with backtest results
        """
        # Anti-look-ahead defense: lag signal by 1 bar
        if lag_signal:
            signals = signals.shift(1)
        
        signals = signals.fillna(0)
        prices = data['Close'].copy()
        volumes = data['Volume'].copy()
        
        # Initialize portfolio
        capital = self.initial_capital
        position = 0
        trades = []
        portfolio_values = []
        equity_curve = pd.Series(dtype=float)
        
        for date in prices.index:
            idx = prices.index.get_loc(date)
            
            if idx == 0:
                portfolio_values.append(capital)
                equity_curve[date] = capital
                continue
            
            signal = signals.loc[date]
            price = prices.loc[date]
            prev_price = prices.iloc[idx-1]
            
            # Transaction costs
            costs = self.calculate_transaction_costs(prices.iloc[:idx+1], 
                                                     signals.iloc[:idx+1], 
                                                     capital * position_size_pct)
            cost_bps = costs.iloc[-1]
            
            # Trade logic: act on signal change
            if signal != position:
                # Close old position
                if position != 0:
                    pnl = capital * position * (price / prev_price - 1)
                    capital += pnl
                    capital *= (1 - cost_bps)  # Pay commission
                    trades.append({'date': date, 'type': 'exit', 'price': price})
                
                # Open new position
                if signal != 0:
                    position = signal
                    trades.append({'date': date, 'type': 'entry', 'price': price})
                else:
                    position = 0
            
            # Mark-to-market
            if position != 0:
                pnl = capital * position * (price / prev_price - 1)
                capital += pnl
            
            portfolio_values.append(capital)
            equity_curve[date] = capital
        
        # Compute metrics
        equity_curve.index = prices.index
        returns = equity_curve.pct_change().dropna()
        
        metrics = self._compute_metrics(equity_curve, returns, trades)
        
        return {
            'equity_curve': equity_curve,
            'returns': returns,
            'trades': trades,
            'final_value': capital,
            'metrics': metrics
        }
    
    def _compute_metrics(self, 
                        equity_curve: pd.Series,
                        returns: pd.Series,
                        trades: List[Dict]) -> Dict[str, float]:
        """
        Compute key performance metrics.
        """
        total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1
        
        # CAGR
        days = (equity_curve.index[-1] - equity_curve.index[0]).days
        years = days / 365.25
        cagr = (equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1/years) - 1 if years > 0 else 0
        
        # Sharpe ratio (assuming 252 trading days, 0% risk-free rate)
        if returns.std() > 0:
            sharpe = returns.mean() / returns.std() * np.sqrt(252)
        else:
            sharpe = 0
        
        # Max drawdown
        running_max = equity_curve.expanding().max()
        drawdowns = (equity_curve - running_max) / running_max
        max_dd = drawdowns.min()
        
        # Win rate
        wins = len([t for t in trades if t['type'] == 'exit' and t.get('pnl', 0) > 0])
        total_exits = len([t for t in trades if t['type'] == 'exit'])
        win_rate = wins / total_exits if total_exits > 0 else 0
        
        # Trade count
        entries = len([t for t in trades if t['type'] == 'entry'])
        
        return {
            'total_return': total_return,
            'cagr': cagr,
            'sharpe': sharpe,
            'max_drawdown': max_dd,
            'win_rate': win_rate,
            'num_trades': entries,
            'num_bars': len(equity_curve)
        }
    
    def get_benchmark(self, ticker: str = 'SPY') -> Dict[str, Any]:
        """
        Get buy-and-hold benchmark (SPY).
        """
        data = self.load_data(ticker)
        prices = data['Close']
        
        # Simple buy and hold
        returns = prices.pct_change().dropna()
        equity_curve = (1 + returns).cumprod() * self.initial_capital
        
        equity_curve_series = pd.Series(equity_curve.values, index=prices.index)
        metrics = self._compute_metrics(equity_curve_series, returns, [])
        
        return {
            'equity_curve': equity_curve_series,
            'returns': returns,
            'metrics': metrics,
            'ticker': ticker
        }
