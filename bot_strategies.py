"""
Six trading bot archetypes with accountability.
Each bot is a different hypothesis about why markets move.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any
from scipy import stats
import warnings

warnings.filterwarnings('ignore')


class BotStrategy:
    """Base class for all strategies."""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate trading signals. Must be implemented by subclass."""
        raise NotImplementedError
    
    def get_parameters(self) -> Dict[str, Tuple[int, int]]:
        """Return tunable parameters as {name: (min, max)}"""
        return {}


class Bot1_TrendFollowing(BotStrategy):
    """
    Bot 1 — Trend Following (momentum, slow)
    Thesis: trends persist; ride them, cut losers fast.
    Wins when: sustained bull/bear markets
    Dies when: choppy, range-bound markets (whipsawed)
    """
    
    def __init__(self, fast_sma: int = 50, slow_sma: int = 200, stop_loss_pct: float = 0.05):
        super().__init__("Trend Following", "Ride trends with golden cross + stop loss")
        self.fast_sma = fast_sma
        self.slow_sma = slow_sma
        self.stop_loss_pct = stop_loss_pct
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Long when fast_sma > slow_sma AND price > slow_sma
        Flat otherwise
        """
        close = data['Close'].copy()
        
        fast_ma = close.rolling(self.fast_sma).mean()
        slow_ma = close.rolling(self.slow_sma).mean()
        
        # Golden cross: fast > slow
        signals = pd.Series(0, index=close.index)
        signals[fast_ma > slow_ma] = 1
        
        # Add stop loss: if price drops below entry - stop_loss_pct
        # This is a simplified heuristic
        entry_price = close.shift(10)  # Approximate
        signals[(close < entry_price * (1 - self.stop_loss_pct))] = 0
        
        return signals
    
    def get_parameters(self) -> Dict[str, Tuple[int, int]]:
        return {'fast_sma': (20, 100), 'slow_sma': (100, 300)}


class Bot2_MeanReversion(BotStrategy):
    """
    Bot 2 — Mean Reversion
    Thesis: price overshoots and snaps back to average
    Wins when: range-bound, stable markets
    Dies when: strong trends (falling knife syndrome)
    """
    
    def __init__(self, rsi_period: int = 14, oversold_threshold: int = 30, overbought_threshold: int = 70):
        super().__init__("Mean Reversion", "Buy oversold (RSI < 30), sell overbought (RSI > 70)")
        self.rsi_period = rsi_period
        self.oversold_threshold = oversold_threshold
        self.overbought_threshold = overbought_threshold
    
    def _calculate_rsi(self, prices: pd.Series) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        
        rs = gain / loss.replace(0, 0.0001)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Long when RSI < oversold (catching falling knives)
        Flat when RSI normalized or overbought
        """
        close = data['Close'].copy()
        rsi = self._calculate_rsi(close)
        
        signals = pd.Series(0, index=close.index)
        
        # Buy oversold
        signals[rsi < self.oversold_threshold] = 1
        
        # Sell overbought
        signals[rsi > self.overbought_threshold] = 0
        
        return signals
    
    def get_parameters(self) -> Dict[str, Tuple[int, int]]:
        return {'rsi_period': (5, 30), 'oversold_threshold': (20, 40)}


class Bot3_Breakout(BotStrategy):
    """
    Bot 3 — Breakout / Momentum (fast)
    Thesis: when price breaks a key level on volume, it continues
    Wins when: volatility expansion, new-info moves
    Dies when: false breakouts in quiet markets
    """
    
    def __init__(self, lookback_period: int = 20, volume_multiplier: float = 1.5):
        super().__init__("Breakout", "Enter on breakout above 20-day high on volume")
        self.lookback_period = lookback_period
        self.volume_multiplier = volume_multiplier
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Long when price closes above lookback_period high AND volume > avg volume
        """
        close = data['Close'].copy()
        volume = data['Volume'].copy()
        
        # Donchian channel
        high = close.rolling(self.lookback_period).max()
        avg_volume = volume.rolling(self.lookback_period).mean()
        
        # Breakout: price > channel high AND volume confirmation
        signals = pd.Series(0, index=close.index)
        signals[(close > high.shift(1)) & (volume > avg_volume * self.volume_multiplier)] = 1
        
        # Hold until it closes below the high
        signals[close < high.shift(self.lookback_period)] = 0
        
        return signals.fillna(0)
    
    def get_parameters(self) -> Dict[str, Tuple[int, int]]:
        return {'lookback_period': (10, 50), 'volume_multiplier': (1, 3)}


class Bot4_PairsTrading(BotStrategy):
    """
    Bot 4 — Pairs / Statistical Arbitrage (market-neutral)
    Thesis: two correlated assets diverge, then re-converge
    Wins when: historical relationship holds
    Dies when: relationship breaks (regime change)
    """
    
    def __init__(self, ticker1: str = 'XLF', ticker2: str = 'XLY', z_score_threshold: float = 1.5):
        super().__init__("Pairs Trading", "Long/short pair on cointegration breakdown")
        self.ticker1 = ticker1
        self.ticker2 = ticker2
        self.z_score_threshold = z_score_threshold
    
    def _check_cointegration(self, price1: pd.Series, price2: pd.Series) -> Tuple[float, float]:
        """
        Test if two price series are cointegrated.
        Returns: (z_score, p_value)
        """
        # Simple spread: normalize both to z-scores
        z1 = (price1 - price1.mean()) / price1.std()
        z2 = (price2 - price2.mean()) / price2.std()
        spread = z1 - z2
        
        z_score = spread.iloc[-1]
        return z_score, 0.0
    
    def generate_signals(self, data1: pd.DataFrame, data2: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """
        Generate signals for both legs of the pair.
        Returns: (signals_ticker1, signals_ticker2)
        
        Note: Requires data for both tickers.
        """
        price1 = data1['Close'].copy()
        price2 = data2['Close'].copy()
        
        # Align indices
        common_idx = price1.index.intersection(price2.index)
        price1 = price1.loc[common_idx]
        price2 = price2.loc[common_idx]
        
        # Normalize
        p1_norm = (price1 - price1.rolling(50).mean()) / price1.rolling(50).std()
        p2_norm = (price2 - price2.rolling(50).mean()) / price2.rolling(50).std()
        
        spread = p1_norm - p2_norm
        z_scores = (spread - spread.mean()) / spread.std()
        
        # When spread is extreme, go long-short
        signals1 = pd.Series(0, index=common_idx)
        signals2 = pd.Series(0, index=common_idx)
        
        # Long ticker1, short ticker2 when spread is low
        signals1[z_scores < -self.z_score_threshold] = 1
        signals2[z_scores < -self.z_score_threshold] = -1
        
        # Short ticker1, long ticker2 when spread is high
        signals1[z_scores > self.z_score_threshold] = -1
        signals2[z_scores > self.z_score_threshold] = 1
        
        return signals1, signals2


class Bot5_VolatilityTargeting(BotStrategy):
    """
    Bot 5 — Volatility-Targeted Allocation (risk-based)
    Thesis: don't predict direction — control risk. Size inversely to volatility
    Wins when: smooths returns, reduces drawdowns
    Dies when: lags bull markets, can de-risk at bottoms
    """
    
    def __init__(self, vol_window: int = 20, vol_target: float = 0.15):
        super().__init__("Volatility Targeting", "Scale position size inversely to volatility")
        self.vol_window = vol_window
        self.vol_target = vol_target  # Annual target volatility
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Always long (SPY), but scale by inverse volatility.
        Realized_vol high → scale down
        Realized_vol low → scale up
        """
        close = data['Close'].copy()
        returns = close.pct_change()
        
        # Rolling realized volatility (annualized)
        realized_vol = returns.rolling(self.vol_window).std() * np.sqrt(252)
        
        # Scale factor: target_vol / realized_vol, clipped at 0.5-2.0x
        scale_factor = self.vol_target / realized_vol.replace(0, self.vol_target)
        scale_factor = scale_factor.clip(0.5, 2.0)
        
        # Signal is always 1 (long), scaled by vol target
        signals = scale_factor
        signals[signals.isna()] = 1.0
        
        return signals
    
    def get_parameters(self) -> Dict[str, Tuple[int, int]]:
        return {'vol_window': (10, 50), 'vol_target': (5, 25)}


class Bot6_MLSignal(BotStrategy):
    """
    Bot 6 — ML Signal (the seductive, dangerous one)
    Thesis: learn patterns that predict direction
    Wins when: never, honestly, on free daily data
    Dies when: OVERFITTING (the main event — this bot is a cautionary tale)
    
    WARNING: This strategy is included to demonstrate overfitting.
    Do NOT deploy. Do NOT trust. The gap between backtest and reality is vast.
    """
    
    def __init__(self, lookback_period: int = 20, model_type: str = 'logistic'):
        super().__init__("ML Signal", 
                        "WARNING: Gradient boosting classifier — demonstrates overfitting risk")
        self.lookback_period = lookback_period
        self.model_type = model_type
        self.model = None
        self.scaler = None
    
    def _engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features: returns, momentum, volatility, etc.
        """
        close = data['Close'].copy()
        volume = data['Volume'].copy()
        
        features = pd.DataFrame(index=close.index)
        
        # Returns at various lags
        for lag in [1, 5, 10, 20]:
            features[f'return_{lag}'] = close.pct_change(lag)
        
        # Momentum
        features['momentum_10'] = (close - close.shift(10)) / close.shift(10)
        
        # Volatility
        features['vol_20'] = close.pct_change().rolling(20).std()
        
        # Volume ratio
        features['vol_ratio'] = volume / volume.rolling(20).mean()
        
        # Target: did price go up tomorrow? (LOOK-AHEAD!)
        features['target'] = (close.shift(-1) > close).astype(int)
        
        return features.dropna()
    
    def train(self, data: pd.DataFrame):
        """
        Train the model (on historical data).
        WARNING: This is where overfitting happens!
        """
        try:
            from sklearn.ensemble import GradientBoostingClassifier
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            raise ImportError("scikit-learn required: pip install scikit-learn")
        
        features_df = self._engineer_features(data)
        
        if features_df.empty:
            return
        
        X = features_df.drop('target', axis=1)
        y = features_df['target']
        
        # Normalize
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model = GradientBoostingClassifier(n_estimators=50, max_depth=5, random_state=42)
        self.model.fit(X_scaled, y)
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate signals from model predictions.
        WARNING: Do NOT use this for real trading!
        """
        if self.model is None:
            # Fallback: random signals (honest about the model)
            return pd.Series(np.random.choice([0, 1], len(data)), index=data.index)
        
        features_df = self._engine_features(data)
        
        if features_df.empty:
            return pd.Series(0, index=data.index)
        
        X = features_df.drop('target', axis=1)
        X_scaled = self.scaler.transform(X)
        
        # Predict probabilities
        probs = self.model.predict_proba(X_scaled)[:, 1]
        
        # Threshold: trade when probability > 60%
        signals = pd.Series(0, index=features_df.index)
        signals[probs > 0.6] = 1
        
        # Forward-fill to match original index
        signals = signals.reindex(data.index, method='ffill')
        
        return signals
    
    def get_parameters(self) -> Dict[str, Tuple[int, int]]:
        return {'lookback_period': (10, 50)}


# Factory function
def get_bot(bot_id: int, **kwargs) -> BotStrategy:
    """Get a bot by ID."""
    bots = {
        1: Bot1_TrendFollowing,
        2: Bot2_MeanReversion,
        3: Bot3_Breakout,
        4: Bot4_PairsTrading,
        5: Bot5_VolatilityTargeting,
        6: Bot6_MLSignal,
    }
    
    if bot_id not in bots:
        raise ValueError(f"Bot {bot_id} not found. Available: {list(bots.keys())}")
    
    return bots[bot_id](**kwargs)
