"""
Trading Strategy Research Harness — Complete Implementation
===========================================================
Covers:
- Data loading (yfinance), preprocessing, anti-look-ahead handling
- 6 divergent strategy archetypes: Trend, MeanReversion, Breakout, Pairs, VolTarget, MLSignal
- Buy-and-hold SPY benchmark
- Cost model (commission + slippage)
- Performance metrics (CAGR, Sharpe, max drawdown, win rate, trade count)
- Parameter sensitivity sweep
- Cross-examination accountability report (spec Section 2)
- Walk-forward out-of-sample split

Guiding principle: Every backtest is guilty until proven innocent.

Install: pip install yfinance backtesting scikit-learn matplotlib pandas numpy statsmodels
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from backtesting import Backtest, Strategy
# FIX 1: module-level import — was a class-body import in MLSignal which ran
#         at class-definition time and created `self.RandomForestClassifier`.
from sklearn.ensemble import RandomForestClassifier

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
TICKER          = "SPY"
PAIRS_TICKER    = "IVV"          # cointegrated pair for PairsTrading (Fix 1)
START_DATE      = "2005-01-01"
END_DATE        = "2023-12-31"
TRAIN_END       = "2018-12-31"   # Fix 3: all tuning/sweeps run on data up to here only
TEST_START      = "2019-01-01"   # Fix 3: final evaluation on this slice — never touched during dev
INITIAL_CASH    = 10_000
COMMISSION      = 0.001   # 0.1% per trade
SLIPPAGE        = 0.0005  # 0.05% per trade
SPREAD_COST     = 0.0002  # Fix 4: 0.02% effective bid-ask spread added to every trade
EFFECTIVE_COMMISSION = COMMISSION + SLIPPAGE + SPREAD_COST

# =============================================================================
# 1. DATA LOADING
# =============================================================================
def load_data(ticker, start, end):
    print(f"Downloading {ticker} from {start} to {end}...")
    df = yf.download(ticker, start=start, end=end, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    return df


def load_data_pair(ticker1: str, ticker2: str, start: str, end: str) -> pd.DataFrame:
    """
    Load two tickers for pairs trading.

    Returns a DataFrame with ticker1 as primary OHLCV and ticker2's Close as
    an extra '{ticker2}_Close' column.  Rows where either series has no data
    are dropped (inner join).  backtesting.py reads extra columns transparently
    via self.data.ColumnName inside a Strategy.
    """
    print(f"Downloading pair {ticker1}/{ticker2} from {start} to {end}...")
    df1 = yf.download(ticker1, start=start, end=end, auto_adjust=True)
    df2 = yf.download(ticker2, start=start, end=end, auto_adjust=True)
    for df in (df1, df2):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
    df1 = df1[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    df2 = df2[['Close']].rename(columns={'Close': f'{ticker2}_Close'}).dropna()
    return df1.join(df2, how='inner').dropna()

# =============================================================================
# 2. METRICS
# =============================================================================
def compute_metrics(results, initial_cash=INITIAL_CASH):
    equity  = results['_equity_curve']['Equity']
    returns = equity.pct_change().dropna()
    years   = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr    = (equity.iloc[-1] / initial_cash) ** (1 / years) - 1
    sharpe  = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() != 0 else 0
    return {
        'Total Return [%]': (equity.iloc[-1] / initial_cash - 1) * 100,
        'CAGR [%]':         cagr * 100,
        'Sharpe Ratio':     sharpe,
        'Max Drawdown [%]': results['Max. Drawdown [%]'],
        'Win Rate [%]':     results.get('Win Rate [%]', float('nan')),
        '# Trades':         results['# Trades'],
    }


def print_comparison_table(bot_name, bot_metrics, bench_metrics):
    print(f"\n{'='*55}")
    print(f"  {bot_name} vs Buy & Hold SPY")
    print(f"{'='*55}")
    print(f"  {'Metric':<22} {bot_name:<16} {'SPY B&H':<10}")
    print(f"  {'-'*50}")
    beat = bot_metrics['Sharpe Ratio'] > bench_metrics['Sharpe Ratio']
    for key in bot_metrics:
        bv  = bot_metrics[key]
        bmv = bench_metrics[key]
        if isinstance(bv, float) and not np.isnan(bv):
            print(f"  {key:<22} {bv:<16.2f} {bmv:<10.2f}")
        else:
            print(f"  {key:<22} {str(bv):<16} {str(bmv):<10}")
    verdict = "BEATS SPY on Sharpe ✓" if beat else "Below SPY on Sharpe ✗"
    print(f"  {'':22} {verdict}")

# =============================================================================
# 3. BENCHMARK
# =============================================================================
class BuyAndHold(Strategy):
    def init(self): pass
    def next(self):
        if not self.position:
            self.buy()

# =============================================================================
# 4. BOT 1 — TREND FOLLOWING (Golden Cross)
# =============================================================================
class TrendFollowing(Strategy):
    n_fast = 50
    n_slow = 200

    def init(self):
        self.sma_fast = self.I(lambda x: pd.Series(x).rolling(self.n_fast).mean(), self.data.Close)
        self.sma_slow = self.I(lambda x: pd.Series(x).rolling(self.n_slow).mean(), self.data.Close)

    def next(self):
        close, fast, slow = self.data.Close[-1], self.sma_fast[-1], self.sma_slow[-1]
        if np.isnan(fast) or np.isnan(slow):
            return
        if self.position:
            if fast < slow or close < slow:
                self.position.close()
        elif close > slow and fast > slow:
            self.buy()

# =============================================================================
# 5. BOT 2 — MEAN REVERSION (RSI)
# =============================================================================
class MeanReversion(Strategy):
    rsi_period  = 14
    oversold    = 30
    exit_level  = 50

    def init(self):
        def rsi_wilder(close, period):
            # Wilder's EWM — matches TradingView/Bloomberg definition
            delta    = close.diff()
            gain     = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
            loss     = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
            rs       = gain / (loss.replace(0, np.nan))
            return (100 - 100 / (1 + rs)).fillna(50)

        self.rsi = self.I(
            lambda x: rsi_wilder(pd.Series(x), self.rsi_period),
            self.data.Close,
            name='RSI',
        )

    def next(self):
        rsi_val = self.rsi[-1]
        if np.isnan(rsi_val):
            return
        if not self.position and rsi_val < self.oversold:
            self.buy()
        elif self.position and rsi_val > self.exit_level:
            self.position.close()

# =============================================================================
# 6. BOT 3 — BREAKOUT (Donchian + Volume + Trailing Stop)
# =============================================================================
class Breakout(Strategy):
    lookback   = 20
    atr_period = 14
    atr_mult   = 2.0

    def init(self):
        # FIX 3: shift(1) before rolling max so today's close is NOT included
        #        in the Donchian high. Without this, close > donchian is comparing
        #        today's close to a max that already contains it — the condition
        #        can never fire since close == rolling_max when it's a new high.
        self.donchian_high = self.I(
            lambda x: pd.Series(x).shift(1).rolling(self.lookback).max(),
            self.data.Close,
            name='Donchian High',
        )
        self.avg_volume = self.I(
            lambda x: pd.Series(x).rolling(self.lookback).mean(),
            self.data.Volume,
            name='Avg Volume',
        )

        self.atr = self.I(
            lambda h, l, c: _true_atr(h, l, c, self.atr_period),
            self.data.High, self.data.Low, self.data.Close,
            name='ATR',
        )
        self.trailing_stop = None

    def next(self):
        close    = self.data.Close[-1]
        high     = self.data.High[-1]
        low      = self.data.Low[-1]
        vol      = self.data.Volume[-1]
        donchian = self.donchian_high[-1]
        avg_vol  = self.avg_volume[-1]
        atr      = self.atr[-1]

        if np.isnan(donchian) or np.isnan(atr):
            return

        if not self.position:
            if close > donchian and vol > avg_vol:
                self.buy()
                self.trailing_stop = close - self.atr_mult * atr
        else:
            # Ratchet trailing stop up using the running high since entry
            new_stop = high - self.atr_mult * atr
            if new_stop > (self.trailing_stop or 0):
                self.trailing_stop = new_stop
            if low < self.trailing_stop:
                self.position.close()
                self.trailing_stop = None

# =============================================================================
# 7. BOT 4 — PAIRS TRADING (synthetic spread proxy)
# =============================================================================
class PairsTrading(Strategy):
    """
    SPY / IVV cointegration pairs trade (Fix 1).

    Requires the backtest DataFrame to contain an 'IVV_Close' column —
    use load_data_pair('SPY', 'IVV', ...) to produce it.  backtesting.py
    exposes extra DataFrame columns as self.data.ColumnName.

    Every `recheck_freq` bars, re-estimates the OLS hedge ratio and runs an
    ADF test; only enters when the pair is cointegrated (p < 0.05).  Trades
    the spread (IVV − hedge×SPY) with Bollinger Band z-score thresholds.

    Why this is better than the original: the old spread (SPY − SPY.shift(5))
    is guaranteed to mean-revert by construction — it is always a zero-sum
    autocorrelation artifact of a single series, not a real market relationship.
    That produces an inflated, fake "edge" with nothing to discover.
    """
    window       = 252   # rolling hedge / ADF estimation window
    band_window  = 60    # Bollinger window for z-score computation
    z_entry      = 2.0
    z_exit       = 0.5
    recheck_freq = 63    # re-run cointegration test roughly quarterly

    def init(self):
        self._day          = 0
        self._hedge        = 1.0
        self._cointegrated = False
        self._last_recheck = -self.recheck_freq  # force check on first eligible bar

    def next(self):
        self._day += 1
        if self._day < self.window:
            return

        # Periodic cointegration recheck
        if self._day - self._last_recheck >= self.recheck_freq:
            spy = pd.Series(list(self.data.Close[-self.window:]))
            ivv = pd.Series(list(self.data.IVV_Close[-self.window:]))
            try:
                self._hedge, _, self._cointegrated = find_cointegrated_pair(spy, ivv)
            except Exception:
                self._cointegrated = False
            self._last_recheck = self._day

        if not self._cointegrated:
            if self.position:
                self.position.close()
            return

        # Spread z-score on recent window
        spy_w  = np.array(self.data.Close[-self.band_window:])
        ivv_w  = np.array(self.data.IVV_Close[-self.band_window:])
        spread = ivv_w - self._hedge * spy_w
        mean, std = spread.mean(), spread.std()
        if std == 0:
            return
        zscore = (spread[-1] - mean) / std

        if not self.position:
            if zscore < -self.z_entry:   # spread cheap → expect reversion up → long SPY
                self.buy()
            elif zscore > self.z_entry:  # spread rich → expect reversion down → short SPY
                self.sell()
        elif abs(zscore) < self.z_exit:
            self.position.close()

# =============================================================================
# 8. BOT 5 — VOLATILITY-TARGETED ALLOCATION
# =============================================================================
class VolTarget(Strategy):
    target_vol      = 0.15
    vol_window      = 20
    rebalance_freq  = 21

    def init(self):
        rets = self.I(lambda x: pd.Series(x).pct_change(), self.data.Close, name='Returns')
        self.realized_vol = self.I(
            lambda x: pd.Series(x).rolling(self.vol_window).std() * np.sqrt(252),
            rets,
            name='Realized Vol',
        )
        self._day = 0

    def next(self):
        self._day += 1
        vol = self.realized_vol[-1]
        if np.isnan(vol) or vol == 0 or self._day % self.rebalance_freq != 0:
            return

        # FIX 5: close-and-reopen pattern instead of delta buy/sell with
        #        fractional sizes, which misfires when backtesting.py rounds
        #        share counts and the position.size reference goes stale.
        target_exposure = min(self.target_vol / vol, 1.5)
        target_shares   = int(target_exposure * self.equity / self.data.Close[-1])

        if target_shares <= 0:
            if self.position:
                self.position.close()
            return

        if self.position.size != target_shares:
            if self.position:
                self.position.close()
            self.buy(size=target_shares)

# =============================================================================
# 9. BOT 6 — ML SIGNAL (Random Forest with proper OOS guardrail)
# =============================================================================
class MLSignal(Strategy):
    """
    WARNING: Overfitting demonstration.
    The model is trained on the first 70% of data; predictions on the final
    30% are out-of-sample. Still likely overfit — walk-forward CV is better.
    """
    train_frac = 0.70

    def init(self):
        close = pd.Series(self.data.Close)
        df = pd.DataFrame({
            'Return':     close.pct_change(),
            'Volatility': close.pct_change().rolling(10).std(),
            'SMA_20':     close.rolling(20).mean(),
            'RSI':        _rsi_series(close, 14),
        })
        df['Target'] = (close.pct_change().shift(-1) > 0).astype(int)
        df = df.dropna()

        features = ['Return', 'Volatility', 'SMA_20', 'RSI']
        X, y = df[features].values, df['Target'].values

        split = int(self.train_frac * len(X))
        # FIX 6a: was self.RandomForestClassifier(...) — wrong; class-body
        #         import created a class attribute, not a usable constructor.
        self.model = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
        self.model.fit(X[:split], y[:split])

        self._X_all  = X
        # FIX 6b: track the row offset from dropna so next() can index X_all
        #         correctly even when early NaN rows are stripped.
        self._offset = len(self.data.Close) - len(df) - 1
        self._split  = split

    def next(self):
        # current position in X_all accounting for the NaN-row offset
        ml_idx = len(self.data.Close) - 1 - self._offset
        if ml_idx < self._split or ml_idx >= len(self._X_all):
            return   # still in training window or out of bounds — no trade

        prob = self.model.predict_proba(self._X_all[ml_idx].reshape(1, -1))[0, 1]
        if not self.position and prob > 0.6:
            self.buy()
        elif self.position and prob < 0.4:
            self.position.close()


class MLSignal_WalkForward(Strategy):
    """
    Walk-forward ML signal (Fix 2): model retrained every `retrain_freq` bars
    using only data visible up to that bar.  No future data leakage.

    Why this beats MLSignal: the original trains once on 70% of the full
    series, then "tests" on the contiguous 30%.  Any regime-wide pattern
    the model picks up in the training window bleeds into the test window,
    and the split point was chosen after looking at full-period results.
    Here, the model only ever sees history — never today's or tomorrow's return.

    Bugs fixed vs the user-provided version:
      - self.data.Close[:self.day] doesn't work on backtesting.py _Array;
        replaced with pd.Series(self.data.Close) which gives all bars to date.
      - vol10 = r.std() where r is a scalar → NaN; replaced with rolling std.
      - _feature_vector() now returns None (and is guarded) when any feature
        is NaN, preventing predict_proba from silently eating garbage inputs.
    """
    lookback     = 252   # minimum bars before first training
    retrain_freq = 63    # retrain roughly quarterly
    prob_thresh  = 0.60

    def init(self):
        self._day     = 0
        self._model   = None
        self._trained = False

    def next(self):
        self._day += 1
        if self._day < self.lookback:
            return

        if not self._trained or self._day % self.retrain_freq == 0:
            self._retrain()
            self._trained = True

        if self._model is None:
            return

        x = self._feature_vector()
        if x is None:
            return

        prob = self._model.predict_proba(x)[0, 1]
        if not self.position and prob > self.prob_thresh:
            self.buy()
        elif self.position and prob < 1 - self.prob_thresh:
            self.position.close()

    def _retrain(self):
        # pd.Series(self.data.Close) gives all bars up to current bar
        close   = pd.Series(self.data.Close)
        returns = close.pct_change()
        df = pd.DataFrame({
            'Return':   returns,
            # Stationary distance-from-trend, not the raw price level: price
            # drifts out of the training range over time and a RandomForest
            # cannot extrapolate, so a raw SMA20 feature goes out-of-distribution
            # at predict time. Close/SMA20 - 1 stays bounded across regimes.
            'SMA20Rel': close / close.rolling(20).mean() - 1.0,
            'Vol10':    returns.rolling(10).std(),
        })
        # Target = sign of next bar's return; after dropna() the last row
        # (current bar, whose target is future) is removed — no look-ahead.
        df['Target'] = (returns.shift(-1) > 0).astype(int)
        df = df.dropna()
        if len(df) < 50:
            return
        X = df[['Return', 'SMA20Rel', 'Vol10']].values
        y = df['Target'].values
        self._model = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
        self._model.fit(X, y)

    def _feature_vector(self):
        close   = pd.Series(self.data.Close)
        returns = close.pct_change()
        r        = returns.iloc[-1]
        sma20rel = (close / close.rolling(20).mean() - 1.0).iloc[-1]  # match _retrain
        vol10    = returns.rolling(10).std().iloc[-1]   # BUG FIX: rolling std, not r.std()
        if any(np.isnan(v) for v in (r, sma20rel, vol10)):
            return None
        return np.array([[r, sma20rel, vol10]])


def _rsi_series(close: pd.Series, period: int) -> pd.Series:
    """Wilder's RSI — shared helper."""
    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def _true_atr(high, low, close, period: int) -> pd.Series:
    """True ATR via Wilder's rolling mean — shared helper (used by Breakout and RiskManagedStrategy)."""
    h, l, c = pd.Series(high), pd.Series(low), pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _adx_series(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Wilder's ADX as a numeric Series — for use with backtesting.py's self.I().

    self.I() requires a numeric array, so detect_regime()'s string output
    cannot be pre-computed as an indicator. Register _adx_series instead and
    compare to 25 in next() — O(n) total vs O(n²) if detect_regime() is
    called inside next() on every bar.

    Example
    -------
    def init(self):
        self.adx = self.I(_adx_series, self.data.High, self.data.Low, self.data.Close)

    def next(self):
        if self.adx[-1] <= 25:   # not trending — skip
            return
    """
    # backtesting.py's self.I() passes raw _Array objects (numpy-like, no
    # .diff/.shift/.index), so coerce to Series first — exactly like
    # _trend_signal_series / _meanrev_signal_series do with pd.Series(close).
    high  = pd.Series(np.asarray(high,  dtype=float))
    low   = pd.Series(np.asarray(low,   dtype=float))
    close = pd.Series(np.asarray(close, dtype=float))
    up   = high.diff()
    down = -low.diff()
    plus_dm  = pd.Series(np.where((up > down) & (up > 0),  up,   0.0), index=close.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=close.index)
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    alpha    = 1.0 / period
    atr      = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di  = 100 * plus_dm.ewm( alpha=alpha, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    return dx.ewm(alpha=alpha, adjust=False).mean()


def detect_regime(
    close: pd.Series,
    high:  pd.Series,
    low:   pd.Series,
    period: int = 14,
) -> pd.Series:
    """
    Classify each bar as 'trending' or 'choppy' using Wilder's ADX.

    Parameters
    ----------
    close, high, low : pd.Series with identical DatetimeIndex
    period           : Wilder smoothing period (default 14, matches ATR/DI convention)

    Returns
    -------
    pd.Series[str]  values in {'trending', 'choppy'}, same index as close
    """
    up   = high.diff()
    down = -low.diff()

    # BUG 1 FIX: np.where() returns a plain ndarray (integer index 0,1,2…).
    # Without preserving the DatetimeIndex, dividing by atr aligns on index,
    # finds no matching positions, and silently returns all-NaN.
    plus_dm  = pd.Series(np.where((up > down) & (up > 0),  up,   0.0), index=close.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=close.index)

    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)

    # BUG 2 FIX: rolling().mean() is a simple moving average; Wilder's ADX
    # formula requires Wilder's EWM (alpha = 1/period, adjust=False) for ATR,
    # ±DM smoothing, and the final DX→ADX step. Using SMA produces values that
    # diverge from TradingView, Bloomberg, and every standard charting platform.
    alpha    = 1.0 / period
    atr      = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di  = 100 * plus_dm.ewm( alpha=alpha, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr

    dx  = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    adx = dx.ewm(alpha=alpha, adjust=False).mean()

    # Threshold 25 is Wilder's published standard for a "strong" trend.
    # 20 appears in some textbooks but gives more false positives in practice.
    regime = np.where(adx > 25, 'trending', 'choppy')
    return pd.Series(regime, index=close.index)


def find_cointegrated_pair(
    prices1: pd.Series,
    prices2: pd.Series,
    window:  int = 252,
) -> tuple[float, float, bool]:
    """
    OLS hedge ratio + ADF cointegration test over the last `window` bars.

    Returns (hedge_ratio, half_life_bars, is_cointegrated).
    `is_cointegrated` is True when the ADF p-value < 0.05.

    Bugs fixed vs the user-provided version:
      - AR(1) aligned on common index before regression (dropna on shifted
        series produces different lengths → misaligned OLS otherwise).
      - params indexed with .iloc[1] not [1] (avoids label-vs-position
        ambiguity on a named Series index).
      - np.log(ar1) guarded: if ar1 ≤ 0 or ≥ 1, half_life → inf (no mean
        reversion detectable).
    """
    import statsmodels.api as sm
    from statsmodels.tsa.stattools import adfuller

    s1 = prices1.iloc[-window:].reset_index(drop=True)
    s2 = prices2.iloc[-window:].reset_index(drop=True)

    ols  = sm.OLS(s2, sm.add_constant(s1)).fit()
    hedge = float(ols.params.iloc[1])   # slope; .iloc avoids label/position mix-up

    spread = s2 - hedge * s1
    p_val  = adfuller(spread.dropna(), maxlag=1)[1]

    # Half-life from AR(1) on the spread
    spread_lag = spread.shift(1)
    aligned    = pd.concat([spread.rename('s'), spread_lag.rename('lag')], axis=1).dropna()
    ar_fit     = sm.OLS(aligned['s'], sm.add_constant(aligned['lag'])).fit()
    ar1        = float(ar_fit.params.iloc[1])
    half_life  = -np.log(2) / np.log(ar1) if 0 < ar1 < 1 else np.inf

    return hedge, half_life, p_val < 0.05


# =============================================================================
# 9b. RISK-MANAGED BASE STRATEGY
# =============================================================================
class RiskManagedStrategy(Strategy):
    """
    Base class that sizes every entry so that a 1× ATR adverse move equals
    exactly `risk_per_trade` fraction of current equity, capped at
    `max_exposure` of equity to prevent overleverage on calm/low-ATR days.

    Subclasses must:
      1. Call super().init() at the top of their own init() so the ATR
         indicator is registered.  Forgetting this raises AttributeError
         on the first risk_buy() call.
      2. Override next() with their signal logic.
    """
    risk_per_trade: float = 0.02   # fraction of equity risked per trade
    atr_stop_mult:  float = 2.0    # stop distance = atr_stop_mult × ATR
    atr_period:     int   = 14
    max_exposure:   float = 1.0    # never put more than 100% of equity in

    def init(self):
        # FIX 1 — was init_risk(): backtesting.py calls init() automatically.
        # A separate init_risk() requires subclasses to remember to call it;
        # if they forget, self.atr never exists and risk_buy() crashes at
        # runtime with no obvious error. Use super().init() pattern instead.
        self.atr = self.I(
            lambda h, l, c: _true_atr(h, l, c, self.atr_period),
            self.data.High, self.data.Low, self.data.Close,
            name='ATR',
        )

    def risk_buy(self) -> None:
        """
        Enter long with position sized so the stop-loss risk equals
        risk_per_trade × equity, capped at max_exposure × equity.

        Size derivation:
            risk_amount   = equity × risk_per_trade          (dollars)
            stop_distance = ATR × atr_stop_mult              (dollars/share)
            raw_shares    = risk_amount / stop_distance       (shares)
            max_shares    = equity × max_exposure / price    (shares)
            size          = min(raw_shares, max_shares)
        """
        atr = self.atr[-1]
        if np.isnan(atr) or atr <= 0:
            return

        risk_amount   = self.equity * self.risk_per_trade
        stop_distance = atr * self.atr_stop_mult
        raw_shares    = risk_amount / stop_distance

        # FIX 2 — cap position at max_exposure to avoid overleverage when
        # ATR is unusually small (e.g. during holiday thin-trading sessions).
        price      = self.data.Close[-1]
        max_shares = (self.equity * self.max_exposure) / price
        size       = min(raw_shares, max_shares)

        # FIX 3 — guard against sub-1-share orders which backtesting.py
        # either errors on or silently ignores depending on version.
        if size < 1:
            return

        self.buy(size=int(size))

    def next(self):
        raise NotImplementedError("Override next() in your subclass.")


# Example subclass — RiskManaged Trend Following with ADX regime filter
class RiskManagedTrend(RiskManagedStrategy):
    """
    Bot 1 logic wrapped in the risk-management base, gated by ADX regime filter.

    Entry is skipped unless ADX > 25 (Wilder's "strong trend" threshold).
    Pre-computing ADX via self.I() is O(n) total; calling detect_regime()
    inside next() would be O(n²) and cannot use self.I() (string output).
    """
    n_fast     = 50
    n_slow     = 200
    adx_period = 14
    adx_thresh = 25.0

    def init(self):
        super().init()   # ← registers ATR indicator
        self.sma_fast = self.I(lambda x: pd.Series(x).rolling(self.n_fast).mean(), self.data.Close)
        self.sma_slow = self.I(lambda x: pd.Series(x).rolling(self.n_slow).mean(), self.data.Close)
        self.adx = self.I(
            _adx_series,
            self.data.High, self.data.Low, self.data.Close,
            name='ADX',
        )

    def next(self):
        close, fast, slow = self.data.Close[-1], self.sma_fast[-1], self.sma_slow[-1]
        if np.isnan(fast) or np.isnan(slow) or np.isnan(self.adx[-1]):
            return
        if self.position:
            if fast < slow or close < slow:
                self.position.close()
        elif close > slow and fast > slow:
            if self.adx[-1] <= self.adx_thresh:   # not trending — skip entry
                return
            self.risk_buy()   # sized entry instead of self.buy()


# =============================================================================
# 10. WALK-FORWARD VALIDATION (sliding window with param optimisation)
# =============================================================================
def walk_forward_validation(
    data,
    strategy_class,
    param_grid,
    train_years: int = 5,
    step_years:  int = 1,
    cash:        float = INITIAL_CASH,
    commission:  float = EFFECTIVE_COMMISSION,
) -> tuple[pd.Series, list[dict]]:
    """
    Sliding walk-forward: for each window, grid-search params on the train
    slice, then test the best params on the next OOS slice.

    Returns
    -------
    oos_equity   : pd.Series — chained OOS equity curve (starts at `cash`)
    period_results: list[dict] — per-window metrics
    """
    from itertools import product as iproduct

    all_dates = data.index.sort_values()
    end_date  = all_dates[-1]
    current_train_start = all_dates[0]

    oos_equity: pd.Series = pd.Series(dtype=float)
    period_results: list[dict] = []

    while (current_train_start
           + pd.DateOffset(years=train_years + step_years)) <= end_date:

        train_end = current_train_start + pd.DateOffset(years=train_years)
        test_end  = train_end           + pd.DateOffset(years=step_years)

        train_data = data.loc[current_train_start:train_end]

        # BUG 1 FIX: train_end is inclusive in .loc slicing so it appears in
        # both train_data and test_data, giving the model a one-day look-ahead.
        # Grab the first actual trading day AFTER train_end instead.
        future_dates = data.loc[train_end:].index
        if len(future_dates) < 2:
            break
        test_start = future_dates[1]   # first bar not seen during training
        test_data  = data.loc[test_start:test_end]

        if len(train_data) < 252 or len(test_data) < 20:
            current_train_start += pd.DateOffset(years=step_years)
            continue

        # --- Grid-search on train ---
        best_sharpe: float = -np.inf
        best_params: dict  = {}
        keys = list(param_grid.keys())
        for values in iproduct(*param_grid.values()):
            params = dict(zip(keys, values))
            try:
                bt  = Backtest(train_data, strategy_class, cash=cash, commission=commission)
                res = bt.run(**params)
                sharpe = res['Sharpe Ratio']
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_params = params
            except Exception:   # BUG 2 FIX: bare except swallows KeyboardInterrupt etc.
                continue

        if not best_params:
            best_params = {k: v[0] for k, v in param_grid.items()}  # fallback

        # --- OOS test ---
        bt_test  = Backtest(test_data, strategy_class, cash=cash, commission=commission)
        res_test = bt_test.run(**best_params)
        eq_raw   = res_test['_equity_curve']['Equity']

        # BUG 3 FIX: each OOS period is independently initialised at `cash`.
        # Naive pd.concat produces a sawtooth curve (jumps back to cash every
        # step_years). Chain periods by scaling each new curve so its first
        # bar continues from where the previous period's last bar ended.
        if oos_equity.empty:
            oos_equity = eq_raw.copy()
        else:
            scale      = oos_equity.iloc[-1] / eq_raw.iloc[0]
            oos_equity = pd.concat([oos_equity, eq_raw * scale])

        period_results.append({
            'train_start': str(current_train_start.date()),
            'train_end':   str(train_end.date()),
            'test_start':  str(test_start.date()),
            'test_end':    str(test_end.date()),
            'best_params': best_params,
            'is_sharpe':   round(best_sharpe, 3),
            'oos_sharpe':  round(res_test['Sharpe Ratio'], 3),
            'oos_return':  round(res_test['Return [%]'], 2),
            'oos_maxdd':   round(res_test['Max. Drawdown [%]'], 2),
        })

        current_train_start += pd.DateOffset(years=step_years)

    if not oos_equity.empty:
        oos_equity = oos_equity[~oos_equity.index.duplicated(keep='first')]
        oos_equity.sort_index(inplace=True)

    return oos_equity, period_results


def print_walk_forward_results(name: str, oos_equity: pd.Series, period_results: list[dict]) -> None:
    """Pretty-print the walk-forward summary table."""
    if not period_results:
        print(f"  {name}: no complete periods — need more data.")
        return

    print(f"\n{'='*80}")
    print(f"  Walk-Forward Validation — {name}")
    print(f"{'='*80}")
    print(f"  {'Train window':<22} {'Test window':<22} {'IS Sharpe':>10} {'OOS Sharpe':>11} {'OOS Ret%':>9} {'MaxDD%':>7}")
    print(f"  {'-'*82}")
    for r in period_results:
        train_rng = f"{r['train_start']} → {r['train_end']}"
        test_rng  = f"{r['test_start']} → {r['test_end']}"
        print(f"  {train_rng:<22} {test_rng:<22} {r['is_sharpe']:>10.2f} "
              f"{r['oos_sharpe']:>11.2f} {r['oos_return']:>9.1f} {r['oos_maxdd']:>7.1f}")

    avg_oos = np.mean([r['oos_sharpe'] for r in period_results])
    avg_is  = np.mean([r['is_sharpe']  for r in period_results])
    decay   = avg_is - avg_oos
    print(f"\n  Avg IS Sharpe: {avg_is:.2f}  |  Avg OOS Sharpe: {avg_oos:.2f}  |  "
          f"Decay: {decay:+.2f}{'  ⚠ overfit' if decay > 0.3 else ''}")

    if not oos_equity.empty:
        years  = (oos_equity.index[-1] - oos_equity.index[0]).days / 365.25
        cagr   = (oos_equity.iloc[-1] / oos_equity.iloc[0]) ** (1 / years) - 1 if years > 0 else 0
        rets   = oos_equity.pct_change().dropna()
        sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else 0
        print(f"  Combined OOS CAGR: {cagr:.1%}  |  OOS Sharpe: {sharpe:.2f}")

# =============================================================================
# 10b. PARAMETER OPTIMISATION (train/val split within a training window)
# =============================================================================
def optimize_strategy(
    train_data,
    strategy_class,
    param_grid,
    val_years:  float = 1.0,
    cash:       float = INITIAL_CASH,
    commission: float = EFFECTIVE_COMMISSION,
) -> tuple[dict, float]:
    """
    Grid-search `param_grid` on the first portion of `train_data`, score each
    combo on the last `val_years` as a held-out validation set.

    Returns
    -------
    (best_params, best_val_sharpe)

    If every combination raises an exception, returns the first parameter
    combo in the grid with score -inf rather than (None, -inf), so the caller
    can always unpack and pass the result to bt.run() without a TypeError.
    """
    from sklearn.model_selection import ParameterGrid

    # BUG 1 FIX: original formula `int(len * (1 - val_years / (len/252)))`
    # simplifies to `len - val_years*252` — written directly it's auditable.
    # Also guards against a negative or near-zero split_idx.
    val_bars  = int(val_years * 252)
    split_idx = len(train_data) - val_bars
    if split_idx <= 0 or val_bars < 20:
        raise ValueError(
            f"val_years={val_years} leaves split_idx={split_idx} with only "
            f"{len(train_data)} bars — not enough for a meaningful split."
        )

    train_sub = train_data.iloc[:split_idx]
    val_sub   = train_data.iloc[split_idx:]

    best_score:  float = -np.inf
    best_params: dict  = {}
    first_valid: dict  = {}   # BUG 4 fallback seed

    all_combos = list(ParameterGrid(param_grid))
    if all_combos:
        first_valid = all_combos[0]   # unconditional fallback if all combos fail

    for params in all_combos:
        # Viability filter: skip combos that crash on in-sample data.
        # The train result itself is not scored — only val_sub determines rank.
        try:
            Backtest(train_sub, strategy_class, cash=cash, commission=commission).run(**params)
        except Exception:   # BUG 2 FIX: bare except: swallows KeyboardInterrupt
            continue

        try:
            val_res = Backtest(val_sub, strategy_class, cash=cash, commission=commission).run(**params)
            score = val_res['Sharpe Ratio']
            if not first_valid:
                first_valid = params
            if score > best_score:
                best_score  = score
                best_params = params
        except Exception:   # BUG 2 FIX (second site)
            continue

    # BUG 4 FIX: returning (None, -inf) means the caller does bt.run(**None)
    # → TypeError with no useful context.  Fall back to first combo instead.
    if not best_params:
        best_params = first_valid

    return best_params, best_score


# =============================================================================
# 10c. ENSEMBLE (majority-vote over pre-computed signal series)
# =============================================================================
#
# WHY NOT nested Strategy instances
# ----------------------------------
# backtesting.py's Strategy lifecycle is controlled by Backtest._run():
#   1. It sets self._data, self._broker, self._indicators before calling init().
#   2. self.I() appends to self._indicators — that list must exist first.
#   3. The bar-advance loop calls next() only on the *outer* Strategy.
#
# bot_cls.__new__() + manual init() skips step 1 → AttributeError on the
# first self.I() call inside any sub-bot's init().  Even if patched, the
# sub-bots' indicators are registered on the wrong object and never advanced.
#
# CORRECT APPROACH
# ----------------
# Extract each strategy's signal logic into a standalone function, register
# it once with self.I() in the Ensemble's init(), read the current bar's
# value in next() via [-1].  No nested Strategy objects needed.

def _trend_signal_series(close, n_fast: int = 50, n_slow: int = 200):
    """
    Bot 1 signal as a numeric series: 1.0 when golden-cross + price above
    slow MA (would be long), 0.0 otherwise.
    """
    c    = pd.Series(close)
    fast = c.rolling(n_fast).mean()
    slow = c.rolling(n_slow).mean()
    return np.where((c > slow) & (fast > slow), 1.0, 0.0)


def _meanrev_signal_series(close, period: int = 14, entry: float = 30.0, exit_: float = 50.0):
    """
    Bot 2 stateful RSI signal: 1.0 while in a long triggered by RSI < entry,
    0.0 after RSI > exit_.  Stateful loop matches MeanReversion.next() exactly.
    """
    rsi = _rsi_series(pd.Series(close), period).values
    n   = len(rsi)
    sig = np.zeros(n)
    in_pos = False
    for i in range(n):
        if not in_pos and rsi[i] < entry:
            in_pos = True
        elif in_pos and rsi[i] > exit_:
            in_pos = False
        sig[i] = 1.0 if in_pos else 0.0
    return sig


class Ensemble(Strategy):
    """
    Majority-vote ensemble over TrendFollowing, MeanReversion, and ADX regime.

    Enters long when `threshold` or more constituent signals are bullish.
    All signals are pre-computed as indicator series via self.I() — O(n) total.

    Parameters
    ----------
    threshold : minimum number of bullish votes to enter (default 2 of 3)
    n_fast, n_slow, rsi_period, rsi_entry, rsi_exit, adx_period, adx_thresh :
        forwarded to constituent signal functions.
    """
    threshold  = 2
    n_fast     = 50
    n_slow     = 200
    rsi_period = 14
    rsi_entry  = 30.0
    rsi_exit   = 50.0
    adx_period = 14
    adx_thresh = 25.0

    def init(self):
        self.sig_trend = self.I(
            _trend_signal_series,
            self.data.Close,
            self.n_fast, self.n_slow,
            name='Sig_Trend',
        )
        self.sig_meanrev = self.I(
            _meanrev_signal_series,
            self.data.Close,
            self.rsi_period, self.rsi_entry, self.rsi_exit,
            name='Sig_MeanRev',
        )
        # ADX as a directional-strength vote: trending market = bullish context
        self.adx = self.I(
            _adx_series,
            self.data.High, self.data.Low, self.data.Close,
            name='ADX',
        )

    def next(self):
        if np.isnan(self.sig_trend[-1]) or np.isnan(self.adx[-1]):
            return
        bullish = (
            int(self.sig_trend[-1]   > 0)
          + int(self.sig_meanrev[-1] > 0)
          + int(self.adx[-1]         > self.adx_thresh)
        )
        if not self.position and bullish >= self.threshold:
            self.buy()
        elif self.position and bullish < self.threshold:
            self.position.close()


# =============================================================================
# 11. PARAMETER SENSITIVITY SWEEP (Bot 1)
# =============================================================================
def sensitivity_sweep(data):
    print("\n===== Sensitivity Sweep: Bot 1 SMA lengths =====")
    results = []
    for fast in range(20, 101, 20):
        for slow in range(100, 301, 50):
            if fast >= slow:
                continue
            bt  = Backtest(data, TrendFollowing, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION)
            res = bt.run(n_fast=fast, n_slow=slow)
            sharpe = res['Sharpe Ratio']
            results.append((fast, slow, sharpe))
            print(f"  fast={fast:3d}, slow={slow:3d} -> Sharpe={sharpe:.2f}")

    sharpes = [r[2] for r in results if r[2] is not None]
    if sharpes:
        lo, hi = min(sharpes), max(sharpes)
        tag = "WARNING: parameter-sensitive (overfit risk)" if hi - lo > 0.5 else "OK: tight range"
        print(f"  Sharpe range {lo:.2f}–{hi:.2f} — {tag}")
    return results

# =============================================================================
# 12. CROSS-EXAMINATION REPORT
# =============================================================================
def generate_report(all_metrics, bench_metrics, period_label: str = "TEST SET"):
    print("\n" + "=" * 90)
    print(f"CROSS-EXAMINATION REPORT  [{period_label} — numbers were generated after model was locked]")
    print("=" * 90)
    regimes = {
        'TrendFollowing':       ('Trending',    'Choppy',       'Whipsaw / multiple small losses'),
        'MeanReversion':        ('Range-bound', 'Trending',     'Falling knife — oversold gets worse'),
        'Breakout':             ('Vol expand',  'Quiet/choppy', 'False breakouts, death by 1000 cuts'),
        'PairsTrading':         ('Stable corr', 'Regime break', 'Pair decouples, spread never reverts'),
        'VolTarget':            ('Most',        'Calm bull',    'De-risks at the bottom, lags re-entry'),
        'MLSignal_WalkForward': ('Varies',      'Reality',      'Walk-fwd noise; small IS/OOS decay expected'),
    }
    print(f"  {'Bot':<16} {'Best Regime':<16} {'Worst Regime':<16} {'Failure Mode':<35} {'Sharpe':>7} {'MaxDD%':>7} {'#Trades':>8}")
    print("  " + "-" * 108)
    bench_sharpe = bench_metrics['Sharpe Ratio']
    for name, metrics in all_metrics.items():
        if name == 'SPY B&H':
            continue
        best, worst, failure = regimes.get(name, ('?', '?', '?'))
        sharpe = metrics.get('Sharpe Ratio', float('nan'))
        maxdd  = metrics.get('Max Drawdown [%]', float('nan'))
        trades = metrics.get('# Trades', '?')
        print(f"  {name:<16} {best:<16} {worst:<16} {failure:<35} {sharpe:>7.2f} {maxdd:>7.1f} {str(trades):>8}")

    print("\n  Honest verdict:")
    for name, metrics in all_metrics.items():
        if name == 'SPY B&H':
            continue
        s = metrics.get('Sharpe Ratio', -999)
        status = f"PASS — Sharpe {s:.2f} > benchmark {bench_sharpe:.2f}" if s > bench_sharpe \
                 else f"FAIL — Sharpe {s:.2f} ≤ benchmark {bench_sharpe:.2f}"
        print(f"    {name:<16}: {status}")

# =============================================================================
# 13. MAIN
# =============================================================================
def main():
    # ── Data ─────────────────────────────────────────────────────────────────
    data       = load_data(TICKER, START_DATE, END_DATE)
    pairs_data = load_data_pair(TICKER, PAIRS_TICKER, START_DATE, END_DATE)

    train_data  = data.loc[:TRAIN_END]
    test_data   = data.loc[TEST_START:]
    train_pairs = pairs_data.loc[:TRAIN_END]
    test_pairs  = pairs_data.loc[TEST_START:]

    print(f"\n  Full   : {data.index[0].date()} → {data.index[-1].date()}  ({len(data)} bars)")
    print(f"  Train  : {train_data.index[0].date()} → {train_data.index[-1].date()}  ({len(train_data)} bars)  ← dev & tuning here only")
    print(f"  Test   : {test_data.index[0].date()} → {test_data.index[-1].date()}  ({len(test_data)} bars)  ← untouched until final eval")

    # ── Development on TRAIN only ─────────────────────────────────────────────
    # All parameter exploration, sensitivity analysis, and walk-forward tuning
    # must use train_data.  Looking at test_data at this stage is data snooping.
    print("\n" + "─" * 60)
    print("[TRAIN] Sensitivity sweep (Bot 1) …")
    sensitivity_sweep(train_data)

    print("\n[TRAIN] Walk-forward validation (Bot 1) …")
    wf_eq, wf_res = walk_forward_validation(
        train_data, TrendFollowing,
        param_grid={'n_fast': [30, 50, 70], 'n_slow': [150, 200, 250]},
        train_years=5, step_years=1,
    )
    print_walk_forward_results('TrendFollowing', wf_eq, wf_res)

    # ── Final evaluation on UNTOUCHED test set ────────────────────────────────
    # Run once, report results, done. No tuning after this point.
    print("\n" + "─" * 60)
    print(f"[TEST]  Evaluating all bots on held-out {TEST_START} → {END_DATE} …")
    print("        *** Parameters locked — no tuning after this line ***\n")

    bench_res     = Backtest(test_data, BuyAndHold, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION).run()
    bench_metrics = compute_metrics(bench_res)

    # Map: name → (strategy_class, data_slice)
    # PairsTrading uses pairs_data (SPY OHLCV + IVV_Close column)
    # MLSignal_WalkForward replaces MLSignal — retrained incrementally, no leak
    strategies = {
        'TrendFollowing':       (TrendFollowing,       test_data),
        'MeanReversion':        (MeanReversion,        test_data),
        'Breakout':             (Breakout,             test_data),
        'PairsTrading':         (PairsTrading,         test_pairs),
        'VolTarget':            (VolTarget,            test_data),
        'MLSignal_WalkForward': (MLSignal_WalkForward, test_data),
    }

    all_metrics    = {'SPY B&H': bench_metrics}
    stored_results = {'SPY B&H': bench_res}

    for name, (strat_cls, df) in strategies.items():
        print(f"  Running {name} …")
        bt = Backtest(df, strat_cls, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION)
        try:
            res = bt.run()
            stored_results[name] = res
            all_metrics[name]    = compute_metrics(res)
            print_comparison_table(name, all_metrics[name], bench_metrics)
        except Exception as exc:
            print(f"    ERROR in {name}: {exc}")
            stored_results[name] = None
            all_metrics[name]    = {k: 0 for k in bench_metrics}

    generate_report(all_metrics, bench_metrics, period_label=f"TEST {TEST_START}→{END_DATE}")

    # ── Equity curve — test period only ──────────────────────────────────────
    plt.figure(figsize=(14, 7))
    colors = {
        'SPY B&H':             'black',
        'TrendFollowing':      'blue',
        'MeanReversion':       'red',
        'Breakout':            'green',
        'PairsTrading':        'purple',
        'VolTarget':           'orange',
        'MLSignal_WalkForward':'brown',
    }
    for name, res in stored_results.items():
        if res is None:
            continue
        lw = 2.5 if name == 'SPY B&H' else 1.2
        plt.plot(res['_equity_curve']['Equity'], label=name,
                 color=colors.get(name, 'gray'), linewidth=lw, alpha=0.85)
    plt.title(f'{TICKER} — All Bots vs Benchmark  TEST ONLY ({TEST_START} → {END_DATE})')
    plt.xlabel('Date')
    plt.ylabel('Equity ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
