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

Install: pip install yfinance backtesting scikit-learn matplotlib pandas numpy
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
START_DATE      = "2005-01-01"
END_DATE        = "2023-12-31"
INITIAL_CASH    = 10_000
COMMISSION      = 0.001   # 0.1% per trade
SLIPPAGE        = 0.0005  # 0.05% per trade
# FIX 2: SLIPPAGE was defined but never used. Add it to commission so it's
#         actually reflected in every Backtest() call.
EFFECTIVE_COMMISSION = COMMISSION + SLIPPAGE

# Walk-forward split: train on first 70%, test on last 30%
WF_SPLIT = 0.70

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

        def true_atr(high, low, close, period):
            h, l, c = pd.Series(high), pd.Series(low), pd.Series(close)
            tr = pd.concat([h - l,
                            (h - c.shift()).abs(),
                            (l - c.shift()).abs()], axis=1).max(axis=1)
            return tr.rolling(period).mean()

        self.atr = self.I(
            lambda h, l, c: true_atr(h, l, c, self.atr_period),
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
    z_entry = 2.0
    z_exit  = 0.5
    window  = 60

    def init(self):
        # FIX 4: fillna(method='bfill') deprecated in pandas 2.x → use .bfill()
        self.spread = self.I(
            lambda x: x - pd.Series(x).shift(5).bfill(),
            self.data.Close,
            name='Spread',
        )
        self.mean = self.I(
            lambda x: pd.Series(x).rolling(self.window).mean(),
            self.spread,
            name='Spread Mean',
        )
        self.std = self.I(
            lambda x: pd.Series(x).rolling(self.window).std(),
            self.spread,
            name='Spread Std',
        )

    def next(self):
        spread, mean, std = self.spread[-1], self.mean[-1], self.std[-1]
        if np.isnan(spread) or np.isnan(std) or std == 0:
            return
        zscore = (spread - mean) / std
        if not self.position:
            if zscore > self.z_entry:
                self.sell()
            elif zscore < -self.z_entry:
                self.buy()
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


def _rsi_series(close: pd.Series, period: int) -> pd.Series:
    """Wilder's RSI — shared helper."""
    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)

# =============================================================================
# 10. WALK-FORWARD SPLIT
# =============================================================================
def walk_forward_report(data, strategy_cls, name, split=WF_SPLIT, **strat_kwargs):
    """
    Trains on first `split` fraction, reports IS vs OOS metrics side by side.
    Call this for any strategy to see how badly it degrades out-of-sample.
    """
    n      = len(data)
    is_end = int(n * split)
    is_data  = data.iloc[:is_end]
    oos_data = data.iloc[is_end:]

    if len(oos_data) < 60:
        print(f"  {name}: OOS window too short — skipping walk-forward.")
        return

    bt_is  = Backtest(is_data,  strategy_cls, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION)
    bt_oos = Backtest(oos_data, strategy_cls, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION)
    m_is   = compute_metrics(bt_is.run(**strat_kwargs))
    m_oos  = compute_metrics(bt_oos.run(**strat_kwargs))

    print(f"\n  {name} — Walk-forward (IS {split:.0%} / OOS {1-split:.0%})")
    print(f"  {'Metric':<20} {'In-Sample':>12} {'Out-of-Sample':>15}")
    print(f"  {'-'*50}")
    for key in ('CAGR [%]', 'Sharpe Ratio', 'Max Drawdown [%]', '# Trades'):
        iv, ov = m_is[key], m_oos[key]
        if isinstance(iv, float):
            print(f"  {key:<20} {iv:>12.2f} {ov:>15.2f}")
        else:
            print(f"  {key:<20} {str(iv):>12} {str(ov):>15}")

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
def generate_report(all_metrics, bench_metrics):
    print("\n" + "=" * 90)
    print("CROSS-EXAMINATION REPORT")
    print("=" * 90)
    regimes = {
        'TrendFollowing': ('Trending',    'Choppy',       'Whipsaw / multiple small losses'),
        'MeanReversion':  ('Range-bound', 'Trending',     'Falling knife — oversold gets worse'),
        'Breakout':       ('Vol expand',  'Quiet/choppy', 'False breakouts, death by 1000 cuts'),
        'PairsTrading':   ('Stable corr', 'Regime break', 'Spread never converges'),
        'VolTarget':      ('Most',        'Calm bull',    'De-risks at the bottom, lags re-entry'),
        'MLSignal':       ('(claims all)','Reality',      'Overfitting — IS vs OOS gap'),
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
    data = load_data(TICKER, START_DATE, END_DATE)

    # Walk-forward split for reference
    n_is = int(len(data) * WF_SPLIT)
    print(f"\n  Full window: {data.index[0].date()} → {data.index[-1].date()}  ({len(data)} bars)")
    print(f"  IS  window: {data.index[0].date()} → {data.index[n_is].date()}  ({n_is} bars)")
    print(f"  OOS window: {data.index[n_is].date()} → {data.index[-1].date()}  ({len(data)-n_is} bars)")

    # --- Benchmark ---
    bench_res    = Backtest(data, BuyAndHold, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION).run()
    bench_metrics = compute_metrics(bench_res)

    strategies = {
        'TrendFollowing': TrendFollowing,
        'MeanReversion':  MeanReversion,
        'Breakout':       Breakout,
        'PairsTrading':   PairsTrading,
        'VolTarget':      VolTarget,
        'MLSignal':       MLSignal,
    }

    all_metrics = {'SPY B&H': bench_metrics}
    # FIX 7: store result objects so plotting reuses them instead of
    #         re-running every strategy a second time just to draw the curve.
    stored_results = {'SPY B&H': bench_res}

    for name, strat_cls in strategies.items():
        print(f"\nRunning {name}...")
        bt = Backtest(data, strat_cls, cash=INITIAL_CASH, commission=EFFECTIVE_COMMISSION)
        try:
            res = bt.run()
            stored_results[name] = res
            all_metrics[name]    = compute_metrics(res)
            print_comparison_table(name, all_metrics[name], bench_metrics)
        except Exception as exc:
            print(f"  ERROR in {name}: {exc}")
            stored_results[name] = None
            all_metrics[name] = {k: 0 for k in bench_metrics}

    # Walk-forward (Bot 1 and Bot 2 only — the most actionable ones)
    print("\n" + "=" * 60)
    print("WALK-FORWARD VALIDATION")
    print("=" * 60)
    walk_forward_report(data, TrendFollowing, 'TrendFollowing', n_fast=50,  n_slow=200)
    walk_forward_report(data, MeanReversion,  'MeanReversion')

    # Sensitivity sweep
    sensitivity_sweep(data)

    # Final report
    generate_report(all_metrics, bench_metrics)

    # --- Plot (no re-runs) ---
    plt.figure(figsize=(14, 7))
    colors = {'SPY B&H': 'black', 'TrendFollowing': 'blue', 'MeanReversion': 'red',
              'Breakout': 'green', 'PairsTrading': 'purple', 'VolTarget': 'orange', 'MLSignal': 'brown'}
    for name, res in stored_results.items():
        if res is None:
            continue
        lw = 2.5 if name == 'SPY B&H' else 1.2
        plt.plot(res['_equity_curve']['Equity'], label=name,
                 color=colors.get(name), linewidth=lw, alpha=0.85)
    plt.title(f'{TICKER} — All Bots vs Benchmark  ({START_DATE} → {END_DATE})')
    plt.xlabel('Date')
    plt.ylabel('Equity ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
