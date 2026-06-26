"""
FULL BACKTEST ENGINE — 6 STRATEGIES, WALK‑FORWARD, REGIME ANALYSIS, FINAL REPORT
Run: python backtest_engine.py --bots 1,2,3,4,5,6 --ticker SPY
"""

import argparse
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

try:
    import statsmodels.api as sm
    from statsmodels.tsa.stattools import coint
except ImportError:
    sm = None

# ---------------------------- CONFIGURATION ----------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

@dataclass
class Config:
    """Central configuration for the backtest."""
    ticker: str = "SPY"
    start_date: str = "2010-01-01"
    end_date: str = "2023-01-01"
    initial_capital: float = 100_000.0
    slippage_bps: float = 5.0            # per trade, one-way
    min_commission: float = 0.0          # per trade, USD
    risk_free_rate: float = 0.0
    # Walk‑forward defaults
    train_years: float = 5.0
    test_years: float = 1.0
    # Strategy parameters (can be overridden)
    trend_sma_fast: int = 50
    trend_sma_slow: int = 200
    meanrev_rsi_period: int = 14
    meanrev_oversold: int = 30
    meanrev_exit_rsi: int = 50
    breakout_lookback: int = 20
    breakout_vol_mult: float = 1.0
    pairs_lookback: int = 60
    pairs_entry_z: float = 2.0
    pairs_exit_z: float = 0.5
    vol_target_annual_vol: float = 0.15
    vol_lookback: int = 60
    ml_train_ratio: float = 0.7
    # File caching
    cache_dir: str = "./data_cache"


# ---------------------------- DATA FETCHING WITH CACHE ----------------------------
def fetch_yahoo(ticker: str, start: str, end: str, cache_dir: str = None) -> pd.DataFrame:
    """Download and clean a single ticker, caching to Parquet."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        filename = f"{ticker}_{start}_{end}.parquet"
        cache_path = os.path.join(cache_dir, filename)
        if os.path.exists(cache_path):
            logger.info(f"Loading cached data for {ticker}")
            df = pd.read_parquet(cache_path)
            if not df.empty:
                return df
    logger.info(f"Downloading {ticker} ...")
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    if cache_dir:
        df.to_parquet(cache_path)
    return df


def fetch_multiple(tickers: List[str], start: str, end: str, cache_dir: str = None) -> Dict[str, pd.DataFrame]:
    """Download multiple tickers, align dates."""
    data = {t: fetch_yahoo(t, start, end, cache_dir) for t in tickers}
    common = data[tickers[0]].index
    for t in tickers[1:]:
        common = common.intersection(data[t].index)
    for t in tickers:
        data[t] = data[t].loc[common]
    return data


# ---------------------------- HELPER: RSI ----------------------------
def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ---------------------------- UNIFIED BACKTEST HARNESS ----------------------------
class BacktestHarness:
    """
    Single‑asset backtest engine.
    Accepts a continuous position series (0 = cash, 1 = fully long).
    Handles slippage, commissions, and anti‑look‑ahead shifting.
    """
    def __init__(self, config: Config):
        self.config = config
        self.data: Optional[pd.DataFrame] = None

    def fetch_data(self) -> pd.DataFrame:
        self.data = fetch_yahoo(
            self.config.ticker,
            self.config.start_date,
            self.config.end_date,
            self.config.cache_dir
        )
        return self.data

    def run_backtest(self, position: pd.Series) -> pd.DataFrame:
        """
        position: Series aligned with self.data.index, values in [0, 1].
        """
        if self.data is None:
            self.fetch_data()

        df = self.data.copy()
        # Anti‑look‑ahead: shift position by 1 day
        df['Position'] = position.shift(1).fillna(0.0).clip(0.0, 1.0)

        # Simple returns
        df['Asset_Simple_Ret'] = df['Close'].pct_change().fillna(0.0)
        df['Benchmark_Simple_Ret'] = df['Asset_Simple_Ret']

        # Strategy gross return
        df['Strategy_Gross_Simple_Ret'] = df['Position'] * df['Asset_Simple_Ret']

        # Slippage and commission
        pos_change = df['Position'].diff().abs().fillna(0)
        df['Slippage_Cost'] = pos_change * self.config.slippage_bps / 10000.0
        df['Commission'] = (pos_change > 0) * self.config.min_commission / self.config.initial_capital
        df['Strategy_Net_Simple_Ret'] = df['Strategy_Gross_Simple_Ret'] - df['Slippage_Cost'] - df['Commission']

        # Log returns for cumulative product
        df['Benchmark_Log_Ret'] = np.log(1 + df['Benchmark_Simple_Ret'])
        df['Strategy_Log_Ret'] = np.log(1 + df['Strategy_Net_Simple_Ret'])

        # Equity curves
        df['Benchmark_Equity'] = self.config.initial_capital * np.exp(df['Benchmark_Log_Ret'].cumsum())
        df['Strategy_Equity'] = self.config.initial_capital * np.exp(df['Strategy_Log_Ret'].cumsum())

        # Trade count
        df['Trade_Indicator'] = pos_change > 0
        return df

    def calculate_metrics(self, df: pd.DataFrame, use_strategy: bool = True) -> Dict:
        """Compute standard metrics. If use_strategy=False, returns benchmark metrics."""
        if use_strategy:
            equity_col = 'Strategy_Equity'
            return_col = 'Strategy_Net_Simple_Ret'
            trades = df['Trade_Indicator'].sum() if 'Trade_Indicator' in df.columns else 0
        else:
            equity_col = 'Benchmark_Equity'
            return_col = 'Benchmark_Simple_Ret'
            trades = 0

        total_days = len(df)
        years = total_days / 252.0
        final_val = df[equity_col].iloc[-1]
        total_return = (final_val / self.config.initial_capital - 1) * 100
        cagr = ((final_val / self.config.initial_capital) ** (1 / years) - 1) * 100 if final_val > 0 else -100.0

        daily_ret = df[return_col].dropna()
        if daily_ret.std() != 0:
            sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252)
        else:
            sharpe = 0.0

        rolling_max = df[equity_col].cummax()
        drawdowns = (df[equity_col] - rolling_max) / rolling_max
        max_dd = drawdowns.min() * 100

        return {
            "Total Return %": total_return,
            "CAGR %": cagr,
            "Sharpe": sharpe,
            "Max Drawdown %": max_dd,
            "Trades": int(trades)
        }

    def performance_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame with strategy and benchmark metrics."""
        strat = self.calculate_metrics(df, use_strategy=True)
        bench = self.calculate_metrics(df, use_strategy=False)
        summary = pd.DataFrame([strat, bench], index=["Strategy", "Benchmark"])
        return summary.T


# ---------------------------- STRATEGY SIGNAL GENERATORS ----------------------------
# All return a Series of position weights (0‑1) aligned with the input DataFrame index.

def bot_1_trend_following(df: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.Series:
    """Golden cross trend follower."""
    sma_fast = df['Close'].rolling(fast).mean()
    sma_slow = df['Close'].rolling(slow).mean()
    signal = ((sma_fast > sma_slow) & (df['Close'] > sma_slow)).astype(float)
    return signal.fillna(0)

def bot_2_mean_reversion(df: pd.DataFrame, period: int = 14, oversold: int = 30, exit_rsi: int = 50) -> pd.Series:
    """RSI mean reversion with stateful exit."""
    rsi = compute_rsi(df['Close'], period)
    signal = pd.Series(0.0, index=df.index)
    in_position = False
    for i in range(1, len(signal)):
        if not in_position and rsi.iloc[i] < oversold:
            signal.iloc[i] = 1.0
            in_position = True
        elif in_position and rsi.iloc[i] > exit_rsi:
            signal.iloc[i] = 0.0
            in_position = False
        elif in_position:
            signal.iloc[i] = 1.0
        else:
            signal.iloc[i] = 0.0
    return signal

def bot_3_breakout(df: pd.DataFrame, lookback: int = 20, vol_mult: float = 1.0, trail: int = 10) -> pd.Series:
    """Breakout with volume filter and trailing stop."""
    highest = df['Close'].rolling(lookback).max().shift(1)
    avg_vol = df['Volume'].rolling(lookback).mean()
    cond = (df['Close'] > highest) & (df['Volume'] > vol_mult * avg_vol)
    signal = cond.astype(float)

    # Trailing stop: exit if price falls below trail-day low
    trail_low = df['Low'].rolling(trail).min().shift(1)
    for i in range(1, len(signal)):
        if signal.iloc[i-1] == 1.0 and df['Close'].iloc[i] < trail_low.iloc[i]:
            signal.iloc[i] = 0.0
    return signal

def bot_5_vol_target(df: pd.DataFrame, target_vol: float = 0.15, lookback: int = 60, use_trend_filter: bool = True) -> pd.Series:
    """Volatility targeting with optional trend filter."""
    ret = df['Close'].pct_change().fillna(0)
    roll_vol = ret.rolling(lookback).std() * np.sqrt(252)
    weight = (target_vol / roll_vol).clip(upper=1.0, lower=0.0)
    weight[roll_vol.isna()] = 0.0
    if use_trend_filter:
        sma200 = df['Close'].rolling(200).mean()
        weight = weight * (df['Close'] > sma200).astype(float)
    return weight.fillna(0.0)

def bot_6_ml_signal(df: pd.DataFrame, train_ratio: float = 0.7) -> pd.Series:
    """
    Logistic Regression with proper expanding walk‑forward.
    Returns a position Series (0/1) only for the test period; NaN in training.
    """
    df = df.copy()
    df['ret1'] = df['Close'].pct_change().shift(1)
    df['ret5'] = df['Close'].pct_change(5).shift(1)
    df['ret10'] = df['Close'].pct_change(10).shift(1)
    df['vol5'] = df['ret1'].rolling(5).std().shift(1)
    df['vol20'] = df['ret1'].rolling(20).std().shift(1)
    df['rsi'] = compute_rsi(df['Close'], 14).shift(1)
    df['volume_ratio'] = (df['Volume'] / df['Volume'].rolling(20).mean()).shift(1)
    df['price_vs_sma50'] = (df['Close'] / df['Close'].rolling(50).mean() - 1).shift(1)
    df['target'] = (df['Close'].pct_change().shift(-1) > 0).astype(int)

    features = ['ret1', 'ret5', 'ret10', 'vol5', 'vol20', 'rsi', 'volume_ratio', 'price_vs_sma50']
    df_clean = df.dropna()
    if df_clean.empty:
        return pd.Series(0.0, index=df.index)

    split_idx = int(len(df_clean) * train_ratio)
    train = df_clean.iloc[:split_idx]
    test = df_clean.iloc[split_idx:]

    # Expanding window walk‑forward
    X_train_init = train[features].values
    y_train_init = train['target'].values
    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_init)
    model.fit(X_train_scaled, y_train_init)

    positions = pd.Series(0.0, index=df_clean.index)
    for i, (idx, row) in enumerate(test.iterrows()):
        X_test = row[features].values.reshape(1, -1)
        X_test_scaled = scaler.transform(X_test)
        prob = model.predict_proba(X_test_scaled)[0, 1]
        positions.loc[idx] = 1.0 if prob > 0.5 else 0.0

        if (i + 1) % 20 == 0:
            train_so_far = df_clean.loc[:idx]
            X_train = train_so_far[features].values
            y_train = train_so_far['target'].values
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            model.fit(X_train_scaled, y_train)

    full_signal = pd.Series(0.0, index=df.index)
    full_signal.loc[positions.index] = positions
    return full_signal


# ---------------------------- PAIRS TRADING (BOT 4) ----------------------------
class PairsBacktest:
    """Market‑neutral pairs trading on two ETFs, long/short."""
    def __init__(self, config: Config, ticker1: str = "SPY", ticker2: str = "QQQ"):
        self.config = config
        self.t1 = ticker1
        self.t2 = ticker2

    def run(self) -> pd.DataFrame:
        """Return a DataFrame with equity curves and position change count."""
        if sm is None:
            logger.warning("statsmodels not available, skipping pairs trading")
            return pd.DataFrame()

        data1 = fetch_yahoo(self.t1, self.config.start_date, self.config.end_date, self.config.cache_dir)
        data2 = fetch_yahoo(self.t2, self.config.start_date, self.config.end_date, self.config.cache_dir)
        common = data1.index.intersection(data2.index)
        prices1 = data1['Close'].loc[common]
        prices2 = data2['Close'].loc[common]

        log1 = np.log(prices1)
        log2 = np.log(prices2)

        spread = pd.Series(index=common, dtype=float)
        hedge = pd.Series(index=common, dtype=float)
        zscore = pd.Series(index=common, dtype=float)
        signal = pd.Series(0, index=common, dtype=int)

        for i in range(self.config.pairs_lookback, len(common)):
            try:
                x = sm.add_constant(log2.iloc[i - self.config.pairs_lookback:i])
                y = log1.iloc[i - self.config.pairs_lookback:i]
                model = sm.OLS(y, x).fit()
                hedge.iloc[i] = model.params.iloc[1]
                spread.iloc[i] = log1.iloc[i] - model.params.iloc[1] * log2.iloc[i] - model.params.iloc[0]
            except:
                continue

            spread_win = spread.iloc[max(0, i - self.config.pairs_lookback):i].dropna()
            if len(spread_win) < 10:
                continue
            mu = spread_win.mean()
            sigma = spread_win.std()
            if sigma == 0:
                continue
            z = (spread.iloc[i] - mu) / sigma
            zscore.iloc[i] = z

            if signal.iloc[i - 1] == 0:
                if z > self.config.pairs_entry_z:
                    signal.iloc[i] = 1
                elif z < -self.config.pairs_entry_z:
                    signal.iloc[i] = -1
                else:
                    signal.iloc[i] = 0
            else:
                if abs(z) < self.config.pairs_exit_z:
                    signal.iloc[i] = 0
                else:
                    signal.iloc[i] = signal.iloc[i - 1]

        ret1 = prices1.pct_change().fillna(0)
        ret2 = prices2.pct_change().fillna(0)
        strat_ret = pd.Series(0.0, index=common)
        strat_ret[signal == 1] = -ret1[signal == 1] + ret2[signal == 1]
        strat_ret[signal == -1] = ret1[signal == -1] - ret2[signal == -1]

        pos_change = np.abs(signal.diff()).fillna(0)
        slippage_cost = pos_change * self.config.slippage_bps / 10000.0 * 2
        commission = (pos_change > 0) * self.config.min_commission * 2 / self.config.initial_capital
        strat_net = strat_ret - slippage_cost - commission

        bench_ret = (ret1 + ret2) / 2
        bench_equity = self.config.initial_capital * (1 + bench_ret).cumprod()
        strat_equity = self.config.initial_capital * (1 + strat_net).cumprod()

        result = pd.DataFrame({
            'Close': prices1,
            'Benchmark_Equity': bench_equity,
            'Strategy_Equity': strat_equity,
            'Benchmark_Simple_Ret': bench_ret,
            'Strategy_Net_Simple_Ret': strat_net,
            'Trade_Indicator': pos_change > 0
        })
        return result


# ---------------------------- WALK‑FORWARD WRAPPER ----------------------------
def walk_forward_analysis(
    config: Config,
    signal_func: Callable[..., pd.Series],
    **kwargs
) -> Dict:
    """
    Split data into training (parameter tuning) and test windows, evaluate only on test.
    For demonstration, we use a single train/test split based on years.
    """
    harness = BacktestHarness(config)
    data = harness.fetch_data()

    # Split by date
    train_end = data.index[int(len(data) * (config.train_years / (config.train_years + config.test_years)))]
    train_data = data[data.index <= train_end]
    test_data = data[data.index > train_end]

    if len(test_data) < 20:
        logger.warning("Not enough test data, fallback to full period.")
        signals = signal_func(data, **kwargs)
        results = harness.run_backtest(signals)
        return {"train_metrics": None, "test_metrics": harness.calculate_metrics(results)}

    signals_full = signal_func(data, **kwargs)
    signals_test = signals_full.loc[test_data.index]

    test_results = harness.run_backtest(signals_test.reindex(data.index).fillna(0))
    test_metrics = harness.calculate_metrics(test_results.loc[test_data.index])
    return {"train_metrics": None, "test_metrics": test_metrics}


# ---------------------------- REGIME ANALYSIS ----------------------------
def classify_regimes(df: pd.DataFrame) -> pd.Series:
    """
    Classify each day as 'trending' or 'ranging' based on ADX.
    Returns a Series of labels (0=ranging, 1=trending).
    """
    high = df['High']
    low = df['Low']
    close = df['Close']

    # True Range
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    # Directional Movement
    plus_dm = high.diff().clip(lower=0)
    minus_dm = low.diff().abs().clip(lower=0)
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    adx = dx.rolling(14).mean()

    # Regime: trending if ADX > 25, else ranging
    regime = (adx > 25).astype(int)
    return regime.fillna(0)


# ---------------------------- FINAL CONSOLIDATED REPORT ----------------------------
def final_report(
    config: Config,
    all_results: Dict[str, pd.DataFrame],
    regime_series: Optional[pd.Series] = None,
    show_plots: bool = False
):
    """
    Compile a DataFrame with key metrics for all strategies.
    all_results: dict of strategy_name -> results DataFrame from harness (with equity columns).
    """
    rows = []
    harness = BacktestHarness(config)
    
    for name, res in all_results.items():
        if res.empty:
            continue
        metrics = harness.calculate_metrics(res)
        metrics['Strategy'] = name
        rows.append(metrics)

    if not rows:
        logger.warning("No results to report.")
        return

    df_metrics = pd.DataFrame(rows).set_index('Strategy')
    
    # Add benchmark row from the first result
    if all_results:
        first_res = next((v for v in all_results.values() if not v.empty), None)
        if first_res is not None:
            bench_metrics = harness.calculate_metrics(first_res, use_strategy=False)
            df_metrics.loc['Benchmark'] = bench_metrics

    logger.info("\n" + "="*70)
    logger.info("FINAL ACCOUNTABILITY TABLE")
    logger.info("\n" + df_metrics.to_string(float_format=lambda x: f"{x:.2f}"))

    if show_plots:
        plt.figure(figsize=(14, 7))
        for name, res in all_results.items():
            if not res.empty:
                plt.plot(res.index, res['Strategy_Equity'], label=name, alpha=0.8)
        # Use first result's benchmark
        if first_res is not None:
            plt.plot(first_res.index, first_res['Benchmark_Equity'], 'k--', label='Benchmark')
        plt.title('Strategy Equity Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# ---------------------------- SENSITIVITY SWEEP ----------------------------
def sensitivity_sweep(
    config: Config,
    signal_func: Callable,
    param_name: str,
    param_values: List,
    metric: str = "Sharpe",
    **kwargs
):
    """Quick sweep of a parameter, returning a DataFrame of metric values."""
    harness = BacktestHarness(config)
    data = harness.fetch_data()
    results = []
    for val in param_values:
        kwargs[param_name] = val
        pos = signal_func(data, **kwargs)
        res = harness.run_backtest(pos)
        met = harness.calculate_metrics(res)[metric]
        results.append({param_name: val, metric: met})
    return pd.DataFrame(results)


# ---------------------------- MAIN ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Run 6‑bot backtest engine")
    parser.add_argument("--ticker", default="SPY", help="Primary ticker")
    parser.add_argument("--start", default="2010-01-01", help="Start date")
    parser.add_argument("--end", default="2023-01-01", help="End date")
    parser.add_argument("--bots", default="1,2,3,4,5,6", help="Comma‑sep bot numbers to run")
    parser.add_argument("--plot", action="store_true", help="Show equity curves")
    parser.add_argument("--sweep", action="store_true", help="Run parameter sweeps")
    parser.add_argument("--regime", action="store_true", help="Run regime analysis")
    args = parser.parse_args()

    config = Config(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        cache_dir="./data_cache"
    )
    bots = [int(x) for x in args.bots.split(",")]

    all_results = {}

    for bot_num in bots:
        logger.info(f"Running Bot {bot_num}...")
        try:
            if bot_num == 1:
                data = fetch_yahoo(config.ticker, config.start_date, config.end_date, config.cache_dir)
                pos = bot_1_trend_following(data, fast=config.trend_sma_fast, slow=config.trend_sma_slow)
                harness = BacktestHarness(config)
                res = harness.run_backtest(pos)
                all_results["1_Trend"] = res
                if args.sweep:
                    df_sweep = sensitivity_sweep(config, bot_1_trend_following, "fast",
                                                 [20, 50, 100, 200], slow=200)
                    logger.info("Trend Sweep:\n" + df_sweep.to_string())

            elif bot_num == 2:
                data = fetch_yahoo(config.ticker, config.start_date, config.end_date, config.cache_dir)
                pos = bot_2_mean_reversion(data, period=config.meanrev_rsi_period,
                                           oversold=config.meanrev_oversold,
                                           exit_rsi=config.meanrev_exit_rsi)
                harness = BacktestHarness(config)
                res = harness.run_backtest(pos)
                all_results["2_MeanRev"] = res

            elif bot_num == 3:
                data = fetch_yahoo(config.ticker, config.start_date, config.end_date, config.cache_dir)
                pos = bot_3_breakout(data, lookback=config.breakout_lookback, vol_mult=config.breakout_vol_mult)
                harness = BacktestHarness(config)
                res = harness.run_backtest(pos)
                all_results["3_Breakout"] = res

            elif bot_num == 4:
                pb = PairsBacktest(config, ticker1=config.ticker, ticker2="QQQ")
                res = pb.run()
                if not res.empty:
                    all_results["4_Pairs"] = res

            elif bot_num == 5:
                data = fetch_yahoo(config.ticker, config.start_date, config.end_date, config.cache_dir)
                pos = bot_5_vol_target(data, target_vol=config.vol_target_annual_vol,
                                       lookback=config.vol_lookback, use_trend_filter=True)
                harness = BacktestHarness(config)
                res = harness.run_backtest(pos)
                all_results["5_VolTarget"] = res

            elif bot_num == 6:
                data = fetch_yahoo(config.ticker, config.start_date, config.end_date, config.cache_dir)
                pos = bot_6_ml_signal(data, train_ratio=config.ml_train_ratio)
                harness = BacktestHarness(config)
                res = harness.run_backtest(pos)
                all_results["6_ML"] = res
        except Exception as e:
            logger.error(f"Error running Bot {bot_num}: {e}")
            continue

    if args.regime:
        data = fetch_yahoo(config.ticker, config.start_date, config.end_date, config.cache_dir)
        regime = classify_regimes(data)
    else:
        regime = None

    final_report(config, all_results, regime_series=regime, show_plots=args.plot)


if __name__ == "__main__":
    main()
