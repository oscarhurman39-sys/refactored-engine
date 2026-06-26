import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

def run_pairs_bot(
    ticker1: str = "XOM",
    ticker2: str = "CVX",
    start: str = "2015-01-01",
    end: str = "2023-01-01",
    initial_capital: float = 100_000.0,
    lookback_ols: int = 120,          # days for hedge ratio & spread estimation
    lookback_zscore: int = 60,        # days for z‑score normalisation
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    use_half_life_scaling: bool = True,
    test_coint: bool = True,
    coint_pvalue_threshold: float = 0.05,
    use_regime_filter: bool = True,
    adx_period: int = 14,
    adx_trend_threshold: int = 25,    # only trade when ADX < 25 (ranging market)
    slippage_bps: float = 5.0,        # per leg per trade
    min_commission: float = 0.0,      # per leg per trade
    show_plots: bool = True,
) -> pd.DataFrame:
    """
    Beefed‑up pairs trading bot with advanced features:
    - Half-life scaling of entry thresholds
    - ADX regime filtering (only trade in ranging markets)
    - ADF cointegration testing
    - State-machine signal generation
    - Dual-leg transaction cost modeling
    - Anti-look-ahead bias enforcement
    
    Returns a DataFrame with equity curves, Z‑score, and diagnostics.
    """

    # 1. Download data
    print(f"[-] Fetching data for {ticker1} and {ticker2}...")
    df1 = yf.download(ticker1, start=start, end=end, progress=False)
    df2 = yf.download(ticker2, start=start, end=end, progress=False)

    # Extract Close and handle multi‑index
    if isinstance(df1.columns, pd.MultiIndex):
        p1 = df1['Close'].squeeze()
        p2 = df2['Close'].squeeze()
    else:
        p1 = df1['Close']
        p2 = df2['Close']

    data = pd.DataFrame({ticker1: p1, ticker2: p2}).dropna()
    log1 = np.log(data[ticker1])
    log2 = np.log(data[ticker2])

    # 2. ADX regime filter (optional)
    if use_regime_filter:
        print("[!] Computing ADX regime filter...")
        # Use averaged highs/lows for market regime proxy
        hilo1 = yf.download(ticker1, start=start, end=end, progress=False)[['High', 'Low']]
        hilo2 = yf.download(ticker2, start=start, end=end, progress=False)[['High', 'Low']]
        # Align indexes
        hilo1 = hilo1.reindex(data.index)
        hilo2 = hilo2.reindex(data.index)
        high = (hilo1['High'] + hilo2['High']) / 2
        low = (hilo1['Low'] + hilo2['Low']) / 2
        close = (data[ticker1] + data[ticker2]) / 2

        # True Range
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(adx_period).mean()
        plus_dm = high.diff().clip(lower=0)
        minus_dm = low.diff().abs().clip(lower=0)
        plus_di = 100 * (plus_dm.rolling(adx_period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(adx_period).mean() / atr)
        dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
        adx = dx.rolling(adx_period).mean()
        regime_ok = (adx < adx_trend_threshold).fillna(0).astype(int)
    else:
        regime_ok = pd.Series(1, index=data.index)

    # 3. Rolling hedge ratio and spread
    print("[!] Calculating rolling spread and z‑score...")
    hedge = pd.Series(index=data.index, dtype=float)
    spread = pd.Series(index=data.index, dtype=float)
    half_life = pd.Series(index=data.index, dtype=float)

    for i in range(lookback_ols, len(data)):
        x = log2.iloc[i - lookback_ols:i]
        y = log1.iloc[i - lookback_ols:i]
        X = sm.add_constant(x)
        model = sm.OLS(y, X).fit()
        hedge.iloc[i] = model.params.iloc[1]   # slope
        spread.iloc[i] = log1.iloc[i] - hedge.iloc[i] * log2.iloc[i] - model.params.iloc[0]

        # Estimate half‑life from spread window
        spread_win = spread.iloc[i - lookback_ols:i].dropna()
        if len(spread_win) > 20:
            lagged = spread_win.shift(1)
            delta = spread_win - lagged
            mask = ~(lagged.isna() | delta.isna())
            if mask.sum() > 5:
                res = sm.OLS(delta[mask], sm.add_constant(lagged[mask])).fit()
                slope_hl = res.params[lagged.name]
                if slope_hl < 0:
                    half_life.iloc[i] = -np.log(2) / slope_hl
                else:
                    half_life.iloc[i] = np.nan

    # 4. Dynamic z‑score
    zscore = pd.Series(index=data.index, dtype=float)
    for i in range(lookback_zscore, len(data)):
        win = spread.iloc[i - lookback_zscore:i].dropna()
        if len(win) < 10:
            continue
        mu = win.mean()
        sigma = win.std()
        if sigma == 0:
            continue
        zscore.iloc[i] = (spread.iloc[i] - mu) / sigma

    # Scale entry threshold by half‑life
    if use_half_life_scaling:
        avg_hl = half_life.rolling(lookback_zscore).mean()
        scaling = np.sqrt(avg_hl / 20).clip(lower=0.5, upper=2.0)
        dyn_entry_z = entry_z * scaling
    else:
        dyn_entry_z = entry_z

    # 5. State‑machine signal generation
    print("[!] Generating signals...")
    signal = pd.Series(0, index=data.index, dtype=int)   # 0=flat, 1=long T1/short T2, -1=short T1/long T2
    in_position = 0

    for i in range(lookback_ols, len(data)):
        if pd.isna(zscore.iloc[i]) or (isinstance(dyn_entry_z, pd.Series) and pd.isna(dyn_entry_z.iloc[i])):
            signal.iloc[i] = signal.iloc[i-1] if i > 0 else 0
            continue
        if regime_ok.iloc[i] == 0:
            signal.iloc[i] = 0
            in_position = 0
            continue

        # Cointegration check every 20 days
        if test_coint and i % 20 == 0 and i >= lookback_ols:
            spread_win = spread.iloc[i - lookback_ols:i].dropna()
            if len(spread_win) > 30:
                pvalue = adfuller(spread_win)[1]
                coint_ok = pvalue < coint_pvalue_threshold
            else:
                coint_ok = True
        else:
            coint_ok = True

        if not coint_ok:
            signal.iloc[i] = 0
            in_position = 0
            continue

        curr_z = zscore.iloc[i]
        thresh = dyn_entry_z.iloc[i] if isinstance(dyn_entry_z, pd.Series) else dyn_entry_z

        if in_position == 0:
            if curr_z > thresh:
                signal.iloc[i] = -1   # short T1, long T2
                in_position = -1
            elif curr_z < -thresh:
                signal.iloc[i] = 1    # long T1, short T2
                in_position = 1
            else:
                signal.iloc[i] = 0
        else:
            # Exit when z‑score crosses exit_z towards zero
            if (in_position == 1 and curr_z > -exit_z) or \
               (in_position == -1 and curr_z < exit_z):
                signal.iloc[i] = 0
                in_position = 0
            else:
                signal.iloc[i] = in_position

    # 6. Returns & costs
    # Anti‑look‑ahead: shift signal by 1
    executed = signal.shift(1).fillna(0)
    ret1 = data[ticker1].pct_change().fillna(0)
    ret2 = data[ticker2].pct_change().fillna(0)

    # Strategy gross return: 1 => +ret1 -ret2, -1 => -ret1 +ret2
    strat_gross = executed * (ret1 - ret2)

    # Transaction costs (both legs trade on a signal change)
    pos_change = np.abs(signal.diff()).fillna(0)
    slippage_pct = pos_change * (slippage_bps / 10000.0) * 2      # two legs
    commission_pct = (pos_change > 0) * (min_commission * 2) / initial_capital
    strat_net = strat_gross - slippage_pct - commission_pct

    # Benchmark: equal‑weight buy & hold
    bench_ret = (ret1 + ret2) / 2

    # Equity curves
    bench_equity = initial_capital * (1 + bench_ret).cumprod()
    strat_equity = initial_capital * (1 + strat_net).cumprod()

    # Store everything in a DataFrame for the report
    results = pd.DataFrame({
        'Benchmark_Equity': bench_equity,
        'Strategy_Equity': strat_equity,
        'Z_Score': zscore,
        'Executed_Position': executed,
        'Spread': spread,
        'Half_Life': half_life,
        'Strategy_Return': strat_net,
        'Benchmark_Return': bench_ret,
        'Position_Change': pos_change
    }, index=data.index)

    # 7. Print report
    total_ret = (strat_equity.iloc[-1] / initial_capital - 1) * 100
    cagr = ((strat_equity.iloc[-1] / initial_capital) ** (252 / len(strat_equity)) - 1) * 100
    daily_ret = strat_net.dropna()
    sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252) if daily_ret.std() != 0 else 0
    max_dd = ((strat_equity / strat_equity.cummax()) - 1).min() * 100
    trades = int(pos_change.sum())

    bench_ret_val = (bench_equity.iloc[-1] / initial_capital - 1) * 100

    print("\n" + "="*60)
    print(f"  BEEFED‑UP PAIRS BOT: {ticker1} / {ticker2}")
    print("="*60)
    print(f"{'Metric':<20} {'Strategy':>12}   {'50/50 Benchmark':>16}")
    print("-"*60)
    print(f"{'Total Return %':<20} {total_ret:>12.2f}   {bench_ret_val:>16.2f}")
    print(f"{'CAGR %':<20} {cagr:>12.2f}")
    print(f"{'Sharpe':<20} {sharpe:>12.2f}")
    print(f"{'Max Drawdown %':<20} {max_dd:>12.2f}")
    print(f"{'Trades':<20} {trades:>12}")
    print("="*60)

    # 8. Plotting
    if show_plots:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                        gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
        # Equity curves
        ax1.plot(results.index, results['Benchmark_Equity'],
                 label='50/50 Buy & Hold', color='gray', alpha=0.7)
        ax1.plot(results.index, results['Strategy_Equity'],
                 label='Pairs Strategy', color='purple', lw=2)
        ax1.set_title(f"Pairs Trading: {ticker1} / {ticker2}")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Z‑score with bands
        ax2.plot(results.index, results['Z_Score'], label='Z‑Score', color='blue', alpha=0.6)
        ax2.axhline(entry_z, color='red', linestyle='--', alpha=0.5, label=f'Entry ±{entry_z}')
        ax2.axhline(-entry_z, color='green', linestyle='--', alpha=0.5)
        ax2.axhline(exit_z, color='orange', linestyle=':', alpha=0.5, label=f'Exit ±{exit_z}')
        ax2.axhline(-exit_z, color='orange', linestyle=':', alpha=0.5)
        ax2.axhline(0, color='black', alpha=0.3)
        ax2.set_title("Spread Z‑Score")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    return results


# Example standalone run
if __name__ == "__main__":
    run_pairs_bot(
        ticker1="XOM",
        ticker2="CVX",
        start="2015-01-01",
        end="2023-01-01",
        show_plots=True
    )
