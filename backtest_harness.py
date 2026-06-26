import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

class BacktestHarness:
    def __init__(self, ticker: str, start_date: str, end_date: str, 
                 initial_capital: float = 100000.0, slippage_bps: float = 5.0):
        """
        The defensive core engine. Enforces data integrity and benchmarks.
        :param slippage_bps: Basis points per trade to simulate market impact/fees (1 bps = 0.01%)
        """
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.slippage_pct = slippage_bps / 10000.0
        self.data = pd.DataFrame()
        
    def fetch_data(self) -> pd.DataFrame:
        """Fetch historical data and clean it."""
        print(f"[-] Fetching data for {self.ticker}...")
        df = yf.download(self.ticker, start=self.start_date, end=self.end_date)
        if df.empty:
            raise ValueError(f"No data returned for ticker {self.ticker}")
        
        # Ensure single-level columns if yfinance returns multi-index
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
            
        self.data = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        return self.data

    def run_backtest(self, signals: pd.Series) -> pd.DataFrame:
        """
        Executes positions based on signals. 
        CRITICAL: Signals must be shifted by 1 bar to prevent look-ahead bias.
        signals: Series of 1 (Long), 0 (Cash/Flat)
        """
        if self.data.empty:
            self.fetch_data()
            
        results = self.data.copy()
        
        # ANTI-LYING DEFENSE: Shift signal by 1 day. 
        # A signal generated at the close of day T can only be executed on day T+1.
        results['Signal'] = signals.astype(int)
        results['Executed_Position'] = results['Signal'].shift(1).fillna(0).astype(int)
        
        # Calculate daily asset log returns
        results['Asset_Return'] = np.log(results['Close'] / results['Close'].shift(1))
        
        # Strategy raw return before friction
        results['Strategy_Raw_Return'] = results['Executed_Position'] * results['Asset_Return']
        
        # Detect trades for slippage penalty (Position change means a transaction happened)
        # Diff != 0 implies a buy or a sell action
        results['Position_Change'] = results['Executed_Position'].diff().abs().fillna(0)
        results['Slippage_Cost'] = results['Position_Change'] * self.slippage_pct
        
        # Net strategy returns
        results['Strategy_Net_Return'] = results['Strategy_Raw_Return'] - results['Slippage_Cost']
        
        # Equity Curves (Cumulative product of linear returns)
        results['Benchmark_Equity'] = self.initial_capital * np.exp(results['Asset_Return'].cumsum().fillna(0))
        results['Strategy_Equity'] = self.initial_capital * np.exp(results['Strategy_Net_Return'].cumsum().fillna(0))
        
        return results

    def calculate_metrics(self, df: pd.DataFrame, column_prefix: str) -> dict:
        """Computes performance statistics securely."""
        equity_col = f'{column_prefix}_Equity'
        return_col = f'{column_prefix}_Return' if column_prefix == 'Benchmark' else 'Strategy_Net_Return'
        
        total_days = len(df)
        years = total_days / 252.0
        
        final_val = df[equity_col].iloc[-1]
        total_return = (final_val / self.initial_capital) - 1
        cagr = (final_val / self.initial_capital) ** (1 / years) - 1 if final_val > 0 else -1
        
        # Sharpe Ratio (Assuming Risk-Free Rate = 0 for simplicity)
        daily_returns = df[return_col].dropna()
        if daily_returns.std() != 0:
            sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
        else:
            sharpe = 0.0
            
        # Max Drawdown
        rolling_max = df[equity_col].cummax()
        drawdowns = (df[equity_col] - rolling_max) / rolling_max
        max_dd = drawdowns.min()
        
        # Trade count (only applies to strategy)
        trades = int(df['Position_Change'].sum()) if 'Position_Change' in df.columns else 0
        
        return {
            "Total Return": f"{total_return * 100:.2f}%",
            "CAGR": f"{cagr * 100:.2f}%",
            "Sharpe Ratio": f"{sharpe:.2f}",
            "Max Drawdown": f"{max_dd * 100:.2f}%",
            "Trades Executed": trades if column_prefix != 'Benchmark' else "N/A"
        }

    def generate_report(self, results_df: pd.DataFrame):
        """Prints the comparative accountability report and plots equity curves."""
        strat_metrics = self.calculate_metrics(results_df, 'Strategy')
        bench_metrics = self.calculate_metrics(results_df, 'Benchmark')
        
        print("\n" + "="*45)
        print("        CROSS-EXAMINATION REPORT")
        print("="*45)
        print(f"{'Metric':<20} | {'Strategy':<12} | {'SPY Benchmark':<12}")
        print("-"*45)
        for metric in ["Total Return", "CAGR", "Sharpe Ratio", "Max Drawdown", "Trades Executed"]:
            print(f"{metric:<20} | {strat_metrics[metric]:<12} | {bench_metrics[metric]:<12}")
        print("="*45)
        
        # Plotting
        plt.figure(figsize=(12, 6))
        plt.plot(results_df['Benchmark_Equity'], label='SPY Benchmark (Buy & Hold)', color='gray', alpha=0.7)
        plt.plot(results_df['Strategy_Equity'], label='Strategy Engine', color='blue', lw=2)
        plt.title(f"Equity Curve Baseline Comparison ({self.ticker})")
        plt.xlabel("Date")
        plt.ylabel("Portfolio Value ($)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

# ==========================================
# SANITY CHECK RUN: The "Always Long" Strategy
# ==========================================
if __name__ == "__main__":
    # Test harness over a 5-year period
    harness = BacktestHarness(ticker="SPY", start_date="2018-01-01", end_date="2023-01-01", slippage_bps=5.0)
    data = harness.fetch_data()
    
    # Generate dummy strategy: "Always Long" (Signal = 1 every single day)
    always_long_signals = pd.Series(1, index=data.index)
    
    # Run harness
    backtest_results = harness.run_backtest(always_long_signals)
    harness.generate_report(backtest_results)
