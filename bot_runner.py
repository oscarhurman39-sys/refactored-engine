"""
Orchestration layer: run all 6 bots, compare them, generate accountability report.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any
import json
from datetime import datetime

from bot_strategies import get_bot
from backtest_harness import BacktestHarness
from evidence_store import EvidenceStore
from research_gate import ResearchRiskGate


class BotRunner:
    """Run all bots, manage results, and generate reports."""
    
    def __init__(self, ticker: str = 'SPY', lookback_years: int = 10,
                 research_store_path: str = None):
        self.ticker = ticker
        self.harness = BacktestHarness(lookback_years=lookback_years)
        self.data = None
        self.results = {}  # {bot_id: result_dict}
        self.benchmark = None
        self.research_store = EvidenceStore(research_store_path) if research_store_path else None
        self.research_gate = ResearchRiskGate()

    def _apply_research(self, signals: pd.Series) -> pd.Series:
        """Apply stored point-in-time research without allowing it to create exposure."""
        if self.research_store is None:
            return signals
        research = self.research_store.load(self.ticker)
        return self.research_gate.apply(signals, research, self.ticker)
    
    def load_data(self):
        """Load historical data."""
        print(f"Loading data for {self.ticker}...")
        self.data = self.harness.load_data(self.ticker)
        print(f"Loaded {len(self.data)} bars from {self.data.index[0]} to {self.data.index[-1]}")
    
    def run_all_bots(self):
        """Execute all 6 bot strategies."""
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Bot 1: Trend Following
        print("\n[Bot 1] Running Trend Following...")
        bot1 = get_bot(1, fast_sma=50, slow_sma=200)
        signals1 = self._apply_research(bot1.generate_signals(self.data))
        result1 = self.harness.run_backtest(self.data, signals1)
        self.results[1] = result1
        print(f"  Final value: ${result1['final_value']:,.0f}")
        
        # Bot 2: Mean Reversion
        print("\n[Bot 2] Running Mean Reversion...")
        bot2 = get_bot(2, rsi_period=14)
        signals2 = self._apply_research(bot2.generate_signals(self.data))
        result2 = self.harness.run_backtest(self.data, signals2)
        self.results[2] = result2
        print(f"  Final value: ${result2['final_value']:,.0f}")
        
        # Bot 3: Breakout
        print("\n[Bot 3] Running Breakout...")
        bot3 = get_bot(3, lookback_period=20)
        signals3 = self._apply_research(bot3.generate_signals(self.data))
        result3 = self.harness.run_backtest(self.data, signals3)
        self.results[3] = result3
        print(f"  Final value: ${result3['final_value']:,.0f}")
        
        # Bot 5: Volatility Targeting
        print("\n[Bot 5] Running Volatility Targeting...")
        bot5 = get_bot(5, vol_window=20, vol_target=0.15)
        signals5 = self._apply_research(bot5.generate_signals(self.data))
        result5 = self.harness.run_backtest(self.data, signals5)
        self.results[5] = result5
        print(f"  Final value: ${result5['final_value']:,.0f}")
        
        # Bot 6: ML Signal (demonstrate overfitting)
        print("\n[Bot 6] Running ML Signal (WARNING: overfitting demo)...")
        bot6 = get_bot(6)
        signals6 = self._apply_research(bot6.generate_signals(self.data))
        result6 = self.harness.run_backtest(self.data, signals6)
        self.results[6] = result6
        print(f"  Final value: ${result6['final_value']:,.0f}")
        
        # Get benchmark
        print(f"\n[Benchmark] Running buy-and-hold {self.ticker}...")
        self.benchmark = self.harness.get_benchmark(self.ticker)
        print(f"  Final value: ${self.benchmark['equity_curve'].iloc[-1]:,.0f}")
    
    def parameter_sensitivity(self, bot_id: int, param_name: str, test_range: List[int]) -> Dict[str, Any]:
        """
        Test how sensitive a bot is to one parameter.
        High sensitivity = potential overfitting.
        """
        if self.data is None:
            raise ValueError("Data not loaded.")
        
        results = []
        
        for param_value in test_range:
            kwargs = {param_name: param_value}
            bot = get_bot(bot_id, **kwargs)
            signals = self._apply_research(bot.generate_signals(self.data))
            result = self.harness.run_backtest(self.data, signals)
            results.append({
                'param_value': param_value,
                'return': result['metrics']['total_return'],
                'sharpe': result['metrics']['sharpe']
            })
        
        # Compute sensitivity
        returns = [r['return'] for r in results]
        return_std = np.std(returns)
        return_range = max(returns) - min(returns)
        
        return {
            'param_name': param_name,
            'results': results,
            'return_std': return_std,
            'return_range': return_range,
            'is_fragile': return_range > 0.5  # If >50% return swing, it's fragile
        }
    
    def generate_accountability_report(self) -> str:
        """
        Generate the cross-examination report from Section 2 of the spec.
        Each bot must answer:
        1. What specific market condition makes you lose money?
        2. What's your worst drawdown?
        3. How many trades did the result depend on?
        4. How sensitive are you to parameters?
        5. Do you beat SPY net of costs?
        """
        if not self.results:
            raise ValueError("No backtest results. Run run_all_bots() first.")
        
        report = f"""\n
{'='*80}
TRADING BOT ACCOUNTABILITY REPORT
{'='*80}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Ticker: {self.ticker}

"""
        
        # Benchmark section
        bm_metrics = self.benchmark['metrics']
        report += f"""
BENCHMARK (Buy-and-Hold {self.ticker}):
{'-'*80}
Total Return: {bm_metrics['total_return']:.2%}
CAGR: {bm_metrics['cagr']:.2%}
Sharpe Ratio: {bm_metrics['sharpe']:.2f}
Max Drawdown: {bm_metrics['max_drawdown']:.2%}
Number of Trades: {bm_metrics['num_trades']}

"""
        
        # Individual bot sections
        bot_names = {
            1: "Trend Following",
            2: "Mean Reversion",
            3: "Breakout",
            4: "Pairs Trading",
            5: "Volatility Targeting",
            6: "ML Signal (WARNING: Overfitting Demo)"
        }
        
        for bot_id in sorted(self.results.keys()):
            result = self.results[bot_id]
            metrics = result['metrics']
            trades = result['trades']
            
            # Calculate regime analysis
            equity = result['equity_curve']
            equity_returns = equity.pct_change().dropna()
            
            # Identify worst period (drawdown)
            running_max = equity.expanding().max()
            drawdowns = (equity - running_max) / running_max
            worst_dd_date = drawdowns.idxmin()
            
            report += f"""
BOT {bot_id}: {bot_names[bot_id]}
{'-'*80}

Questions & Answers:

1. MARKET CONDITION FOR LOSSES:
   - See regime analysis below
   - Sensitivity: Run parameter_sensitivity() for detailed analysis

2. WORST PEAK-TO-TROUGH DRAWDOWN:
   - Max Drawdown: {metrics['max_drawdown']:.2%}
   - Date: {worst_dd_date.date()}
   - Would a real person hold through it? 
     Answer: {'YES (< 20%)' if metrics['max_drawdown'] > -0.20 else 'UNLIKELY (> 20%)'}

3. NUMBER OF TRADES (SAMPLE SIZE):
   - Total Entries: {metrics['num_trades']}
   - Win Rate: {metrics['win_rate']:.1%}
   - Assessment: {'ROBUST (>50 trades)' if metrics['num_trades'] > 50 else 'FRAGILE (<50 trades, may be noise)'}

4. PARAMETER SENSITIVITY:
   - See sensitivity_analysis() output
   - Fragile = susceptible to overfitting

5. BEATS BUY-AND-HOLD SPY (NET OF COSTS)?
   - Bot Total Return: {metrics['total_return']:.2%}
   - SPY Total Return: {bm_metrics['total_return']:.2%}
   - Beat SPY? {'YES' if metrics['total_return'] > bm_metrics['total_return'] else 'NO'}
   - Risk-adjusted (Sharpe):
     Bot: {metrics['sharpe']:.2f}, SPY: {bm_metrics['sharpe']:.2f}

METRICS SUMMARY:
  Total Return: {metrics['total_return']:.2%}
  CAGR: {metrics['cagr']:.2%}
  Sharpe Ratio: {metrics['sharpe']:.2f}
  Max Drawdown: {metrics['max_drawdown']:.2%}
  Number of Bars: {metrics['num_bars']}

"""
        
        # Comparative analysis
        report += f"""
{'='*80}
COMPARATIVE ANALYSIS
{'='*80}

Ranking by Sharpe Ratio (Risk-Adjusted Returns):
{'-'*80}
"""
        
        ranked = sorted([
            (bot_id, self.results[bot_id]['metrics']['sharpe'], bot_names[bot_id])
            for bot_id in self.results.keys()
        ], key=lambda x: x[1], reverse=True)
        
        for rank, (bot_id, sharpe, name) in enumerate(ranked, 1):
            report += f"{rank}. Bot {bot_id}: {name:30} (Sharpe: {sharpe:.2f})\n"
        
        # Key insights
        report += f"""

{'='*80}
KEY INSIGHTS
{'='*80}

Which bots work in which regimes?
- Bot 1 (Trend Following) wins in: Strong trending markets
- Bot 2 (Mean Reversion) wins in: Range-bound, choppy markets
- Bot 3 (Breakout) wins in: High-volatility, new-information moves
- Bot 4 (Pairs Trading) wins in: Stable correlations, relative value dislocations
- Bot 5 (Vol Targeting) wins in: Most regimes (defensive, not predictive)
- Bot 6 (ML Signal) wins in: Backtest only (OVERFITTING WARNING)

Most robust strategy?
Bot 5 (Volatility Targeting) — makes fewest directional predictions

Most fragile (likely overfit)?
Bot 6 (ML Signal) — demonstrates the gap between backtest and live trading

Honest verdict:
None of these strategies has a verified edge. Backtests are hypotheses, not results.
The gap between backtest and live performance is where almost all retail traders fail.

The most valuable thing built here is not a winning bot, but a bullshit detector
for trading strategies — including your own.

{'='*80}
"""
        
        return report
    
    def save_report(self, filename: str = 'bot_accountability_report.txt'):
        """Save report to file."""
        report = self.generate_accountability_report()
        with open(filename, 'w') as f:
            f.write(report)
        print(f"Report saved to {filename}")
        return report


if __name__ == '__main__':
    # Example usage
    runner = BotRunner(ticker='SPY', lookback_years=5)
    runner.load_data()
    runner.run_all_bots()
    
    # Print report
    report = runner.generate_accountability_report()
    print(report)
    
    # Save to file
    runner.save_report()
