# Trading Strategy Research & Backtest Lab

**Status: research / education only.** No live broker accounts, no real money, no API trading keys. Everything here runs on historical data and paper simulation.

## Overview

This project implements six trading bot archetypes to investigate why market prices move and to stress-test common trading hypotheses. Each bot represents a different philosophy:

1. **Bot 1 — Trend Following** (momentum, slow)
   - Thesis: trends persist; ride them, cut losers fast
   - Wins when: sustained directional markets (strong bull or bear runs)
   - Dies when: choppy, range-bound markets (gets whipsawed)

2. **Bot 2 — Mean Reversion**
   - Thesis: price overshoots and snaps back to average
   - Wins when: range-bound, stable markets
   - Dies when: strong trends (falling knife syndrome)

3. **Bot 3 — Breakout / Momentum (fast)**
   - Thesis: when price breaks a key level on volume, it continues
   - Wins when: volatility expansion, new-information moves
   - Dies when: false breakouts in quiet markets

4. **Bot 4 — Pairs / Statistical Arbitrage (market-neutral)**
   - Thesis: two correlated assets diverge temporarily, then re-converge
   - Wins when: historical relationship holds
   - Dies when: relationship breaks (regime change)

5. **Bot 5 — Volatility-Targeted Allocation (risk-based)**
   - Thesis: don't predict direction — control risk. Size inversely to volatility
   - Wins when: smooths returns, reduces drawdowns
   - Dies when: lags raw buy-and-hold in calm bull markets

6. **Bot 6 — ML Signal (the seductive, dangerous one)**
   - Thesis: model learns patterns that predict direction
   - Wins when: ...rarely, honestly, on free daily data
   - Dies when: **OVERFITTING** (the main event)

## Architecture

### `engine/` — the tested core (start here)

`engine/` is the canonical, test-covered implementation. 133 tests, no network,
no API keys, runs in under a second.

| Module | Purpose |
|---|---|
| `engine/harness.py` | Vectorised backtest core: positions in, equity out |
| `engine/metrics.py` | Metrics + **Deflated Sharpe** (multiple-testing correction) |
| `engine/data.py` | Deterministic synthetic fixtures + cached yfinance loader |
| `engine/report.py` | Strategy vs buy-and-hold with an honest verdict line |
| `engine/osint/` | Bot 7: the OSINT event archetype — see [docs/OSINT.md](docs/OSINT.md) |

```bash
pip install -r requirements.txt
python -m pytest          # 133 tests
python -m engine.report    # offline end-to-end demo
```

**The sanity invariant.** `tests/test_harness.py` asserts that a constant
always-long position reproduces buy-and-hold net of exactly one entry cost. If
that test ever fails, the plumbing is wrong and no strategy result from this
repo means anything. It is the first test in the file for that reason.

Three defects in the legacy `backtest_harness.py` are what `engine/harness.py`
exists to not have, each now covered by a regression test:

1. **P&L was double-counted** on any bar where the position changed — the trade
   block credited the old position's move, then the mark-to-market block
   credited the new position's move over the same bar.
2. **Costs were O(n²)** — recomputed over the entire price history inside the
   per-bar loop.
3. **`win_rate` was structurally always 0** — trades never recorded a P&L, so
   the `t.get('pnl', 0) > 0` check could never be true.

### Legacy scripts

The top-level scripts (`backtest_harness.py`, `backtest_engine.py`,
`full_backtest.py`, `master_backtest.py`, `bot_strategies.py`, …) predate
`engine/` and are four overlapping implementations of the same idea with no
test coverage. They are left in place so existing work isn't broken, but
**new work should go in `engine/`**, and results from the legacy scripts should
be re-run through `engine/harness.py` before being believed.

### Core Modules (legacy)

- **`bot_strategies.py`**: Implements 6 trading bots
  - Base `BotStrategy` class
  - 6 concrete implementations
  - Factory function for easy bot instantiation

- **`backtest_harness.py`**: Rigorous backtesting framework
  - Anti-lying defenses:
    - No look-ahead bias (signal lagging)
    - Transaction costs (commission + slippage)
    - Survivorship bias checks
    - Walk-forward validation
  - Metrics computation (Sharpe, max DD, win rate, etc.)
  - Benchmark (SPY buy-and-hold)

- **`bot_runner.py`**: Orchestration layer
  - Load data
  - Run all 6 bots
  - Parameter sensitivity analysis
  - Generate accountability report

- **`dashboard.html`**: Interactive web UI
  - Select and configure bot
  - Run backtest
  - Visualize equity curves
  - Parameter sensitivity

## Anti-Lying Defenses

### 1. No Look-Ahead Bias
At bar *t*, bots can only use data available *at or before* the close of *t*. Signals are lagged by 1 bar.

### 2. Transaction Costs
Modeled as:
- Commission: 0.1% per trade (realistic for retail)
- Slippage: 5 basis points per trade

### 3. Survivorship Bias
Explicit warnings if a ticker has <100 bars (possible delisting/recent IPO).

### 4. Walk-Forward Validation
Data split into train/test windows. Tune parameters on train, evaluate once on untouched test.

## Metrics

Each bot is measured on:
- **Total Return**: ending capital / starting capital
- **CAGR**: compound annual growth rate
- **Sharpe Ratio**: risk-adjusted return (the one that matters most)
- **Max Drawdown**: worst peak-to-trough decline
- **Win Rate**: % of profitable trades
- **Number of Trades**: sample size sanity check
- **Parameter Sensitivity**: fragility check (susceptible to overfitting?)

## Accountability Questions

Each bot must answer:

1. **What specific market condition makes you lose money, and how often has that condition occurred historically?**
2. **What's your worst peak-to-trough drawdown in the backtest, and would a real person actually hold through it?**
3. **How many trades did your result depend on? (If the whole edge is 3 lucky trades, it's noise.)**
4. **How sensitive are you to your parameters? (If changing the SMA from 200 to 190 destroys returns, you're overfit.)**
5. **After realistic fees + slippage, do you still beat just buying and holding SPY? (The honest benchmark.)**

## Installation

```bash
git clone https://github.com/oscarhurman39-sys/refactored-engine.git
cd refactored-engine
pip install -r requirements.txt
```

## Usage

### 1. Run All Bots & Generate Report

```python
from bot_runner import BotRunner

runner = BotRunner(ticker='SPY', lookback_years=5)
runner.load_data()
runner.run_all_bots()
report = runner.generate_accountability_report()
print(report)
runner.save_report('bot_report.txt')
```

### 2. Analyze Parameter Sensitivity

```python
sensitivity = runner.parameter_sensitivity(
    bot_id=1, 
    param_name='fast_sma', 
    test_range=range(30, 80, 5)
)
print(f"Return range: {sensitivity['return_range']:.2%}")
print(f"Is fragile: {sensitivity['is_fragile']}")
```

### 3. Interactive Dashboard

Open `dashboard.html` in a browser and:
- Select a bot
- Configure parameters
- Run backtest
- Visualize equity curves
- Analyze sensitivity

## Key Findings (Template)

The honest framing:

> **None of the six archetypes has a verified edge.** Public strategies are public *because* they don't reliably print money — a genuine moneymaker stays private.
>
> Treat every promising backtest result as guilty until proven innocent. The most common ways a backtest lies are:
> 1. Look-ahead bias (using tomorrow's data today)
> 2. Ignoring transaction costs
> 3. Survivorship bias (only counting stocks that survived)
> 4. Overfitting (parameters tuned on the entire dataset)
> 5. Lucky timing (entire edge depends on 3 trades)

## The Guardrail

This produces **knowledge and code**, not a money machine. A backtest that looks profitable is a hypothesis, not a result — and the gap between backtest and live performance is where almost all retail traders fail.

**The most valuable thing you can build here isn't a winning bot. It's a reliable bullshit detector for trading strategies — including your own.**

## Dependencies

- `pandas`, `numpy`, `scipy` — data handling and stats
- `scikit-learn` — ML for Bot 6
- `yfinance` — free historical data
- `matplotlib` — plotting (optional)
- Plotly — dashboard charts

## License

Educational use only. No warranty. See LICENSE.
