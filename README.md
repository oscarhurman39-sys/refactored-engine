# Trading Strategy Research & Backtest Lab

> **New safety-first package:** development is moving into `refactored_engine/`. The original scripts remain available as research references and have not been deleted.

## Cautious Sentinel

The new package is a guarded XAUUSD pipeline: completed market data creates a trade proposal, World Monitor may only preserve/reduce/veto it, the locked risk controller calculates quantity, and an execution adapter receives an order only after the decision and intent are stored.

Real-money MT5 submission is deliberately unavailable. The included MT5 boundary can observe and reconcile a demo account. Demo submission code now exists behind an account binding, an off-by-default configuration switch, and an exact environment acknowledgement. Its failure behavior is covered by a fake terminal, but it is **not broker-certified** and the example profile keeps submission disabled.

Quick checks:

```powershell
py -3 -m pip install -e ".[test]"
py -3 -m pytest -q
py -3 -m refactored_engine.cli validate-config --config config/paper.yaml
py -3 -m refactored_engine.cli initialize-db --config config/replay.yaml
```

Create reviewable local release evidence without connecting to a broker:

```powershell
py -3 -m pip install -e ".[test,security]"
py -3 -m pytest -q --junitxml=reports/pytest.xml
py -3 -m pip_audit . --strict --progress-spinner off --format json --output reports/dependency-audit.json
py -3 -m refactored_engine.cli emergency-drill --config config/paper.yaml --output reports/emergency-drill.json
py -3 -m refactored_engine.cli release-evidence --config config/paper.yaml --test-report reports/pytest.xml --dependency-audit-report reports/dependency-audit.json --output reports/release-evidence.json
```

The bundle says `REVIEW_REQUIRED` even when every local check passes. It records
the configuration hash, Git commit and dirty state, test and dependency-audit
results, report hashes, audit-record counts, and unresolved limitations. It never
turns local tests into permission for LIVE trading.

Historical replay expects an hourly CSV with `timestamp,open,high,low,close` columns:

```powershell
py -3 -m refactored_engine.cli replay --config config/replay.yaml --input data/xauusd-hourly.csv --output reports/replay.json
```

Run repeatable robustness checks instead of trusting one backtest:

```powershell
py -3 -m refactored_engine.cli experiment --config config/replay.yaml --kind cost-stress --input data/xauusd-hourly.csv --output reports/cost-stress.json
py -3 -m refactored_engine.cli experiment --config config/replay.yaml --kind sensitivity --parameter breakout_period --values 18,20,22 --input data/xauusd-hourly.csv --output reports/sensitivity.json
py -3 -m refactored_engine.cli experiment --config config/replay.yaml --kind walk-forward --parameter breakout_period --values 18,20,22 --train-bars 500 --test-bars 168 --input data/xauusd-hourly.csv --output reports/walk-forward.json
py -3 -m refactored_engine.cli experiment --config config/replay.yaml --kind validation-lab --input data/xauusd-hourly.csv --output reports/validation-lab.json
py -3 -m refactored_engine.cli experiment --config config/replay.yaml --kind holdout --holdout-bars 168 --holdout-label final-v1 --input data/xauusd-hourly.csv --output reports/final-holdout.json
```

The validation lab is the preferred one-stop report. It reruns the corrected next-open replay under wider costs, train-only parameter selection inputs, delayed and missing data, a declared gap shock, fixed-seed trade-order reshuffling, and market-regime breakdowns. Its verdict can call a result fragile; it deliberately cannot certify an edge or predict profit.

The final-holdout command is intentionally separate. Its first access is stored in
the configured audit database. A second access is refused unless
`--acknowledge-reuse` is supplied, and that rerun is permanently marked as reused.
Do not use a viewed holdout to tune parameters.

When a replay configuration contains verified historical World Monitor evidence,
request an explicit control run with research disabled:

```powershell
py -3 -m refactored_engine.cli replay --config config/replay.yaml --input data/xauusd-hourly.csv --compare-without-research --output reports/research-comparison.json
```

The report counts research reductions, vetoes, and missing-information blocks. It
uses only evidence observed and collected by each decision time and states that
the comparison cannot prove an edge.

Close-based trade suggestions are never filled at the close that created them. They wait for the next bar's open, are sized again from that executable quote, and can be rejected if the market has moved beyond the approved limit. The report itemizes spread, commission, slippage, and swap costs. It also includes a Deflated Sharpe probability that discounts the selected result for disclosed parameter trials and non-normal returns; this statistical check is another rejection tool, not proof of a trading edge.

Overnight financing is configurable per lot, with a configurable UTC rollover
hour and triple-charge weekday. Safe profiles use zero until reviewed broker
history is available; zero is disclosed rather than replaced with a guessed fee.

Start the local safety console only after setting a control token:

```powershell
$env:REFACTORED_ENGINE_CONTROL_TOKEN = "choose-a-long-local-secret"
py -3 -m refactored_engine.cli run --config config/paper.yaml
```

The paper runtime starts stopped. Start it from the authenticated safety console, then send completed hourly bars to `POST /paper/completed-bar`. A feed message has this shape:

```json
{
  "bar_event_id": "xauusd-1h-2026-07-29T12:00:00Z",
  "market_event_id": "xauusd-quote-2026-07-29T12:00:00Z",
  "completed_at_utc": "2026-07-29T12:00:00Z",
  "open": "2300.00",
  "high": "2305.00",
  "low": "2298.00",
  "close": "2302.00",
  "bid": "2301.95",
  "ask": "2302.05",
  "source": "approved-feed",
  "source_sequence": "12345"
}
```

The local control token is required. Duplicate IDs, older timestamps, and non-increasing numeric sequences are recorded and ignored. Runtime state and simulated positions survive application restarts.

The first screen now shows current/missing market and account information,
balance, equity, today's closed and floating result, remaining daily and total
loss room, open positions and cash risk, the latest trade suggestion and safety
decision, World Monitor warnings, and position reconciliation. Confirmed controls
can pause/resume, reconcile, cancel simulator-owned pending orders, close
simulator-owned positions at a current executable quote, stop the runtime, and
activate or manually reset the persistent emergency stop. It never manages an
unowned position.

For read-only MT5 shadow observation, use the dedicated profile. It reads the latest completed H1 bar plus the current quote through the official MT5 Python API, but all fills remain inside the simulator:

```powershell
py -3 -m refactored_engine.cli shadow-run --config config/shadow.yaml --once
```

Remove `--once` to poll continuously. The command requires an MT5 demo terminal, refuses a real account by default, uses an exclusive process lock, applies bounded reconnect delays, blocks old quotes or excessive clock differences, and contains no broker-order call.

The separate execution adapter supports guarded demo-order testing only. `config/demo.yaml` leaves `demo_submission_enabled: false`; validation also requires an expected demo account ID before that switch can be enabled. A second acknowledgement must be supplied through `REFACTORED_ENGINE_ENABLE_MT5_DEMO=I_ACCEPT_DEMO_ORDERS`. Do not enable either control until broker-specific symbol, filling, protection, restart, and emergency-close drills have been reviewed on the chosen demo server. There is no CLI command that turns these controls on, and LIVE intents are rejected by this boundary.

See [the DeepSeek implementation handoff](docs/DEEPSEEK_IMPLEMENTATION_HANDOFF.md) for the verified baseline, invariants, and ordered expansion queue.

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

### Core Modules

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

### World Monitor safety service

The authoritative package connects to World Monitor through its documented,
read-only MCP interface. It discovers the current tools at runtime, validates
every request against the discovered input schema, stores the raw response and
its SHA-256 hash, and only then evaluates reviewed deterministic warning rules.
There is no World Monitor SDK dependency in the new package.

Research remains separate from trading. It may leave risk unchanged, reduce it,
or block a new entry. It cannot create a trade, reverse a direction, choose the
final quantity, or call an execution adapter.

First validate the safe PAPER example and create its local audit database:

```powershell
py -3 -m refactored_engine.cli validate-config --config config/paper-worldmonitor.example.yaml
py -3 -m refactored_engine.cli initialize-db --config config/paper-worldmonitor.example.yaml
```

Keep the user-issued key in the process environment, never in YAML:

```powershell
$env:WORLDMONITOR_API_KEY = "wm_..."
```

Discover and review the provider's current tool schemas before editing the
collection arguments:

```powershell
py -3 -m refactored_engine.cli discover-research --config config/paper-worldmonitor.example.yaml --output reports/worldmonitor-tools.json
```

Run one collection cycle, then run the durable scheduler in a separate terminal:

```powershell
py -3 -m refactored_engine.cli collect-research --config config/paper-worldmonitor.example.yaml --force
py -3 -m refactored_engine.cli collect-research --config config/paper-worldmonitor.example.yaml --watch
```

The scheduler remembers each tool's next collection time and bounded retry delay
across restarts. It records failed requests without inventing evidence. All
required inputs must be fresh before PAPER can open a new position. An existing,
unexpired restrictive warning remains active during a later provider outage.

`config/paper-worldmonitor.example.yaml` deliberately has no warning rules. It
tests availability and freshness but does not guess which provider values should
cut risk. Add a rule only after reviewing captured payloads and documenting its
threshold, reason, multiplier, and policy version. A multiplier must be between
zero and one; overlapping warnings use the smallest value.

Start the safety console in another terminal with the same configuration. Its
World Monitor cards and `GET /research` endpoint show missing inputs, age,
warnings, and the current risk ceiling without exposing raw payloads or request
credentials.

For honest historical evaluation, only use evidence observed and collected at or
before the replay decision time. Present-day World Monitor responses must never
be inserted into an older replay.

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
