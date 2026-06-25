# ARCHITECTURE.md
## Stage 1 — Harness Map & Codebase Survey

> Status: **research / education only.**  
> No live broker accounts. No real money. No API trading keys.  
> All strategies run on historical data and paper simulation.  
> Live market DATA is read-only; API keys come from `.env`, never committed.

---

## 1. Repository layout

```
refactored-engine/
│
├── harness/                 # Core backtesting library (pure Python)
│   ├── __init__.py          # Public re-exports of the full harness surface
│   ├── data.py              # Data loaders: yfinance, synthetic GBM, fallback
│   ├── costs.py             # CostModel (flat bps) + ATRCostModel (vol-scaled)
│   ├── engine.py            # Vectorized Backtest engine + BacktestResult
│   ├── metrics.py           # compute_metrics(): Sharpe, CAGR, MaxDD, …
│   ├── splitter.py          # WalkForwardSplitter (expanding window)
│   ├── gate.py              # 4-gate HonestyGate — the anti-overfit firewall
│   ├── holdout.py           # HoldOut — 70/30 split, one-shot final_eval()
│   ├── significance.py      # permutation_pvalue + bootstrap Sharpe CI
│   ├── leakage.py           # assert_no_lookahead + LeakageError
│   ├── multi_asset.py       # 7-asset robustness sweep
│   ├── real_data.py         # load_ohlcv_csv() — local CSV path
│   └── realistic_data.py    # GARCH simulation + cointegrated pair generator
│
├── bots/                    # Strategy implementations (one file per bot)
│   ├── bot1_trend.py        # SMA crossover (fast/slow MA golden cross)
│   ├── bot2_meanrev.py      # RSI mean-reversion (entry<30, exit>50)
│   ├── bot3_breakout.py     # Donchian breakout + ATR trailing stop
│   ├── bot4_pead.py         # PEAD template (synthetic earnings — not a real edge)
│   ├── bot5_voltarget.py    # Volatility targeting (size ~ target_vol/realized_vol)
│   └── bot6_pairs.py        # Statistical arbitrage (pairs spread z-score)
│
├── tests/                   # Unit / integration tests (pytest)
│   ├── test_atr_costs.py
│   ├── test_gate.py
│   ├── test_holdout.py
│   ├── test_lookahead.py
│   ├── test_multi_asset.py
│   ├── test_real_data.py
│   ├── test_realistic_data.py
│   └── test_significance.py
│
├── data/
│   └── gld_daily.csv        # Offline GLD daily OHLCV (fallback for air-gapped env)
│
├── templates/index.html     # Three.js PWA front-end (all-in-one, ~2300 lines)
├── static/                  # CSS, icons, manifest
├── app.py                   # Flask server — routes + bot registry
├── run_bots.py              # CLI runner (no web server; prints full analysis)
├── research.py              # Hourly RSS news-sentiment refresher (daemon thread)
├── requirements.txt
├── Dockerfile               # Python 3.11-slim, port 7860, gunicorn 1w/4t
└── Procfile
```

---

## 2. Data layer (`harness/data.py`)

| Function | Purpose |
|---|---|
| `load_ohlcv(ticker, start, end)` | yfinance download, `auto_adjust=True`, OHLCV DataFrame |
| `generate_synthetic_ohlcv(n_days, seed, mu, sigma)` | GBM simulation (µ=10%/yr, σ=16%/yr by default) |
| `load_or_generate(ticker, ...)` | Tries live yfinance; falls back to synthetic on failure |

**Gotcha:** pytest is not pre-installed in the container environment. Tests must be run with `pip install pytest` first.

Additional loaders:
- `harness/real_data.py` — `load_ohlcv_csv()` for local CSV
- `harness/realistic_data.py` — `generate_garch_ohlcv()` (vol clustering) + `generate_cointegrated_pair()` for bot6

---

## 3. Cost models (`harness/costs.py`)

### `CostModel` (flat basis-point slippage)
```
cost_t = |Δposition_t| × slippage_bps/10000
```
- `DEFAULT_COST = CostModel(slippage_bps=5.0)` — 5bps one-way (typical retail)
- `ZERO_COST` — frictionless benchmark

### `ATRCostModel` (volatility-scaled)
```
cost_t = |Δposition_t| × k × ATR(14)_t / Close_t
```
- `k=0.02` calibrated so normal-vol (ATR/Close≈0.026) ≈ 5bps flat
- High-vol days (ATR/Close≈0.08) → ~16bps — more honest than flat

Both expose `.transaction_cost_series(positions) → pd.Series`.

Gate 2 doubles the cost model via `_double_cost()` to stress-test edges.

---

## 4. Backtest engine (`harness/engine.py`)

**Anti-look-ahead guarantee:**  
Signal at bar `t` executes at bar `t+1` via a mandatory `signals.shift(1)`.

```python
positions = signals.shift(1).fillna(0.0)
strategy_returns = positions * raw_returns - costs
equity = (1 + strategy_returns).cumprod() * initial_capital
```

Signal convention: `+1` long, `0` flat, `-1` short. Fractional sizes allowed.

`BacktestResult` fields:
| Field | Type | Description |
|---|---|---|
| `equity` | pd.Series | Equity curve from initial_capital |
| `positions` | pd.Series | Post-lag positions (what was actually held) |
| `daily_returns_net` | pd.Series | Returns after costs |
| `cost_series` | pd.Series | Per-bar cost fraction (inspectable for drag) |
| `trades` | pd.DataFrame | Entry date, exit date, position, P&L |
| `metrics` | dict | All computed metrics |

---

## 5. Metrics (`harness/metrics.py`)

`compute_metrics(equity, daily_returns_net, trades)` returns:

| Metric | Notes |
|---|---|
| `total_return` | `(final/initial) - 1` |
| `cagr` | Compound annual growth rate |
| `sharpe` | Annualised Sharpe, risk-free rate = 5% |
| `max_drawdown` | Peak-to-trough (negative fraction) |
| `num_trades` | Entry-exit round trips |
| `win_rate` | Fraction of profitable trades |
| `avg_win_loss_ratio` | Avg winning P&L / avg losing P&L |

---

## 6. Walk-forward splitter (`harness/splitter.py`)

`WalkForwardSplitter(n_splits=5, min_train_frac=0.50)` — expanding-window folds:
- Each fold: train grows from `min_train_frac` of data; test = next slice
- Used in parameter sweeps to avoid in-sample overfitting
- `train_test_split(data, test_frac=0.20)` — simple single split helper

---

## 7. Hold-out guard (`harness/holdout.py`)

```
HoldOut(data, holdout_frac=0.30)
  ├── .dev                  → first 70% — free to use for research
  ├── .log_eval()           → increment counter per (strategy, param) tested
  └── .final_eval(strategy) → run on locked 30%, one-shot, raises RuntimeError on 2nd call
```

**Discipline:** The hold-out slice is never a public attribute. The only path is `final_eval()`. Calling it twice raises `RuntimeError("no peeking twice")`. If `eval_count > 50`, a multiple-comparison warning is printed.

---

## 8. Honesty Gate — 4-gate anti-overfit firewall (`harness/gate.py`)

A result must survive all four gates to be called **"promising"**. Harshest failure label wins.

| Gate | Test | Failure label |
|---|---|---|
| **1 — Benchmark** | Net-of-cost CAGR **and** Sharpe both beat buy-and-hold | noise |
| **2 — Cost honesty** | Strategy still beats BAH after 2× cost shock | cost-fragile |
| **3 — Overfit** | ≥50% of param sweep configs beat BAH; best Sharpe > expected-max-under-luck (Bailey & Lopez de Prado deflated Sharpe) | noise |
| **4 — Sample adequacy** | ≥30 trades, ≥2 years data, ≥2 market regimes (bull + bear) | insufficient-sample |

Verdict priority (harshest wins):
```
insufficient-sample > cost-fragile > noise > promising
```

Gate 3 uses the Bailey–Lopez de Prado expected maximum Sharpe formula:
```
E[max SR] = √V × ((1-γ)·Φ⁻¹(1-1/N) + γ·Φ⁻¹(1-1/Ne))
```

---

## 9. Significance testing (`harness/significance.py`)

| Function | Method |
|---|---|
| `permutation_pvalue(positions, market_returns, n_iter=1000)` | Shuffles POSITIONS (not returns) — preserves return autocorrelation |
| `bootstrap_sharpe_ci(daily_returns, n_iter=1000)` | Resample with replacement, return (lo, hi) 95% CI |

**Important:** Position permutation (not return permutation) is the correct null — it measures whether the *timing* of the strategy adds value, not just whether the return series has a positive mean.

---

## 10. Leakage checker (`harness/leakage.py`)

`assert_no_lookahead(strategy_fn, data, label)`:
1. Runs strategy on full dataset → `sig_full`
2. Runs strategy on `data.iloc[:mid]` → `sig_trunc`
3. Compares first `mid` bars; raises `LeakageError` if any differ by >1e-9

`audit_normalization(data)` — checks for accidental future-normalisation (e.g. using global `data.max()` in a z-score that future bars would change).

---

## 11. Multi-asset robustness (`harness/multi_asset.py`)

7 synthetic GBM assets named after real tickers: SPY, QQQ, TLT, GLD, XLF, XLE, XLV.

`run_multi_asset(strategy_fn, cost_model, assets)` → DataFrame with Sharpe, CAGR, Beats_BAH per asset.

`flag_single_asset_edge(results)` — warns if a strategy beats BAH on fewer than 4/7 assets (single-asset fluke risk).

---

## 12. Bot strategies

| Bot | File | Algorithm | Parameters | Notes |
|---|---|---|---|---|
| **Bot 1** | `bot1_trend.py` | SMA crossover | fast=50, slow=200 | Long-only; sweep over FAST=[30-70], SLOW=[150-250] |
| **Bot 2** | `bot2_meanrev.py` | RSI(14) mean-reversion | entry<30, exit>50 | Long-only; entry on oversold, exit on neutral |
| **Bot 3** | `bot3_breakout.py` | Donchian(20) + ATR trailing stop | lookback=20, stop_atr_mult=2.0 | Enter on 20-day high break |
| **Bot 4** | `bot4_pead.py` | Post-Earnings Announcement Drift | hold_days=5, threshold=5% | Template only — synthetic earnings, not a real edge |
| **Bot 5** | `bot5_voltarget.py` | Volatility targeting | target_vol=10%, window=20 | `size = min(1.0, target_vol/realized_vol)` |
| **Bot 6** | `bot6_pairs.py` | Stat arb pairs spread z-score | window=60, entry_z=2.0 | Requires cointegrated pair; uses its own data generator |

Each bot exposes:
- `signal(data, **params) → pd.Series` — the strategy function
- `sweep(data) → pd.DataFrame` — parameter sensitivity grid with Sharpe column

---

## 13. Flask web server (`app.py`)

**Deployment:** Docker, Python 3.11-slim, gunicorn `--workers 1 --threads 4`, port 7860.

### Routes

| Route | Method | Description |
|---|---|---|
| `/` | GET | Renders Three.js PWA (`templates/index.html`) |
| `/api/quotes` | GET | Live quotes: GLD, SPY, BTC-USD, XRP-USD, VIX. Cached 5 min. |
| `/api/research` | GET | RSS news-sentiment "gold bias". Refreshed hourly. Research only. |
| `/api/scout_backtest` | POST | VIX-proxy fear-tilt hypothesis test on GLD. Returns equity curves + metrics. |
| `/api/bots` | GET | Bot registry: id, name, description, thesis. |
| `/api/run/<bot_id>` | POST | Run backtest for one bot. Body: `{"source": "gld|gld_live|garch|synthetic"}`. Returns metrics, verdict, gates, equity. |

### Data sources (via `/api/run`)

| Source key | Data |
|---|---|
| `gld` | Local CSV (`data/gld_daily.csv`) |
| `gld_live` | yfinance 10-year GLD download (cached 1h) |
| `garch` | GARCH(1,1) synthetic simulation |
| `synthetic` | GBM simulation (seed=42, 10 years) |

---

## 14. Anti-bias scaffolding — hard constraints

These must **never** be weakened:

1. **1-bar shift** — `signals.shift(1)` in `engine.py:160`. The anti-look-ahead backstop.
2. **HoldOut one-shot** — `RuntimeError` on second `final_eval()` call. Never bypass.
3. **Honesty Gate** — all four gates run before any result is called "promising".
4. **Position permutation** (not return permutation) in significance tests.
5. **LeakageError** raised and caught before any backtest is reported.
6. **NO live order execution** — paper/simulated only. The path to live is built but remains a deliberate manual switch.
7. **Secrets from `.env`** — `.env` in `.gitignore`, never hardcoded or committed.

---

## 15. Available project skills (slash commands)

| Skill | Purpose |
|---|---|
| Harness validation | `python run_bots.py` — full CLI analysis: leakage check, backtest, significance, sweep, multi-asset, gate |
| Flask dev server | `python app.py` — local server on port 5000 |
| Docker build | Build and run the container for HuggingFace Spaces |

Tests (`tests/`) require `pip install pytest` first — not pre-installed in the container.

---

## 16. Identified gaps (inputs to Stages 2–19)

| Gap | Stage that addresses it |
|---|---|
| No per-strategy JSON status feed | Stage 2 — status bridge |
| No live/demo data adapter | Stage 3 — DataFeed abstraction |
| Three.js UI tightly coupled to app logic | Stage 4 — design overhaul |
| Characters have no belly-screen P&L display | Stages 6–7 — character + belly screen |
| No paper executor with realistic fill simulation | Stage 13 |
| No position-level risk limits or kill switch | Stage 14 |
| No walk-forward OOS vs BAH visualisation in UI | Stage 15 |
| No LIVE_READINESS gated checklist | Stage 17 |
| Bot 4 (PEAD) is a non-functional template | Stage 16 — strategy iteration |
| Bot 6 (Pairs) `fn: null` in BOTS registry — crashes if called directly | Stage 2 / Stage 16 |

---

*Written by Stage 1 of the 19-stage system overhaul.*  
*All reading complete. Commit this file, then proceed to Stage 2.*
