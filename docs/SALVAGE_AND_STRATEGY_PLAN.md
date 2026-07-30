# Salvage and Strategy Plan

Audience: DeepSeek, implementing against `refactored_engine/` on top of commit
`183aa76`. Written after a file-level inventory of all five unmerged `claude/*`
branches and a read of the current engine.

## Read this first: two honest limits

1. **Nothing on the old branches was lost.** All five branches are intact on
   GitHub, and the old bot-lab files (`bot_strategies.py`, `backtest_harness.py`,
   `master_backtest.py`, `dashboard.html`, …) are still at the repo root on
   `main`. The new engine was written alongside them, not over them. What is
   true is that none of the branch work was ever *merged*, so none of it is
   reachable from the engine.

2. **No strategy in this document is claimed to work.** The session that
   produced this plan had no market-data access (the network policy returns 403
   for Yahoo, Stooq and every financial host), so no backtest was run. Every
   statement about which archetype wins in which regime is `[Speculation]`
   until it is run on real XAUUSD history. The deliverable here is the
   capability and the experimental design, not a result.

---

## Part 1 — What is already fixed (do not redo)

Landed in `183aa76`:

- **Strategies are pluggable.** `refactored_engine/strategies/base.py` defines
  `StrategyProtocol` and a `strategy_id` registry. `HistoricalReplayEngine` and
  every function in `backtest/experiments.py` take a `strategy_factory`.
  Previously `historical_replay.py` hardcoded `CautiousGoldStrategy`, so the
  entire validation lab could only vary parameters of one archetype.
- **Strategies declare their own warmup** via `required_hourly_bars`, replacing
  the engine's hardcoded `trend_ema_period * 4` assumption.
- **The iron rule is tested.** `tests/replay/test_harness_validation.py` proves
  a position held from the first bar to the last tracks the instrument exactly
  (doubling the price move exactly doubles the result), that costs strictly
  reduce a result, and that metrics stay internally coherent. This did not exist
  before and is the check every other result depends on.
- **Benchmark comparison is risk-adjusted.** `metrics.py` now reports
  `benchmark_sharpe`, `benchmark_maximum_drawdown_pct` and
  `beats_benchmark_risk_adjusted`, and `fragility_verdict` flags a result that
  fails to beat buy-and-hold risk-adjusted. Raw return was never a fair test:
  this strategy is flat most of the time while buy-and-hold is fully exposed, so
  on raw return it loses to any rising market regardless of skill.
- **A second archetype exists.** `MeanReversionGoldStrategy` is the deliberate
  structural opposite of the breakout strategy, with its failure mode
  (sustained trends) documented rather than filtered away.
- **Rule coverage is reportable.** `research/rule_coverage.py` reports which
  warning rules actually resolve against an observed payload. A rule whose
  dotted path never matches is a risk control that can never fire.

Known gap in the benchmark: the comparison series is a gross price path and
excludes the overnight financing a real held CFD would pay. That flatters
buy-and-hold, which makes it the conservative direction, but it should be
stated wherever the number is displayed.

---

## Part 2 — Salvage from the unmerged branches

Branch shorthand: `harness` = `claude/trading-backtest-harness-38lek2`,
`bot6` = `claude/bot6-backtest-diagnosis-s17xv6`,
`osint` = `claude/refractor-world-monitor-osint-gziz9r`.

`bot6` forked *from* `harness`, so the nine honest-backtest test files are
byte-identical across both. There is only one copy to salvage.

### Tier 1 — port these, ranked by value

1. **Realistic data generators.** `harness:harness/realistic_data.py` plus
   `tests/test_realistic_data.py`. GARCH(1,1) with Student-t innovations,
   a 2-state Markov regime generator, and a cointegrated pair — each with tests
   asserting the generated data actually has the property claimed (volatility
   clustering via lag-1 autocorrelation of squared returns, excess kurtosis,
   bounded spread variance, non-stationary legs, mean-reverting spread). The
   engine currently has no equivalent: `grep` finds zero occurrences of
   `garch` or `cointegrat` anywhere under `refactored_engine/` or `tests/`. Our
   replay fixtures are well-behaved synthetic bars, which is the weakest
   possible test of an anti-bias control. Port the generators, then use them as
   fixtures for the existing stress tests.

2. **Look-ahead detection.** `harness:harness/leakage.py:assert_no_lookahead`
   plus `tests/test_lookahead.py`. The invariant is a truncate-and-compare: run
   the strategy on full data and on `data[:-n]`, and require the overlapping
   signals to be bit-identical. Two clean fixtures must pass, two leaky ones
   must raise. Adapt it to our `propose()` interface: replay a bar range twice
   with the tail truncated and compare proposals.
   **Do not port `audit_normalization`** — its verdict
   (`abs(full_std - 1.0) < 0.05`) does not match its own docstring and will
   false-positive on any unit-variance series. Its own test gave up asserting
   the result.

3. **A-priori thresholds enforced structurally.** `bot6:harness/regime.py`
   ships its `regime()` function as `raise NotImplementedError`, and
   `run_ablation.py` probes it and exits before touching data. The docstring:
   *"Fill it in from first principles (mechanism) before running. Do NOT tune
   the thresholds by looking at backtest output."* This is the single best idea
   on any branch and has no analogue here. Adopt the pattern wherever a
   threshold must be set before seeing results.

4. **Twin-control ablation.** `bot6:run_ablation.py` asks "does gating strategy
   A on a regime filter beat A's own ungated twin B?" rather than comparing to
   buy-and-hold, which correctly isolates the filter's marginal contribution.
   The engine has `parameter_sensitivity_grid` and `regime_report` but no
   A-vs-twin comparison.
   **Rewrite its statistics before trusting them** — see Part 4.

5. **Significance testing against a random-timing null.**
   `harness:harness/significance.py` plus its tests. The methodological point,
   quoted from the source: shuffling *returns* preserves mean and standard
   deviation so the Sharpe is identical for every permutation — a degenerate
   test; shuffling *positions* while holding market returns fixed tests the
   actual question. Plus a bootstrap Sharpe confidence interval whose best test
   asserts the interval narrows with more data. `grep` finds zero
   `permutation|bootstrap` here. This complements the existing Deflated Sharpe
   rather than duplicating it: DSR corrects for selection across many trials,
   this tests one strategy against a random-timing null.

6. **Sample-adequacy precondition.** `harness:harness/gate.py:231` —
   `gate4_pass = n_trades >= 30 and years >= 2.0 and n_regimes >= 2`, where
   `_count_regimes` requires both a sustained-positive and a sustained-negative
   stretch. Our `fragility_verdict` checks `trade_count < 30` but has no
   duration or regime-coverage requirement, so a six-month result can currently
   earn a verdict. Fold the missing two conditions in.

7. **Vol-conditional slippage.** `harness:harness/costs.py:87` `ATRCostModel`.
   Our `cost_stress` scales a flat spread; real slippage widens with
   volatility. The source's own calibration note is worth preserving: at
   k=0.02 the cost is ≈5bps per trade, rising to ≈16bps on high-vol days,
   which a flat model misses entirely.

8. **The schema probe.** `osint:engine/osint/archive.py:271-354`. Calls
   candidate tools, tallies every key across returned records, and reports
   which field roles resolved and which did not. This matters directly for the
   policy-approval workflow: a human is asked to review deterministic rules
   written against a payload nobody has enumerated. `rule_coverage.py` (landed)
   is half the answer — it checks rules against an observed payload. The probe
   is the other half: it *produces* the observed payload inventory. Note the
   branch's own `docs/OSINT.md` records that the 5-corroboration-origins field
   its whole corroboration gate depends on was **never observed against a live
   response** — the probe is what resolves that.

9. **DST-correct session windows.** `osint:engine/osint/gates.py:34-106`
   `SessionWindow` pins a named timezone and models wrapping windows, so
   Sunday-22:00→Friday-22:00 is expressible. Our session filter is a bare UTC
   hour compare (`cautious_gold.py`, and the same pattern copied into
   `mean_reversion.py`), which is exactly the DST-drifting construct
   `SessionWindow` was written to replace. Comes with a passing DST test.

10. **Timestamp provenance.** `osint:engine/osint/archive.py:429-472` reports
    *which* provider key supplied each timestamp, and `use_capture_time=True`
    deliberately overrides provider timestamps with local observation time —
    a change that can only ever move entries later. We trust
    `payload["cached_at"] or payload["observed_at"]` and merely flag
    `freshness_missing` when absent. `collected_at_utc` is already the same
    trustworthy lower bound; what is missing is the reporting and the switch.

11. **`Decision.QUEUE`.** Out-of-session signals are currently discarded
    (`propose()` returns `None`). The branch queues them with a `release_at`
    and enters at the first bar at or after release, with an honest backtest of
    that behaviour. This is a real behaviour change, so gate it behind config.

12. **Three UI rules** from the `bot6:ad5b845` audit-fix commit, applicable to
    our FastAPI console: a null metric must not render green (`(m.cagr||0)>=0`
    coerced unknown to a positive result — use an explicit null check and render
    grey); a skipped gate must display as `SKIP`, distinct from pass/fail; and
    the data window (start, end, bar count) must always appear beside a Sharpe
    so a ratio is never shown without its sample size.

13. **The stationarity lesson** from `harness:5a6e099`, as a written rule for
    any future learned signal: a raw price-level feature goes out of
    distribution as price drifts, and a tree model cannot extrapolate — it
    stops predicting without erroring. The fix replaced `SMA20` with
    `close / rolling_mean(20) - 1`. Two rules follow: features must be
    scale-free, and the feature definition must be edited in training and
    inference simultaneously.

### Tier 2 — flagged so it is not discarded silently

`harness` carries an **insider + FinBERT sentiment pipeline** (~1350 lines:
`master_pipeline.py`, `integrations/openinsider.py`,
`integrations/social_sentiment.py`, `integrations/alpaca_paper.py`) and
`tsla-insider-sentiment-backtest-cqe194` carries a standalone hardened version
(~750 lines with tests). This is entirely absent from the engine and is
US-equity work, not XAUUSD — a different product, not a component of this one.
Decide deliberately whether it becomes a separate project; do not let it be
deleted with the branch.

### Do not port — the engine is already stronger

- `harness:harness/holdout.py` — its single-use guard is an in-memory flag that
  resets on process start. Ours (`backtest/holdout.py:claim_holdout_access`)
  persists a hash into a `holdout_access` table, counts accesses and requires
  `--acknowledge-reuse` to record a contaminated rerun.
- `harness:risk/manager.py` — ours (`risk/` plus `execution/live_lock.py`) is
  more thorough. One detail worth copying: its drawdown breaker *latches* and
  requires an explicit operator reset rather than auto-clearing on recovery.
  Confirm ours does the same.
- `harness:harness/splitter.py` — superseded by `experiments.py:walk_forward`.
- `gate.py` Gate 3's `expected_max_sharpe` — only the E[max] term; ours
  (`backtest/statistics.py`) is the full Deflated Sharpe with skew and kurtosis
  corrections.
- `osint:engine/{harness,metrics,data,report}.py` — float/pandas against our
  Decimal + strict-pydantic + append-only DB, and duplicates walk-forward,
  Monte Carlo, cost stress, sensitivity and DSR.
- `templates/index.html` + the Flask `app.py` dashboard — duplicates our
  FastAPI safety console.
- `backtest_engine/` and `local_harness.py` — duplicate the engine, add a
  `backtesting.py` dependency, and carry a bot-numbering scheme that
  *conflicts* with the other family on the same branch (`bot4` is PEAD in one
  and pairs in the other).

### No salvage value

- `static/agent-room.html` (1045 lines) — an isometric canvas diorama with a
  literal `MOCK DATA` badge in the DOM and no `fetch(` anywhere in the file.
  The verdicts it renders are string literals. Visual concept only.
- `static/agent-roles.js` — an inert schema; nothing reads the graph. Keep its
  `STATUS_SCHEMA` as documentation for the console payload.
- `agents/*` — `BaseAgent` with `observe/think/act/learn` over the same six
  rule-based bots. `think()` is if/else on indicators. No model, no planning,
  no inter-agent messaging; `/api/agent_cycle` explicitly reads cached state
  and does not re-run. Accurately: agent-shaped observability, not agency.
- `static/news-sentiment-engine.js` — a hand-typed 2024 event catalog in
  client-side JS. Keep the *pattern* (frozen fixture, explicit zero-confidence
  default when no event matches), not the data.
- `static/bot_lab.html` — a real Plotly client against a real backend, but for
  the engine being replaced. Its wart is worth remembering: the parameter
  sliders are decorative and the UI admits it. A lab that looks tunable and is
  not is worse than one with no sliders.

---

## Part 3 — Strategy research design

### What the system currently is

`cautious_gold_v1` is an H1 breakout **conjoined with** an H4 EMA trend filter,
plus an ATR volatility band, a mandatory ATR stop, a fixed 2R target and a
session restriction. Structurally that is archetype 3 gated by archetype 1. It
is biased toward trending-volatile regimes and will bleed in chop.

Two structural consequences, derivable from the code rather than from any
backtest:

- **Sample size will be small.** Max 2 trades per risk day, one position at a
  time, a 10-hour session window, and a proposal that expires in an hour.
  Getting to 30 closed trades — the minimum `fragility_verdict` accepts — needs
  a long history. Plan the data accordingly.
- **The 1.5×ATR stop against a 2R target needs a win rate above ~33% to break
  even before costs.** Spread, slippage and swap all push that threshold up.

### Why gold changes the archetype ranking

Gold is not a productive asset: no earnings, no dividend, and long multi-decade
stretches of flat real return. Two things follow.

- The "beat buy-and-hold" bar behaves differently than for equities, because
  buy-and-hold gold has no structural upward drift to inherit. `[Inference]`
- Gold's moves are heavily event-driven — rates, dollar, central-bank demand,
  crisis flows. That makes the World Monitor / OSINT work a *better* fit here
  than it would be for an equity-momentum system. `[Inference]` This is the
  strongest argument for porting the schema probe and finishing the research
  path rather than shelving it.

Also note what World Monitor currently *cannot* do: research can only ever damp
exposure. `maximum_risk_multiplier` is bounded `[0, 1]`, the warning gate takes
a `min`, and a `direction` field exists on the rule but is only echoed to the
API — it never opens a position. That is a defensible safety choice, but it
means the research path is a brake, not an engine. Decide explicitly whether
that stays true before building more of it.

### The experiment, in order

Run these on real XAUUSD H1 history via `load_hourly_csv`. No network is needed
— the loader takes a CSV with `timestamp,open,high,low,close`.

1. **Validate the harness on the real data.** Run the always-long validation
   against the actual CSV, not synthetic bars. If the held-position identity
   fails on real data (gaps, weekend breaks, duplicate stamps), fix that before
   reading any strategy number.
2. **Establish the benchmark honestly.** Record buy-and-hold Sharpe, max
   drawdown and return over the exact evaluation window, and separately
   estimate what continuous overnight financing would have cost a held CFD, so
   the gross-benchmark caveat is quantified rather than noted.
3. **Run the two existing archetypes over the same bars** —
   `cautious_gold_v1` and `mean_reversion_gold_v1`, identical costs, identical
   window. The useful output is not which won but the `regime_report`: they
   should win in *different* regimes. **If both look profitable over the same
   bars, suspect the harness before believing either.**
4. **Only then add archetypes**, in this order and for these reasons:
   - **Volatility-targeted allocation** next, not third. It is the humble one:
     it makes no directional claim, and the engine already does something
     adjacent (ATR-based stops mean size already scales inversely with vol), so
     it is cheap and it sets a floor that directional strategies must beat.
   - **Pure trend-following** (breakout removed) to separate which half of
     `cautious_gold_v1`'s conjunction is doing the work. This is an ablation,
     and it is the highest-information single experiment available: if the trend
     filter alone matches the conjunction, the breakout adds nothing.
   - **Pairs / stat-arb is structurally blocked.** The data loader and the
     `instrument` config are single-instrument. Gold has real candidates
     (silver ratio, miners, AUD/USD), but multi-asset ingestion must be built
     first. Do not start here despite it being interesting.
   - **ML signal last and most sceptically**, with the train-versus-test gap
     reported as the headline result rather than the return. Carry the
     stationarity lesson from Tier 1 item 13 in from the start.
5. **Apply the multiple-testing correction across the whole campaign.** Every
   archetype and every parameter sweep is a trial. `deflated_sharpe_diagnostic`
   takes a trial count — it must reflect the *total* number of configurations
   examined, not the number in the final run. Keep a running count in a file
   from the first experiment.

### The accountability table

Every archetype must answer, with numbers, before it is discussed as a
candidate:

| Question | Where the number comes from |
|---|---|
| Which regime loses money, and how often has it occurred? | `regime_report` |
| Worst peak-to-trough drawdown — would a person hold through it? | `maximum_drawdown_pct` |
| How many trades does the result rest on? | `trade_count`, and Tier 1 item 6 |
| How sensitive to parameters? | `parameter_sensitivity`, `..._grid` |
| Beats buy-and-hold after costs, risk-adjusted? | `beats_benchmark_risk_adjusted` |
| Distinguishable from random timing? | Tier 1 item 5 |
| Survives the trial count? | `deflated_sharpe_diagnostic` |

---

## Part 4 — Defects found in the branch code

Fix these before porting, or the ported numbers will be wrong. Each was
verified by reading the source.

- **`osint:engine/osint/pipeline.py`** — `max_open_signals` is dead. The gate
  reads `AgentState.open_signals`, which is never incremented or decremented
  anywhere on the branch. The concurrent-position cap can never fire.
- **`osint:engine/osint/worldmonitor.py:105-125`** — `_normalise_severity`
  picks its divisor from each value's magnitude, so on one 0-100 feed a raw `8`
  and a raw `80` both become `0.8`. This feeds confidence at 50% weight. If you
  port the scoring, the scale must be configured, not inferred.
- **`osint:engine/osint/worldmonitor.py:262`** — the poller evicts its
  seen-set by slicing an *unordered* `set`, so which IDs survive is arbitrary
  and recently-seen events can re-fire.
- **`osint:engine/osint/archive.py:92`** — `Corpus.append` re-reads the whole
  JSONL on every append (quadratic), and its `fields: FieldMap` parameter is
  accepted and never used.
- **`bot6:run_ablation.py`** — three statistical problems:
  - Warm-up silently kills ~37% of every fold. Each fold's test slice (~543
    bars) is handed to a strategy computing a 200-bar rolling mean, so the
    first 199 bars are forced flat. Both arms suffer equally so the delta
    stays comparable, but the printed absolute Sharpes are not the strategy's.
  - The "luck bar" is dimensionally wrong: it scales by the standard deviation
    of a *single* fold's Sharpe and compares it against the *mean* of five.
    And `n_trials=2` counts configs, not the threshold combinations a human
    considered while writing `regime()` — which is the count that matters.
  - No significance test on the delta at all. Five paired observations are
    available; only their mean is printed, and the reader is invited to eyeball
    `Δ > 0`.
  - Also: `train` is unpacked per fold and never used — nothing is fitted, so
    the "walk-forward" splitter is functioning as a plain 5-way partition.
- **`harness:harness/gate.py:200`** — `gate2_pass` compares the 2×-cost
  strategy against the 1×-cost benchmark.
- **Two vacuous tests** — `test_gate2_cost_fragile` asserts only
  `sharpe_drop >= 0` (a monotonicity tautology, not a cost-fragility test), and
  `test_split_sizes` asserts `len(dev) + (500 - expected_dev) == 500`, which is
  arithmetically always true.
- **`osint` client signature mismatch** — the branch calls
  `client.call_tool(tool, dict(arguments))` positionally; ours is
  `call_tool(self, name, **arguments)`. Every ported call site needs a shim.

Governance requirement for anything ported from `osint`: its `GateConfig` is
plain dataclass defaults with no hash, reviewer or expiry. Anything ported must
come under `ResearchPolicyApprovalConfig` and `PolicyApprovalVerifier` or it is
a regression in governance.

---

## Part 5 — Suggested order of work

Each step is independently verifiable and leaves the suite green.

1. Port the realistic data generators (Tier 1 item 1) and re-run the existing
   stress tests against GARCH and regime-switching fixtures instead of
   well-behaved bars. Expect some current tests to get harder to pass — that is
   the point.
2. Port `assert_no_lookahead` (item 2), adapted to `propose()`. Wire it as the
   first check in any strategy comparison, and make it bail before printing a
   Sharpe, following `run_bots.py`'s ordering: a leaky strategy should never
   produce a number anyone can be tempted by.
3. Add the sample-adequacy conditions to `fragility_verdict` (item 6).
4. Port the permutation and bootstrap tests (item 5).
5. Port `ATRCostModel` (item 7) alongside the existing flat cost stress.
6. Port `SessionWindow` (item 9) and replace the bare UTC hour compare in both
   strategies.
7. Port the schema probe (item 8) and connect it to `rule_coverage_report`, so
   a reviewer sees both the observed payload inventory and which rules resolve
   against it before signing an approval.
8. Then, and only then, run the Part 3 experiment.

The one thing that must not happen: adding archetypes 4, 5 and 6 before steps
1–4 exist. More strategies against a harness that cannot detect look-ahead or
distinguish a result from random timing produces more confident nonsense, not
more knowledge.
