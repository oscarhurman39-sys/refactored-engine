# Refactored Engine — evidence-based DeepSeek handoff

This document is the authoritative implementation handoff. Read the code and run the tests before changing anything. Do not substitute generated scaffolding for working behavior.

## Product boundary

Refactored Engine is a cautious XAUUSD research, replay, and paper-trading framework. Strategies create trade proposals only. World Monitor supplies timestamped evidence that can preserve, reduce, or veto risk. The locked risk controller alone calculates quantity. Execution receives an order intent only after that decision has been persisted.

Real-money submission is not certified and remains unavailable. The MT5 adapter now contains a demo-only submission boundary, but the example configuration leaves it disabled. Enabling demo orders requires a matching expected account ID, an explicit configuration switch, and the exact `REFACTORED_ENGINE_ENABLE_MT5_DEMO=I_ACCEPT_DEMO_ORDERS` environment acknowledgement. Fake-terminal tests prove the generic safety behavior; broker-specific certification on an explicitly selected demo server is still required.

## Current verified baseline

The local committed base matches GitHub `main` at `55cd2b4`. Existing uncommitted user work remains in place. The new implementation is additive under `refactored_engine/` and `config/`.

Run:

```powershell
py -3 -m pip install -e ".[test]"
py -3 -m pytest -q
py -3 -m refactored_engine.cli validate-config --config config/paper.yaml
py -3 -m refactored_engine.cli initialize-db --config config/replay.yaml
```

The verified baseline at this handoff is 121 passing tests. Re-run rather than trusting this number. The only warning is the existing Starlette/httpx test-client deprecation; it does not affect runtime behavior.

## Implemented and covered by tests

- Four explicit modes: RESEARCH, REPLAY, PAPER, and LIVE.
- Strict Pydantic configuration that rejects unknown keys and unsafe position-expansion settings.
- Immutable Decimal-based contracts for market observations, proposals, evidence, warnings, accounts, risk decisions, order intents, and broker events.
- SQLite audit records that are insert-only through the application API and idempotent by record ID.
- An explicit append-only schema-migration ledger with idempotent, serialized SQLite startup migration under concurrent local processes.
- Persistent emergency-stop state with exact manual-reset confirmation.
- Persistent Prague-time risk days, trade counts, loss streaks, peaks, and daylight-saving behavior.
- A separate all-time equity high-water mark that survives risk-day changes and restarts, so the total-drawdown stop cannot quietly reset at midnight.
- Quantity calculation based on equity, stop distance, tick economics, open risk, and research reduction; quantity always rounds down.
- Fail-closed checks for old data, database failure, broker uncertainty, position mismatch, loss limits, trade limits, cooldowns, excessive spread, invalid stops, existing positions, research failure, and LIVE lock failure.
- World Monitor runtime tool discovery, full discovered-schema request validation, raw-response storage, SHA-256 hashing, provider freshness handling, bounded retries/backoff, evidence linkage, and old/missing-evidence blocking.
- A restart-safe World Monitor scheduler with per-tool cadence, immutable tool catalogs, sanitized request-failure records, deterministic warning rules, and point-in-time snapshots that prevent current evidence leaking into older replay decisions.
- A fail-closed reviewed-policy binding for demo submissions: configuration refuses `demo_submission_enabled` with research unless a human-supplied approval carries the exact rules hash; the runtime additionally requires the approval to be unexpired and to match the last discovered tool-catalog hash before research can enable entries. Fresh data alone never counts as an approved risk policy, and no approval is ever generated automatically. `discover-research` prints both hashes for the human review artifact.
- A discovery-only command, a seven-category example collection plan, and a PAPER example that requires every configured tool to be fresh while leaving content-based warning thresholds deliberately unguessed.
- `cautious_gold_v1`: completed one-hour breakout, completed four-hour EMA trend filter, ATR filter, mandatory ATR stop, fixed target, session restriction, and no strategy-side quantity.
- Chronological historical replay with completed-bar aggregation, bid/ask spread, slippage, commission, conservative gap/stop handling, persistent daily state, audit records, and reproducible metrics.
- Close-derived signals execute only from the next bar's open; executable quotes are used for sizing, stale signals may be rejected after a gap, and same-bar exit/re-entry is forbidden.
- Entry and exit spread, slippage, commission, and swap are reported separately; trade IDs and result records are deterministic for identical inputs.
- Configurable per-lot overnight financing, rollover hour, and triple-charge weekday in PAPER and replay. The safe default remains an explicit zero until broker history is reviewed.
- Versioned replay manifests with input, configuration, manifest, and Git-commit hashes plus deterministic evaluation boundaries.
- Cost/spread/slippage stress runs, one- and two-dimensional parameter sensitivity, train-only walk-forward selection, delayed/missing-data scenarios, explicit gap shocks, fixed-seed trade-order Monte Carlo, and market-regime/session tables.
- A one-command validation laboratory with a deliberately one-way verdict: it may label evidence fragile but cannot certify an edge.
- A separately recorded final-holdout access gate that refuses silent reuse, plus an explicit World Monitor versus no-research replay comparison and reduction/veto/unavailable counts.
- Probabilistic and Deflated Sharpe diagnostics that disclose trial count, skewness, kurtosis, sample length, assumptions, and a probability bounded to zero through one. The implementation follows [Bailey and Lopez de Prado (2014)](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).
- Idempotent simulator submission and configurable partial fills.
- Optional MT5 demo connection, symbol metadata, account verification, and off-by-default submission boundary.
- Persisted-intent proof, deterministic client comments, `order_check`, single-send idempotency, partial-fill recording, and stale-price rejection for demo entries.
- Broker-state reconciliation after a send, restart recovery without resubmission, attached stop/target confirmation, and one audited emergency-close attempt when protection is missing.
- System-owned pending-order cancellation and stop tightening; unowned orders are ignored and stop widening is rejected.
- Account/strategy/policy/commit/expiry-bound LIVE manifest verification plus environment, confirmation, health, reconciliation, database, and emergency-stop gates.
- Local FastAPI safety console with health, research age/warnings/risk ceiling, audit, pause, resume, and emergency-stop controls protected by an environment-sourced token. Missing required intelligence now changes both the displayed state and new-entry permission to BLOCKED.
- Read-only broker-event ancestry from fill/error back to persisted intent, safety decision, proposal, account record, market/bar inputs, warnings, evidence hashes, and strategy/policy versions; raw evidence locations and request arguments are omitted from this view.
- Restart-safe PAPER simulator runtime with authenticated completed-bar ingestion, duplicate/out-of-order protection, persistent cursor/history/balance/commissions, simulator-owned positions, protective exits, and shutdown reconciliation.
- PAPER ingestion compares provider receipt time with an injected system clock; data that is old, provider-marked stale, or implausibly ahead is rejected before it can become a decision input.
- Plain-language account and safety status for balance, equity, closed/floating result, daily and total loss room, open cash risk, positions, data age, latest proposal/decision, versions, connection state, and reconciliation.
- Confirmed local controls for pause/resume, position reconciliation, simulator-owned pending-order cancellation, fresh-quote closure of simulator-owned positions, emergency activation, and reviewed manual reset.
- Structured JSON logging with nested secret redaction.
- Read-only MT5 shadow feed that requests the last completed H1 candle (never the forming candle), uses the current quote, requires a demo account by default, and exposes no order operation.
- Exclusive Windows-safe process locking, bounded exponential reconnects, and stale-quote/clock-difference blocking around the shadow feed.
- SQLite write-ahead logging, bounded lock waiting, and concurrent idempotent append handling for the separate collector and safety-console processes.
- Windows/Linux CI for the complete safety suite, a no-network credential-literal scanner, and a project-scoped PyPA dependency audit.
- An isolated no-broker emergency-stop rehearsal plus a release-evidence bundle that hashes inputs/results, records audit counts and limitations, keeps LIVE labeled locked, and can only report `REVIEW_REQUIRED` after local checks pass.
- Working configuration, database, replay, research discovery/scheduling, reconciliation, audit-export, emergency-stop, and console commands.

## Architecture that must not be weakened

```text
completed market data
  -> cautious_gold_v1 proposal (no quantity)
  -> validated World Monitor evidence/warnings (multiplier never above 1)
  -> locked RiskController decision
  -> persisted OrderIntent
  -> ExecutionAdapter
  -> persisted BrokerOrderEvent
```

Forbidden shortcuts:

- Strategy or AI calling an execution adapter.
- Research creating or reversing exposure.
- Warning records without linked raw evidence.
- Retrying an uncertain broker submission before reconciliation.
- Resetting loss counters at process startup.
- Reading credentials from YAML.
- Generating a LIVE manifest automatically.
- Enabling MT5 live order submission because replay or demo performance looks profitable.

## Next implementation queue

Work in this order. After each item, run targeted tests and the complete suite.

### 1. Broker-certified demo execution

The generic boundary and fake-terminal safety suite now exist. The remaining work in this section is selected-broker certification and continuous runtime wiring, not permission to use a real account.

- Capture the selected demo broker's exact XAUUSD symbol, stops level, freeze level, trade mode, and accepted filling policy as reviewed fixtures.
- Run the implemented metadata conversion and attached-protection sequence against that server without relaxing checks.
- Verify the implemented timeout/transport uncertainty behavior and restart recovery using terminal logs and an open demo position.
- Verify the implemented emergency close on missing protection, including the broker's close retcodes and post-close position query.
- Wire the adapter into a supervised PAPER runtime with startup, timed, after-error, and shutdown reconciliation.
- Add restart recovery evidence for a selected-broker pending order; protected open-position recovery is already fake-terminal tested.

Do not implement generic “all brokers” assumptions. Capture the selected demo broker’s symbol and filling behavior as fixtures.

The read-only MT5 shadow feed is already implemented and tested with a fake terminal. Preserve its `copy_rates_from_pos(..., 1, 1)` completed-candle rule and keep market-data access separate from execution.

### 2. Full replay validation laboratory

- Preserve the implemented train-only parameter selection and untouched walk-forward test windows.
- Preserve the implemented two-dimensional sensitivity grid; never modify approved configuration automatically.
- Preserve delayed-data, missing-data, explicit gap, fixed-seed Monte Carlo, session, volatility-regime, and Deflated Sharpe reports.
- Add an explicit untouched final holdout command that cannot be rerun during parameter selection without recording that access.
- Add serial-correlation-aware confidence diagnostics and benchmark costs; the current Deflated Sharpe report states these limitations rather than hiding them.
- Add configurable overnight financing and triple-swap calendars; swap is currently an explicit zero rather than an invented broker charge.
- Add World Monitor veto/reduction counts; exposure, turnover, maximum daily loss, consecutive losses, and benchmark results already exist.
- Preserve the fragility verdict when small parameter changes, data defects, insufficient sample size, path risk, or trial-adjusted significance fail.
- Preserve the implemented versioned replay manifest containing input hash, configuration hash, code commit, seed, and deterministic data timestamps.

### 3. Prospective World Monitor research

The software boundary is implemented. The remaining work requires real prospective provider observations and human policy review, not more guessed scaffolding.

- Run `discover-research` with a user-issued key, review the current 39-tool catalog, and update each configured argument mapping to the provider's current schema.
- Operate `collect-research --watch` long enough to measure actual `cached_at`, `stale`, outage, and payload-shape behavior for market, economic, energy, conflict, country-risk, sanctions, and news tools.
- Review captured payloads and approve deterministic warning fields and thresholds. The example profiles intentionally have `rules: []`; do not manufacture geopolitical/news multipliers from intuition.
- Add fixture-based tests for every approved rule plus missing fields, wrong types, provider schema changes, contradictory warnings, and expired evidence.
- If AI summaries are later added, store model, prompt, and policy versions with every interpretation; the deterministic policy must remain the only source of a multiplier.
- Extend replay metrics with World Monitor reduction/block counts and a same-input no-World-Monitor comparison. Preserve the implemented point-in-time boundary that excludes evidence observed or collected after the decision.
- Follow `docs/WORLDMONITOR_OPERATIONS.md` for setup, failure behavior, audit checks, and rule review.

### 4. Paper-trading runtime

- Operate and observe the implemented read-only MT5 shadow feed for an extended demo period; HTTP ingestion remains available for other approved feeds.
- Preserve the implemented last-source sequence, duplicate IDs, and out-of-order rejection.
- Preserve the implemented startup recovery, graceful shutdown, bounded connection backoff, quote/clock-difference monitor, and process-level single-instance protection.
- Keep risk monitoring alive when strategy generation fails.
- Preserve the implemented structured JSON logs and nested secret redaction.
- Add alerts for emergency stop, reconciliation mismatch, old data, daily stop, rejected protection, and database failure.

### 5. Safety console completion

- Preserve the implemented balance, equity, daily result, remaining daily room, total drawdown room, open risk, position, warning, latest proposal/decision, freshness, connection, version, and reconciliation views.
- Preserve the implemented confirmed simulator-owned cancellation/closure controls. Extend them to MT5 only inside a supervised demo runtime after selected-broker certification; never widen ownership scope.
- Add replay upload/start/progress/report views.
- Add an audit-chain view from fill back to decision, proposal, market events, evidence, and policy version.
- Preserve the local-token requirement for every state-changing route.

### 6. Release evidence

- Preserve the implemented Windows/Linux tests, credential-literal check, and project-scoped dependency audit. Do not replace the project audit with a scan of an unrelated shared Python environment.
- Add a Windows demo smoke test that is skipped without explicit demo credentials.
- Preserve the implemented isolated emergency drill and `docs/EMERGENCY_RECOVERY.md`; add a selected-demo-broker drill only after explicit credentials and approval exist.
- Extend the implemented release-evidence bundle with selected-demo reconciliation logs and approved replay manifests when those external artifacts exist. Missing external evidence must remain a stated limitation.
- LIVE remains unavailable until an independent review accepts the broker-demo evidence and the MT5 submission lock is deliberately replaced.

## Acceptance gates

No milestone is complete merely because code exists. Evidence must prove:

- Tests cover the stated invariant and fail when it is intentionally broken.
- The complete suite still passes.
- No secret or account credential appears in source, fixtures, logs, or reports.
- Default configuration cannot submit a real order.
- Replay results are identical for identical inputs and configuration.
- Every simulated or demo order is traceable to evidence, proposal, risk decision, and persisted intent.
- Unknown external state blocks new exposure.
- Restarts do not clear the emergency stop, daily losses, trade count, or loss streak.

## Realistic definition of “working bot”

The bot becomes operational in stages:

1. Replay-complete: historical data runs deterministically through strategy, research, risk, execution simulation, and reports.
2. Shadow-complete: live data is observed without placing orders and decisions are audited.
3. Demo-complete: MT5 demo orders, stops, reconciliation, restart recovery, and emergency drills pass for an extended observation period.
4. Review-complete: broker-specific evidence and risk policy receive human review.
5. Live-capable: only then may a separate change replace the locked MT5 submission method, while all LIVE gates remain mandatory.

Positive returns are never an acceptance gate. Safety, correctness, reproducibility, and recovery are.
