# Version-one requirement audit

This audit compares the current local implementation with the master build brief.
“Complete locally” means code and automated proof exist on this machine. It does
not mean profitable, broker-certified, or safe for real money.

| Area | Status | Evidence and remaining work |
|---|---|---|
| Safety chain and separation | Complete locally | Strategy creates a suggestion without quantity; research can only preserve/reduce/block; locked safety checks size; durable intent precedes execution. Missing ancestry blocks the pipeline. |
| Existing work preservation | Complete locally | No reset, checkout, deletion of user code, commit, push, credential use, or LIVE activation occurred. Original scripts remain reference material. The working tree remains intentionally uncommitted. |
| Modes and configuration | Complete locally | RESEARCH, REPLAY, PAPER, LIVE are explicit. Unknown YAML keys and unsafe sizing methods fail validation. PAPER World Monitor must block when required evidence is old. LIVE examples remain incomplete. |
| Domain contracts | Complete locally | Frozen Pydantic contracts cover observations, suggestions, evidence, warnings, account records, decisions, intents, broker events, positions, emergency state, health, discovery, and collection results. Money/risk uses `Decimal`. |
| Persistence and migrations | Complete locally | SQLite/SQLAlchemy append-only audit API, durable state, WAL/bounded locks, concurrent idempotency, explicit schema migration ledger, and cross-process/restart tests. |
| Risk controls | Complete locally | Down-rounded sizing, stop/spread/data/account/broker/reconciliation/database/research/live-lock checks, trade/loss/cooldown/open-risk limits, floating/commission/swap daily accounting, persistent all-time equity peak, and persistent emergency stop. |
| Cautious gold strategy | Complete locally | XAUUSD-only completed H1 breakout, completed H4 EMA trend, ATR/session filters, ATR stop, fixed target, no quantity, no ML/grid/martingale/pyramiding/averaging. |
| Simulator PAPER runtime | Complete locally | Restart-safe input cursor, positions, protection, commissions, configurable overnight/triple financing, partial fills, stale/clock rejection, manual fresh-quote risk-reduction closure, and audit. |
| Replay/backtest | Complete locally | Next-open execution, executable-price sizing, spread/slippage/commission/swap/gaps, deterministic manifests, cost/sensitivity/walk-forward/data-quality/Monte Carlo/regime/Deflated-Sharpe reports, recorded final holdout, and World Monitor/no-research comparison. Positive results are never called proof. |
| World Monitor software boundary | Complete locally | Documented MCP client, runtime discovery, full discovered JSON-schema validation, immutable hashed raw evidence, bounded retry/backoff, sanitized failures, deterministic reviewed rules, per-tool freshness, point-in-time replay boundary, PAPER/dashboard gate, and outage/restart tests. |
| World Monitor operation | External review required | No user API key or provider call was used. A human must discover the current catalog, approve tool arguments, observe real freshness/payload behavior prospectively, and approve any content thresholds. Shipped rules remain empty rather than guessed. |
| MT5 read-only shadow | Complete locally; demo observation still required | Completed-H1-only feed, current quote, demo-account enforcement, lock, reconnect, stale/clock checks, and fake-terminal tests exist. Extended observation on the selected demo terminal remains external. |
| MT5 demo execution boundary | Generic code complete; broker certification required | Expected demo account, explicit config+environment acknowledgement, persisted intent, order check, one send, partials, protection confirmation, reconciliation, restart uncertainty, owned-order management, and emergency close are fake-terminal tested. A selected demo broker must supply symbol/filling/stops/freeze/retcode evidence. |
| LIVE | Deliberately locked | Manifest/account/commit/expiry/environment/manual-confirmation/health/reconciliation/database/emergency gates exist, but CLI startup and MT5 boundary refuse LIVE. No manifest was generated. Independent review and a separate deliberate code change are required. |
| Safety console | Mostly complete locally | Plain-language health, account/risk room, positions, warnings, proposal/decision, freshness, connection, reconciliation, versions, confirmed controls, and sanitized audit ancestry exist. Replay upload/progress pages are not implemented; replay remains a safer CLI workflow. |
| Failure handling | Complete locally for current adapters | Old/missing data, unknown state, mismatch, database error, provider outage, schema change, uncertain submission, rejected protection, process duplication, and restart scenarios fail closed in tests. External alert delivery is not configured. |
| CI and release evidence | Complete locally | Windows/Linux workflow, 121-test baseline at the time of this audit, no-network credential-literal scan, project-scoped PyPA audit, isolated emergency drill, JUnit report, hashes, audit counts, Git state, and explicit limitations. Generated bundle says `REVIEW_REQUIRED`, never live-ready. |
| Documentation | Complete for local/replay/PAPER boundary | README, DeepSeek handoff, World Monitor operations, emergency recovery, and this audit use plain language. Selected-broker and real-provider runbooks must be filled with observed evidence, not assumptions. |

## External gates that code cannot honestly fabricate

1. A user-issued World Monitor key and current runtime discovery report.
2. Prospective World Monitor payloads and human-approved deterministic thresholds.
3. An explicitly selected MT5 demo broker, expected demo account ID, terminal, symbol
   metadata, filling rules, protection behavior, and restart/emergency drill logs.
4. Extended PAPER observation with those two real read-only/demo boundaries.
5. Independent review of the evidence bundle and unresolved limitations.

Until those exist, the realistic product state is replay-complete and local
simulated-PAPER-complete, with generic MT5 demo code awaiting broker certification.
It is not LIVE-ready and makes no claim of profitability.
