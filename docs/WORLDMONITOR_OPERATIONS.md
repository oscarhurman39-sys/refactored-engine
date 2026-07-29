# World Monitor operations and warning-policy review

This is the working guide for the World Monitor boundary in Refactored Engine.
World Monitor supplies context that can be incomplete or wrong. It is not a
trading strategy and it never receives permission to place an order.

## Fixed safety rule

```text
completed market data
  -> strategy creates a trade suggestion without quantity
  -> stored World Monitor evidence may preserve, reduce, or block it
  -> locked safety checks calculate the maximum quantity
  -> persisted order intent reaches paper/demo execution
```

World Monitor cannot create exposure, increase a quantity, reverse BUY to SELL,
widen a stop, reset a loss counter, or bypass the emergency stop. Missing or old
required information blocks new PAPER and LIVE entries. Existing protected
positions continue to be managed.

## What is implemented

- Runtime `tools/list` discovery through `https://worldmonitor.app/mcp`.
- Authentication through `X-WorldMonitor-Key`, sourced only from
  `WORLDMONITOR_API_KEY`.
- Full discovered JSON-schema validation before each `tools/call`.
- Bounded retries with persistent per-tool backoff.
- Immutable canonical JSON payload files and SHA-256 verification.
- Append-only evidence, request-result, warning, tool-catalog, and scheduler-run
  audit records.
- Provider `cached_at` and `stale` handling. Missing freshness is old information,
  not permission.
- Point-in-time reads that reject evidence observed or collected after a replay
  decision.
- Declarative deterministic warning rules. No model chooses a multiplier.
- PAPER runtime and dashboard checks that require every configured required tool
  to be fresh.
- A local status view that omits raw payload locations, tool arguments, and API
  credentials.

The implementation follows the provider's official
[MCP quickstart](https://www.worldmonitor.app/docs/mcp-quickstart),
[API reference](https://www.worldmonitor.app/docs/api-reference), and
[usage/error guidance](https://www.worldmonitor.app/docs/usage-errors). Runtime
discovery remains authoritative because provider tools and schemas can change.

## First-time setup

Install and validate locally:

```powershell
py -3 -m pip install -e ".[test]"
py -3 -m refactored_engine.cli validate-config --config config/paper-worldmonitor.example.yaml
py -3 -m refactored_engine.cli initialize-db --config config/paper-worldmonitor.example.yaml
```

Set the key for the current terminal only:

```powershell
$env:WORLDMONITOR_API_KEY = "wm_..."
```

Never put the key in a YAML file, source file, fixture, report, command argument,
or dashboard control. Request arguments with credential-like field names are
rejected during configuration validation.

Discover the current tools without collecting market intelligence:

```powershell
py -3 -m refactored_engine.cli discover-research `
  --config config/paper-worldmonitor.example.yaml `
  --output reports/worldmonitor-tools.json
```

Compare the report with each `research.tools[].arguments` mapping. A renamed tool,
new required argument, unknown key, wrong type, or provider schema error stops the
collection safely.

Collect once during setup:

```powershell
py -3 -m refactored_engine.cli collect-research `
  --config config/paper-worldmonitor.example.yaml `
  --force
```

Then keep the scheduler running in its own terminal:

```powershell
py -3 -m refactored_engine.cli collect-research `
  --config config/paper-worldmonitor.example.yaml `
  --watch
```

Start the local safety console in a separate terminal using the same YAML and
database. SQLite write-ahead logging and a bounded busy timeout support this
two-process arrangement.

## Collection and failure behavior

| Situation | Stored result | New PAPER entry |
|---|---|---|
| All required tools fresh; no warnings | Evidence and success events | Normal locked risk |
| Valid restrictive warning | Evidence, success, warning | Reduced or blocked |
| Tool not due yet | Existing state retained | Based on still-valid evidence |
| Provider call fails | Sanitized error event | Allowed only while every required prior item is still fresh |
| Tool discovery fails | Sanitized scheduler failure | Blocked once required evidence is missing/old |
| Provider says `stale: true` | Evidence marked old | Blocked for a required tool |
| Provider omits freshness time | Evidence marked old | Blocked for a required tool |
| Raw payload hash no longer matches | Policy evaluation fails | Blocked |
| Database write fails | No assumed success | Blocked |
| Current evidence is used in an older replay | Excluded by point-in-time query | No permission |

An unexpired restrictive warning is not erased by a later outage. When several
warnings overlap, the smallest multiplier wins. A multiplier of `0` is a block;
`0.25` means at most one-quarter of ordinary deterministic risk; `1` means no
research reduction. No value above `1` is valid.

## How to author a warning rule

The example profiles intentionally contain `rules: []`. Freshness checking works,
but no unreviewed content threshold changes risk.

Before adding a rule:

1. Collect prospective payloads and retain their hashes.
2. Confirm the provider field's meaning and update frequency.
3. Write down the market-risk reasoning in plain language.
4. Choose a one-way response: unchanged, smaller, or blocked.
5. Add tests for matching, not matching, missing fields, malformed values, old
   evidence, and contradictory warnings.
6. Change `warning_policy_version` and record the review date.
7. Run the full test suite and a no-World-Monitor replay comparison.

Illustrative syntax only—the field and threshold below are not an approved gold
policy:

```yaml
research:
  warning_policy_version: reviewed-policy-YYYY-MM-DD
  rules:
    - rule_id: reviewed-provider-condition
      tool_name: get_market_data
      path: data.reviewed_field
      operator: EQ
      value: reviewed_value
      severity: CAUTION
      confidence: 1
      maximum_risk_multiplier: 0.50
      direction: NEUTRAL
      reason_codes:
        - REVIEWED_PROVIDER_CONDITION
```

`path` supports dot-separated object keys and `*` for list/object values. Supported
operators are `EQ`, `NE`, `GT`, `GTE`, `LT`, `LTE`, `CONTAINS`, and `IN`. The
comparison is deterministic; unexpected types fail without creating a warning.

## Local status and audit checks

The safety console provides:

- `GET /health`: overall permission including required research freshness.
- `GET /research`: per-tool age state, active multiplier, warnings, sanitized
  recent failures, and scheduler state.
- `GET /audit`: append-only local records. Treat it as sensitive operational data
  even though secrets are not intentionally stored.

The first screen uses:

- Green for fresh and unchanged.
- Amber for a valid reduction.
- Red for missing/old evidence or a veto.
- Grey for disabled or unavailable.

Do not serve this app on a public interface. State-changing routes require the
local control token, but the dashboard is designed for one-machine operation.

## Replay rule

Historical research must be collected prospectively or come from a separately
verified historical provider archive. For a decision at time `T`, both
`observed_at_utc` and `collected_at_utc` must be no later than `T`. The current
provider response cannot be copied backward and described as historical context.

Every replay comparison should include:

- the same deterministic strategy without World Monitor;
- the same strategy with the reviewed warnings;
- reduction and block counts;
- changed exposure and cost totals;
- untouched holdout and walk-forward results;
- a clear statement that neither result proves future profit.

## Remaining external work

No live provider request was made while this feature was implemented. Before an
extended PAPER run, a human must supply a user-issued key, inspect the current
discovery report, correct tool arguments, review actual payload freshness fields,
and approve any warning thresholds. Real broker credentials, real-money accounts,
LIVE activation, and an automatically generated live-release manifest remain out
of scope and locked.
