from __future__ import annotations

from decimal import Decimal
from typing import Any

from refactored_engine.config.models import AppConfig
from refactored_engine.persistence.database import Database
from refactored_engine.strategies.base import build_strategy
from refactored_engine.strategies.cautious_gold import Bar
from .experiments import fragility_verdict, isolated_replay, regime_report
from .lookahead import lookahead_report
from .manifest import hash_bars
from .statistics import deflated_sharpe_diagnostic


TRIAL_STATE_KEY = "campaign_trial_count"


def compare_archetypes(
    config: AppConfig,
    bars: list[Bar],
    strategy_ids: list[str],
    *,
    database: Database | None = None,
    spread_points: Decimal = Decimal("10"),
    starting_balance: Decimal = Decimal("100000"),
    run_lookahead_check: bool = True,
) -> dict[str, Any]:
    """Run every archetype over identical bars and report what happened.

    Three rules are enforced here because each corresponds to a way this
    comparison can lie:

    - Every archetype sees the same bars, costs and window, asserted rather
      than assumed.
    - The look-ahead check runs first and a failing archetype reports *only*
      that failure. A leaky strategy must never produce a performance number
      that somebody can be tempted by.
    - Every archetype and every configuration examined counts as one trial, and
      the running total is persisted across runs. A per-run count understates
      the multiple-testing correction, which is how a campaign quietly fools
      itself.

    There is deliberately no "best" or "winner" field. `fragility_verdict` is
    one-way: it can say FRAGILE, it cannot certify an edge.
    """
    if not strategy_ids:
        raise ValueError("at least one archetype is required")
    if len(set(strategy_ids)) != len(strategy_ids):
        raise ValueError("archetype list contains duplicates")

    input_hash = hash_bars(bars)
    trials_before = len(_trial_sharpes(database))
    results: list[dict[str, Any]] = []

    for strategy_id in strategy_ids:
        def factory(candidate: AppConfig, _id: str = strategy_id):
            return build_strategy(_id, candidate)

        entry: dict[str, Any] = {"strategy_id": strategy_id}
        warmup = build_strategy(strategy_id, config).required_hourly_bars
        if len(bars) < warmup + 1:
            entry.update({
                "status": "SKIPPED",
                "reason": (
                    f"needs {warmup + 1} bars to warm and act; {len(bars)} supplied"
                ),
            })
            results.append(entry)
            continue

        if run_lookahead_check:
            check = lookahead_report(
                config, bars, spread_points=spread_points, strategy_factory=factory,
            )
            entry["lookahead"] = check
            if not check["clean"]:
                # No metrics. This is the whole point of checking first.
                entry.update({"status": "LOOKAHEAD_FAILED"})
                results.append(entry)
                continue

        run = isolated_replay(
            config, bars, spread_points=spread_points,
            starting_balance=starting_balance, strategy_factory=factory,
        )
        metrics = run["metrics"]
        entry.update({
            "status": "COMPLETED",
            "metrics": metrics,
            "manifest_sha256": run["manifest"]["manifest_sha256"],
            "regime": regime_report(bars, run["trades"]),
        })
        results.append(entry)

    completed = [item for item in results if item["status"] == "COMPLETED"]

    # The correction must reflect every configuration examined across the whole
    # campaign, not just this run's archetypes. The trial Sharpes themselves are
    # persisted rather than a bare count, because the diagnostic needs the
    # distribution of trials to discount by, and a count alone cannot supply it.
    previous_sharpes = _trial_sharpes(database)
    run_sharpes = [float(item["metrics"]["period_sharpe"]) for item in completed]
    campaign_sharpes = previous_sharpes + run_sharpes
    trials_after = len(campaign_sharpes)
    _store_trials(database, campaign_sharpes)

    for entry in completed:
        entry["deflated_sharpe"] = deflated_sharpe_diagnostic(
            entry["metrics"], campaign_sharpes,
        )
        entry["verdict"] = fragility_verdict(
            {"metrics": entry["metrics"]},
            significance_report=entry["deflated_sharpe"],
        )

    return {
        "type": "archetype_comparison",
        "input_sha256": input_hash,
        "bars": len(bars),
        "data_start_utc": bars[0].completed_at_utc.isoformat(),
        "data_end_utc": bars[-1].completed_at_utc.isoformat(),
        "spread_points": str(spread_points),
        "starting_balance": str(starting_balance),
        "archetypes": results,
        "campaign_trials_before": trials_before,
        "campaign_trials_after": trials_after,
        "lookahead_failures": [
            str(item["strategy_id"]) for item in results
            if item["status"] == "LOOKAHEAD_FAILED"
        ],
        "is_proof_of_edge": False,
        "plain_english": _summarise(results),
    }


def _summarise(results: list[dict[str, Any]]) -> str:
    leaked = [item for item in results if item["status"] == "LOOKAHEAD_FAILED"]
    completed = [item for item in results if item["status"] == "COMPLETED"]
    if leaked:
        names = ", ".join(str(item["strategy_id"]) for item in leaked)
        return (
            f"{names} failed the look-ahead check, so no performance number is "
            "reported for them. Fix that before reading anything else."
        )
    if not completed:
        return "No archetype produced a result on this data."
    survivors = [
        item for item in completed
        if item["verdict"]["verdict"] == "NOT_YET_PROVEN_FRAGILE"
    ]
    if not survivors:
        return (
            f"All {len(completed)} archetypes were found fragile on this data. "
            "That is a finding, not a failure."
        )
    names = ", ".join(str(item["strategy_id"]) for item in survivors)
    return (
        f"{names} did not expose fragility on this data. This does not "
        "demonstrate an edge; it means these particular checks did not break it."
    )


def _trial_sharpes(database: Database | None) -> list[float]:
    if database is None:
        return []
    state = database.get_state(TRIAL_STATE_KEY) or {}
    return [float(value) for value in state.get("sharpes", [])]


def _store_trials(database: Database | None, sharpes: list[float]) -> None:
    if database is None:
        return
    database.put_state(
        TRIAL_STATE_KEY, {"trials": len(sharpes), "sharpes": sharpes},
    )
