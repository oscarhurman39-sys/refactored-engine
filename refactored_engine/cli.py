from __future__ import annotations

import argparse
import json
import os
import sys

from refactored_engine.config.loader import load_config, redacted_config
from refactored_engine.persistence.database import Database
from refactored_engine.risk.emergency_stop import EmergencyStop


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refactored Engine safety tools")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate-config", "initialize-db", "export-audit", "emergency-stop",
                 "replay", "experiment", "run", "shadow-run", "demo-run", "reconcile",
                 "discover-research", "collect-research", "emergency-drill",
                 "release-evidence", "lab", "generate-data"):
        item = commands.add_parser(name)
        item.add_argument("--config", required=True)
        if name == "export-audit":
            item.add_argument("--output", default="reports/audit.json")
        if name == "emergency-stop":
            item.add_argument("--reason", required=True)
        if name == "emergency-drill":
            item.add_argument("--output", default="reports/emergency-drill.json")
        if name == "release-evidence":
            item.add_argument("--test-report", required=True)
            item.add_argument("--dependency-audit-report", required=True)
            item.add_argument("--reports-directory", default="reports")
            item.add_argument("--output", default="reports/release-evidence.json")
        if name == "generate-data":
            item.add_argument("--output", required=True, help="CSV to write")
            item.add_argument("--bars", type=int, default=6000)
            item.add_argument("--seed", type=int, default=7)
            item.add_argument("--kind", choices=("garch", "regime"), default="garch")
        if name == "lab":
            item.add_argument("--input", required=True, help="Hourly OHLC CSV")
            item.add_argument("--output", default="reports/lab.json")
            item.add_argument(
                "--archetypes",
                default="cautious_gold_v1,trend_gold_v1,breakout_gold_v1,mean_reversion_gold_v1",
                help="Comma-separated strategy ids to compare",
            )
            item.add_argument("--spread-points", default="30")
            item.add_argument("--starting-balance", default="100000")
            item.add_argument("--skip-lookahead-check", action="store_true")
        if name == "replay":
            item.add_argument("--input", required=True, help="Hourly OHLC CSV")
            item.add_argument("--output", default="reports/replay.json")
            item.add_argument("--starting-balance", default="100000")
            item.add_argument("--spread-points", default="10")
            item.add_argument("--compare-without-research", action="store_true")
        if name == "experiment":
            item.add_argument("--input", required=True, help="Hourly OHLC CSV")
            item.add_argument("--output", default="reports/experiment.json")
            item.add_argument(
                "--kind",
                choices=(
                    "cost-stress", "sensitivity", "sensitivity-grid", "walk-forward",
                    "data-quality", "monte-carlo", "regimes", "validation-lab",
                    "holdout",
                ),
                required=True,
            )
            item.add_argument("--parameter", default="breakout_period")
            item.add_argument("--values", default="18,20,22")
            item.add_argument("--second-parameter", default="stop_atr_multiple")
            item.add_argument("--second-values", default="1.4,1.5,1.6")
            item.add_argument("--train-bars", type=int, default=500)
            item.add_argument("--test-bars", type=int, default=168)
            item.add_argument("--iterations", type=int, default=2000)
            item.add_argument("--seed", type=int)
            item.add_argument("--delays", default="1,2")
            item.add_argument("--missing-every", default="24,12")
            item.add_argument(
                "--gaps", default="",
                help="Comma-separated bar-index:gap-points scenarios, for example 500:-1000",
            )
            item.add_argument("--holdout-bars", type=int, default=168)
            item.add_argument("--holdout-label", default="final-v1")
            item.add_argument("--acknowledge-reuse", action="store_true")
        if name == "collect-research":
            item.add_argument("--tool", action="append")
            item.add_argument("--arguments", default="{}")
            item.add_argument("--force", action="store_true")
            item.add_argument("--watch", action="store_true")
            item.add_argument("--max-cycles", type=int)
        if name == "discover-research":
            item.add_argument("--output", default="reports/worldmonitor-tools.json")
        if name in {"shadow-run", "demo-run"}:
            item.add_argument("--once", action="store_true")
            item.add_argument("--max-events", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        from refactored_engine.monitoring.logging import configure_logging
        configure_logging(config.logging.level)
        if args.command == "validate-config":
            print(json.dumps(redacted_config(config), indent=2, default=str))
            print("Configuration is valid. No external connection was attempted.")
            return 0
        if args.command == "emergency-drill":
            from pathlib import Path
            from refactored_engine.monitoring.emergency_drill import run_emergency_drill
            report = run_emergency_drill(
                config.risk.policy_version, Path(args.output),
            )
            print(
                f"Emergency-stop drill {report['status']}. "
                f"Report saved to {args.output}"
            )
            return 0 if report["status"] == "PASS" else 1
        database = Database(config.database.url)
        database.initialize()
        if args.command == "initialize-db":
            print("Local audit database is ready.")
            return 0
        if args.command == "emergency-stop":
            EmergencyStop(database, config.risk.policy_version).activate("command-line", args.reason)
            print("Emergency stop is active and persisted.")
            return 0
        if args.command == "export-audit":
            from pathlib import Path
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(database.records(), indent=2), encoding="utf-8")
            print(f"Audit report saved to {output}")
            return 0
        if args.command == "release-evidence":
            from pathlib import Path
            from refactored_engine.monitoring.release_evidence import build_release_evidence
            report = build_release_evidence(
                config_path=Path(args.config),
                database=database,
                test_report=Path(args.test_report),
                dependency_audit_report=Path(args.dependency_audit_report),
                reports_directory=Path(args.reports_directory),
                output=Path(args.output),
            )
            print(
                f"Release evidence status: {report['status']}. "
                f"Bundle saved to {args.output}"
            )
            return 1 if report["status"] == "BLOCKED" else 0
        if args.command == "generate-data":
            import csv
            from pathlib import Path
            from refactored_engine.data.synthetic import synthetic_gold_bars
            bars = synthetic_gold_bars(args.bars, seed=args.seed, kind=args.kind)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp", "open", "high", "low", "close"])
                for bar in bars:
                    writer.writerow([
                        bar.completed_at_utc.isoformat(), bar.open,
                        bar.high, bar.low, bar.close,
                    ])
            print(
                f"Wrote {len(bars)} SYNTHETIC {args.kind} bars to {output}. "
                "This is a plumbing fixture, never evidence about gold: a "
                "strategy that looks profitable here has found a pattern in a "
                "random number generator."
            )
            return 0
        if args.command == "lab":
            from decimal import Decimal
            from pathlib import Path
            from refactored_engine.backtest.archetype_comparison import compare_archetypes
            from refactored_engine.data.historical import load_hourly_csv
            if config.mode.value != "REPLAY":
                raise ValueError("Lab command requires mode REPLAY")
            bars = load_hourly_csv(args.input)
            archetypes = [
                item.strip() for item in args.archetypes.split(",") if item.strip()
            ]
            report = compare_archetypes(
                config, bars, archetypes, database=database,
                spread_points=Decimal(args.spread_points),
                starting_balance=Decimal(args.starting_balance),
                run_lookahead_check=not args.skip_lookahead_check,
            )
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            print(f"Lab comparison over {report['bars']} bars "
                  f"({report['data_start_utc']} to {report['data_end_utc']})")
            print(f"Campaign trials so far: {report['campaign_trials_after']}")
            for entry in report["archetypes"]:
                if entry["status"] != "COMPLETED":
                    print(f"  {entry['strategy_id']:<26} {entry['status']}")
                    continue
                metrics = entry["metrics"]
                print(
                    f"  {entry['strategy_id']:<26} "
                    f"trades={metrics['trade_count']:>4}  "
                    f"net={float(metrics['net_profit_loss']):>10.0f}  "
                    f"sharpe={metrics['sharpe']:>6.2f}  "
                    f"benchmark={metrics['benchmark_sharpe']:>6.2f}  "
                    f"{entry['verdict']['verdict']}"
                )
            print(f"\n{report['plain_english']}")
            print(f"Full report saved to {output}")
            return 0
        if args.command == "replay":
            from decimal import Decimal
            from pathlib import Path
            from refactored_engine.backtest.historical_replay import HistoricalReplayEngine
            from refactored_engine.backtest.experiments import compare_research_replays
            from refactored_engine.data.historical import load_hourly_csv
            if config.mode.value != "REPLAY":
                raise ValueError("Replay command requires mode REPLAY")
            bars = load_hourly_csv(args.input)
            result = HistoricalReplayEngine(config, database).run(
                bars, Decimal(args.starting_balance), Decimal(args.spread_points))
            if args.compare_without_research:
                control_database = Database("sqlite:///:memory:")
                control_database.initialize()
                disabled_research = config.research.model_copy(update={"enabled": False})
                control = HistoricalReplayEngine(
                    config.model_copy(update={"research": disabled_research}),
                    control_database,
                ).run(
                    bars,
                    Decimal(args.starting_balance),
                    Decimal(args.spread_points),
                )
                result = {
                    "with_configured_research": result,
                    "without_research": control,
                    "comparison": compare_research_replays(result, control),
                }
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"Replay complete. Report saved to {output}")
            return 0
        if args.command == "experiment":
            from decimal import Decimal
            from pathlib import Path
            from refactored_engine.backtest.experiments import (
                cost_stress, data_quality_stress, fragility_verdict, isolated_replay,
                monte_carlo_trade_order, parameter_sensitivity, parameter_sensitivity_grid,
                regime_report, walk_forward, final_holdout,
            )
            from refactored_engine.backtest.holdout import claim_holdout_access
            from refactored_engine.backtest.manifest import hash_bars, hash_config
            from refactored_engine.backtest.statistics import deflated_sharpe_diagnostic
            from refactored_engine.data.historical import load_hourly_csv
            if config.mode.value != "REPLAY":
                raise ValueError("Experiment command requires mode REPLAY")
            bars = load_hourly_csv(args.input)
            integer_parameters = {"breakout_period", "trend_ema_period", "atr_period"}

            def parameter_values(name, source):
                raw = [value.strip() for value in source.split(",") if value.strip()]
                return [int(value) for value in raw] if name in integer_parameters else [Decimal(value) for value in raw]

            values = parameter_values(args.parameter, args.values)
            second_values = parameter_values(args.second_parameter, args.second_values)
            delays = [int(value.strip()) for value in args.delays.split(",") if value.strip()]
            missing = [int(value.strip()) for value in args.missing_every.split(",") if value.strip()]
            gaps = []
            for raw_gap in (value.strip() for value in args.gaps.split(",") if value.strip()):
                raw_index, raw_points = raw_gap.split(":", 1)
                gaps.append((int(raw_index), Decimal(raw_points)))
            seed = args.seed if args.seed is not None else config.execution.random_seed

            if args.kind == "holdout":
                if args.holdout_bars < 1:
                    raise ValueError("holdout-bars must be positive")
                if len(bars) < config.strategy.trend_ema_period * 4 + args.holdout_bars:
                    raise ValueError(
                        "Final holdout needs enough earlier bars for strategy warmup"
                    )
                access = claim_holdout_access(
                    database,
                    input_sha256=hash_bars(bars),
                    config_sha256=hash_config(config),
                    label=args.holdout_label,
                    acknowledge_reuse=args.acknowledge_reuse,
                )
                report = final_holdout(
                    config,
                    bars,
                    holdout_bars=args.holdout_bars,
                    spread_points=Decimal("10"),
                )
                report["access"] = access
            elif args.kind == "cost-stress":
                report = cost_stress(
                    config, bars,
                    spreads=[Decimal("2"), Decimal("10"), Decimal("25")],
                    slippages=[Decimal("0"), Decimal("5"), Decimal("10")],
                )
            elif args.kind == "sensitivity":
                report = parameter_sensitivity(config, bars, args.parameter, values)
            elif args.kind == "sensitivity-grid":
                report = parameter_sensitivity_grid(
                    config, bars, args.parameter, values,
                    args.second_parameter, second_values,
                )
            elif args.kind == "walk-forward":
                report = walk_forward(
                    config, bars, train_bars=args.train_bars, test_bars=args.test_bars,
                    selection_parameter=args.parameter, candidate_values=values,
                )
            elif args.kind == "data-quality":
                report = data_quality_stress(
                    config, bars, delays=delays, missing_every=missing, gaps=gaps,
                )
            else:
                baseline = isolated_replay(config, bars, spread_points=Decimal("10"))
                if args.kind == "monte-carlo":
                    report = monte_carlo_trade_order(
                        baseline["trades"], iterations=args.iterations, seed=seed,
                        drawdown_limit_pct=config.risk.internal_total_drawdown_limit_pct,
                    )
                elif args.kind == "regimes":
                    report = regime_report(bars, baseline["trades"])
                else:
                    default_gaps = gaps
                    if not default_gaps:
                        candidate_index = max(
                            config.strategy.trend_ema_period * 4,
                            int(len(bars) * 0.8),
                        )
                        if candidate_index < len(bars):
                            default_gaps = [(candidate_index, Decimal("1000"))]
                    costs = cost_stress(
                        config, bars,
                        spreads=[Decimal("2"), Decimal("10"), Decimal("25")],
                        slippages=[Decimal("0"), Decimal("10")],
                    )
                    sensitivity = parameter_sensitivity(
                        config, bars, args.parameter, values,
                    )
                    quality = data_quality_stress(
                        config, bars, delays=delays, missing_every=missing,
                        gaps=default_gaps,
                    )
                    monte_carlo = monte_carlo_trade_order(
                        baseline["trades"], iterations=args.iterations, seed=seed,
                        drawdown_limit_pct=config.risk.internal_total_drawdown_limit_pct,
                    )
                    regimes = regime_report(bars, baseline["trades"])
                    significance = deflated_sharpe_diagnostic(
                        baseline["metrics"],
                        [item["period_sharpe"] for item in sensitivity["scenarios"]],
                    )
                    report = {
                        "type": "validation_laboratory",
                        "warning": "This report can reject a weak result; it cannot prove future profits.",
                        "baseline": baseline,
                        "cost_stress": costs,
                        "parameter_sensitivity": sensitivity,
                        "data_quality_stress": quality,
                        "monte_carlo_trade_order": monte_carlo,
                        "regimes": regimes,
                        "deflated_sharpe_diagnostic": significance,
                        "verdict": fragility_verdict(
                            baseline, sensitivity_reports=[sensitivity],
                            data_quality_report=quality,
                            monte_carlo_report=monte_carlo,
                            significance_report=significance,
                        ),
                    }
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"{args.kind} complete. Report saved to {output}")
            return 0
        if args.command == "run":
            import uvicorn
            from refactored_engine.app.api import create_app
            from refactored_engine.app.paper_runtime import PaperRuntime
            from refactored_engine.monitoring.health import HealthRegistry
            if config.mode.value == "LIVE":
                raise ValueError("LIVE startup remains locked until MT5 protection-order certification is complete")
            health = HealthRegistry()
            health.set("database", "HEALTHY" if database.writable() else "BLOCKED", "Local audit database")
            health.set("risk_controller", "HEALTHY", "Locked safety checks loaded")
            health.set("broker", "DEGRADED" if config.execution.adapter == "MT5" else "HEALTHY",
                       "MT5 requires explicit reconciliation" if config.execution.adapter == "MT5" else "Simulator selected")
            runtime = None
            if config.mode.value == "PAPER" and config.execution.adapter == "SIMULATOR":
                runtime = PaperRuntime(config, database)
            elif (
                config.mode.value == "PAPER"
                and config.execution.adapter == "MT5"
                and config.broker.expected_account_id
            ):
                from refactored_engine.app.mt5_demo_runtime import MT5DemoRuntime
                from refactored_engine.execution.mt5 import MT5ExecutionAdapter
                adapter = MT5ExecutionAdapter(
                    config.broker.expected_account_id,
                    database=database,
                    require_demo=True,
                    canonical_symbol=config.instrument.canonical_symbol,
                    broker_symbol=config.instrument.broker_symbol,
                    magic_number=config.broker.magic_number,
                    comment_prefix=config.broker.comment_prefix,
                    order_filling=config.broker.order_filling,
                    demo_submission_enabled=config.broker.demo_submission_enabled,
                    maximum_tick_age_seconds=config.data.maximum_tick_age_seconds,
                    risk_timezone=config.clock.risk_timezone,
                    risk_reset_hour=config.clock.reset_hour,
                )
                runtime = MT5DemoRuntime(config, database, adapter)
            app = create_app(
                config, database, health,
                EmergencyStop(database, config.risk.policy_version), runtime=runtime)
            print(f"Safety console: http://{config.dashboard.host}:{config.dashboard.port}")
            uvicorn.run(app, host=config.dashboard.host, port=config.dashboard.port)
            return 0
        if args.command == "demo-run":
            from refactored_engine.app.feed_runner import ShadowFeedRunner
            from refactored_engine.app.mt5_demo_runtime import MT5DemoRuntime
            from refactored_engine.data.mt5_feed import MT5BarFeed
            from refactored_engine.execution.mt5 import MT5ExecutionAdapter
            from refactored_engine.execution.mt5_session import MT5TerminalSession
            from refactored_engine.monitoring.health import HealthRegistry
            from refactored_engine.monitoring.process_lock import ProcessLock
            if config.mode.value != "PAPER" or config.execution.adapter != "MT5":
                raise ValueError("Demo mode requires PAPER with MT5 execution")
            if config.data.provider != "MT5":
                raise ValueError("Demo mode requires data.provider MT5")
            terminal_session = MT5TerminalSession(
                config.broker.expected_account_id,
                broker_symbol=config.instrument.broker_symbol,
                require_demo=True,
                reconnect_attempts=config.data.reconnect_attempts,
                maximum_backoff_seconds=config.data.maximum_backoff_seconds,
            )
            adapter = MT5ExecutionAdapter(
                config.broker.expected_account_id,
                database=database,
                require_demo=True,
                canonical_symbol=config.instrument.canonical_symbol,
                broker_symbol=config.instrument.broker_symbol,
                magic_number=config.broker.magic_number,
                comment_prefix=config.broker.comment_prefix,
                order_filling=config.broker.order_filling,
                demo_submission_enabled=config.broker.demo_submission_enabled,
                maximum_tick_age_seconds=config.data.maximum_tick_age_seconds,
                risk_timezone=config.clock.risk_timezone,
                risk_reset_hour=config.clock.reset_hour,
                session=terminal_session,
            )
            feed = MT5BarFeed(
                config.instrument.broker_symbol,
                require_demo=True,
                maximum_tick_age_seconds=config.data.maximum_tick_age_seconds,
                session=terminal_session,
            )
            health = HealthRegistry()
            health.set(
                "database",
                "HEALTHY" if database.writable() else "BLOCKED",
                "Local audit database",
            )
            health.set("risk_controller", "HEALTHY", "Locked safety checks loaded")
            runner = ShadowFeedRunner(
                config,
                feed,
                MT5DemoRuntime(config, database, adapter),
                database,
                health,
                ProcessLock(config.data.process_lock_path),
                runtime_owns_feed_session=True,
            )
            interrupted = False
            try:
                runner.start()
                if args.once:
                    print(json.dumps(runner.run_once(), indent=2, default=str))
                else:
                    runner.run_forever(
                        lambda: interrupted,
                        max_events=args.max_events,
                    )
            except KeyboardInterrupt:
                interrupted = True
                print("MT5 demo runtime stop requested.")
            finally:
                runner.stop()
            return 0
        if args.command == "shadow-run":
            from refactored_engine.app.feed_runner import ShadowFeedRunner
            from refactored_engine.app.paper_runtime import PaperRuntime
            from refactored_engine.data.mt5_feed import MT5BarFeed
            from refactored_engine.monitoring.health import HealthRegistry
            from refactored_engine.monitoring.process_lock import ProcessLock
            if config.mode.value != "PAPER" or config.execution.adapter != "SIMULATOR":
                raise ValueError("Shadow mode requires PAPER with SIMULATOR execution")
            if config.data.provider != "MT5":
                raise ValueError("Shadow mode requires data.provider MT5")
            feed = MT5BarFeed(
                config.instrument.broker_symbol,
                require_demo=config.broker.require_demo,
                maximum_tick_age_seconds=config.data.maximum_tick_age_seconds,
            )
            health = HealthRegistry()
            health.set("database", "HEALTHY" if database.writable() else "BLOCKED", "Local audit database")
            health.set("risk_controller", "HEALTHY", "Locked safety checks loaded")
            runner = ShadowFeedRunner(
                config, feed, PaperRuntime(config, database), database, health,
                ProcessLock(config.data.process_lock_path),
            )
            interrupted = False
            try:
                runner.start()
                if args.once:
                    print(json.dumps(runner.run_once(), indent=2, default=str))
                else:
                    runner.run_forever(lambda: interrupted, max_events=args.max_events)
            except KeyboardInterrupt:
                interrupted = True
                print("Shadow runtime stop requested.")
            finally:
                runner.stop()
            return 0
        if args.command == "reconcile":
            if config.mode.value == "LIVE":
                raise ValueError("Use a reviewed LIVE release workflow; command-line reconciliation refuses LIVE")
            if config.execution.adapter != "MT5":
                print("Simulator state is internally reconciled.")
                return 0
            from refactored_engine.execution.mt5 import MT5ExecutionAdapter
            adapter = MT5ExecutionAdapter(
                config.broker.expected_account_id,
                database=database,
                require_demo=True,
                canonical_symbol=config.instrument.canonical_symbol,
                broker_symbol=config.instrument.broker_symbol,
                magic_number=config.broker.magic_number,
                comment_prefix=config.broker.comment_prefix,
                order_filling=config.broker.order_filling,
                demo_submission_enabled=False,
                maximum_tick_age_seconds=config.data.maximum_tick_age_seconds,
                risk_timezone=config.clock.risk_timezone,
                risk_reset_hour=config.clock.reset_hour,
            )
            adapter.connect()
            try:
                print(json.dumps(adapter.reconcile(), indent=2, default=str))
            finally:
                adapter.disconnect()
            return 0
        if args.command == "discover-research":
            from datetime import datetime, timezone
            from pathlib import Path
            from refactored_engine.research.worldmonitor import (
                WorldMonitorBoundary, WorldMonitorMCPClient,
            )
            api_key = os.getenv("WORLDMONITOR_API_KEY")
            if not api_key:
                raise ValueError(
                    "Set WORLDMONITOR_API_KEY in the environment; never put it in YAML"
                )
            boundary = WorldMonitorBoundary(
                WorldMonitorMCPClient(api_key), config.research.evidence_directory,
            )
            definitions = boundary.discover_tools()
            discovered_at = datetime.now(timezone.utc)
            catalog_hash = boundary.catalog_hash
            if not catalog_hash:
                raise RuntimeError("World Monitor discovery did not produce a catalog hash")
            payload = {
                "provider": "worldmonitor",
                "catalog_hash": catalog_hash,
                "rules_hash": config.research.rules_hash(),
                "discovered_at_utc": discovered_at.isoformat(),
                "tools": [item.model_dump(mode="json") for item in definitions],
            }
            database.append(
                "research_tool_catalog",
                f"worldmonitor-catalog-{catalog_hash}",
                payload,
                discovered_at,
            )
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(
                f"Discovered {len(definitions)} World Monitor tools. "
                f"Schema report saved to {output}"
            )
            print(
                "Review the catalog, then copy catalog_hash and rules_hash into "
                "research.approval to authorise demo submissions. "
                f"catalog_hash={catalog_hash} rules_hash={payload['rules_hash']}"
            )
            return 0
        if args.command == "collect-research":
            from refactored_engine.config.models import ResearchToolConfig
            from refactored_engine.research.scheduler import WorldMonitorScheduler
            from refactored_engine.research.worldmonitor import (
                WorldMonitorBoundary, WorldMonitorMCPClient,
            )
            api_key = os.getenv("WORLDMONITOR_API_KEY")
            if not api_key:
                raise ValueError(
                    "Set WORLDMONITOR_API_KEY in the environment; never put it in YAML"
                )
            research_config = config.research
            if args.tool:
                if research_config.tools:
                    raise ValueError(
                        "Use either the validated research.tools plan or --tool overrides, not both"
                    )
                arguments = json.loads(args.arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("--arguments must be a JSON object")
                research_config = research_config.model_copy(update={
                    "tools": [
                        ResearchToolConfig(
                            name=tool_name,
                            arguments=arguments,
                            required=True,
                            poll_minutes=research_config.maximum_age_minutes,
                            ttl_minutes=research_config.maximum_age_minutes,
                        )
                        for tool_name in args.tool
                    ]
                })
            if not research_config.tools:
                raise ValueError(
                    "No World Monitor collection plan exists; add research.tools or pass --tool"
                )
            scheduler = WorldMonitorScheduler(
                WorldMonitorBoundary(
                    WorldMonitorMCPClient(api_key),
                    research_config.evidence_directory,
                ),
                database,
                research_config,
            )
            if args.watch:
                interrupted = False
                latest = {"failed": 0, "required_tools_fresh": False}

                def show(result):
                    latest.clear()
                    latest.update(result)
                    print(json.dumps(result, indent=2, default=str), flush=True)

                try:
                    scheduler.run_forever(
                        lambda: interrupted,
                        max_cycles=args.max_cycles,
                        on_result=show,
                    )
                except KeyboardInterrupt:
                    interrupted = True
                    print("World Monitor collection stop requested.")
                return 1 if latest.get("failed") or not latest.get("required_tools_fresh") else 0
            result = scheduler.run_once(force=args.force)
            print(json.dumps(result, indent=2, default=str))
            return 1 if result.get("failed") or not result.get("required_tools_fresh") else 0
    except Exception as error:
        print(f"Command failed safely: {error}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
