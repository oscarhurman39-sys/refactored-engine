import json

from refactored_engine.cli import build_parser, main
from refactored_engine.persistence.database import Database
from refactored_engine.research import worldmonitor


def test_validation_lab_command_is_available_with_safe_defaults():
    args = build_parser().parse_args([
        "experiment",
        "--config", "config/replay.yaml",
        "--input", "data/xauusd-hourly.csv",
        "--kind", "validation-lab",
    ])
    assert args.kind == "validation-lab"
    assert args.train_bars >= 401
    assert args.iterations == 2000
    assert args.seed is None


def test_gap_scenarios_remain_explicit_cli_input():
    args = build_parser().parse_args([
        "experiment",
        "--config", "config/replay.yaml",
        "--input", "data/xauusd-hourly.csv",
        "--kind", "data-quality",
        "--gaps", "500:-1000,750:1500",
    ])
    assert args.gaps == "500:-1000,750:1500"


def test_final_holdout_command_records_label_and_requires_explicit_reuse_flag():
    args = build_parser().parse_args([
        "experiment",
        "--config", "config/replay.yaml",
        "--input", "data/xauusd-hourly.csv",
        "--kind", "holdout",
        "--holdout-bars", "240",
        "--holdout-label", "final-2026",
        "--acknowledge-reuse",
    ])
    assert args.holdout_bars == 240
    assert args.holdout_label == "final-2026"
    assert args.acknowledge_reuse is True


def test_replay_can_request_an_explicit_no_research_comparison():
    args = build_parser().parse_args([
        "replay",
        "--config", "config/replay.yaml",
        "--input", "data/xauusd-hourly.csv",
        "--compare-without-research",
    ])
    assert args.compare_without_research is True


def test_research_scheduler_command_supports_safe_one_shot_and_watch_controls():
    args = build_parser().parse_args([
        "collect-research",
        "--config", "config/research.yaml",
        "--force",
        "--watch",
        "--max-cycles", "2",
    ])
    assert args.tool is None
    assert args.force is True
    assert args.watch is True
    assert args.max_cycles == 2


def test_research_discovery_command_has_a_reviewable_schema_report():
    args = build_parser().parse_args([
        "discover-research",
        "--config", "config/research.yaml",
        "--output", "reports/tools.json",
    ])
    assert args.output == "reports/tools.json"


def test_research_discovery_writes_schema_and_audit_without_exposing_key(
    tmp_path, monkeypatch,
):
    class FakeDiscoveryClient:
        def __init__(self, api_key):
            assert api_key == "wm_test_never_write"

        def list_tools(self):
            return {"tools": [{
                "name": "get_market_data",
                "description": "read-only market cache",
                "inputSchema": {
                    "type": "object",
                    "properties": {"region": {"type": "string"}},
                    "required": ["region"],
                },
            }]}

    database_path = tmp_path / "discovery.db"
    config_path = tmp_path / "discovery.yaml"
    output_path = tmp_path / "tools.json"
    config_path.write_text(
        "mode: RESEARCH\n"
        "database:\n"
        f"  url: 'sqlite:///{database_path.as_posix()}'\n"
        "research:\n"
        "  enabled: true\n"
        f"  evidence_directory: '{(tmp_path / 'evidence').as_posix()}'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("WORLDMONITOR_API_KEY", "wm_test_never_write")
    monkeypatch.setattr(worldmonitor, "WorldMonitorMCPClient", FakeDiscoveryClient)

    exit_code = main([
        "discover-research", "--config", str(config_path),
        "--output", str(output_path),
    ])

    assert exit_code == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["tools"][0]["name"] == "get_market_data"
    assert "wm_test_never_write" not in output_path.read_text(encoding="utf-8")
    records = Database(f"sqlite:///{database_path}").records("research_tool_catalog")
    assert len(records) == 1
    assert "wm_test_never_write" not in json.dumps(records)


def test_emergency_drill_command_has_an_explicit_report_path():
    args = build_parser().parse_args([
        "emergency-drill",
        "--config", "config/paper.yaml",
        "--output", "reports/drill.json",
    ])
    assert args.output == "reports/drill.json"


def test_release_evidence_command_requires_test_evidence():
    args = build_parser().parse_args([
        "release-evidence",
        "--config", "config/paper.yaml",
        "--test-report", "reports/pytest.xml",
        "--dependency-audit-report", "reports/dependency-audit.json",
    ])
    assert args.test_report == "reports/pytest.xml"
    assert args.dependency_audit_report == "reports/dependency-audit.json"
