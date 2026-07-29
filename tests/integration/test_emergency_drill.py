import json

from refactored_engine.monitoring.emergency_drill import run_emergency_drill


def test_isolated_emergency_drill_proves_restart_and_manual_reset(tmp_path):
    output = tmp_path / "emergency-drill.json"

    report = run_emergency_drill("cautious-v1", output)

    assert report["status"] == "PASS"
    assert all(report["checks"].values())
    assert "no market feed" in report["scope"].lower()
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "PASS"
