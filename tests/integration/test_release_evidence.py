import json

from refactored_engine.monitoring.release_evidence import build_release_evidence
from refactored_engine.persistence.database import Database


def test_release_bundle_hashes_inputs_and_never_claims_live_readiness(tmp_path):
    config = tmp_path / "paper.yaml"
    config.write_text("mode: PAPER\n", encoding="utf-8")
    test_report = tmp_path / "pytest.xml"
    test_report.write_text(
        '<testsuites><testsuite tests="12" failures="0" errors="0" '
        'skipped="1" time="1.25" /></testsuites>',
        encoding="utf-8",
    )
    dependency_audit = tmp_path / "dependency-audit.json"
    dependency_audit.write_text(
        '{"dependencies":[{"name":"pydantic","version":"2", "vulns":[]}]}',
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "replay.json").write_text('{"manifest":"test"}', encoding="utf-8")
    database = Database(f"sqlite:///{tmp_path / 'release.db'}")
    database.initialize()
    database.append("risk_decision", "risk-1", {"status": "SYSTEM_BLOCKED"})
    output = reports / "release-evidence.json"

    result = build_release_evidence(
        config_path=config,
        database=database,
        test_report=test_report,
        dependency_audit_report=dependency_audit,
        reports_directory=reports,
        output=output,
    )

    assert result["status"] == "REVIEW_REQUIRED"
    assert result["tests"]["status"] == "PASS"
    assert result["tests"]["tests"] == 12
    assert result["dependency_audit"]["status"] == "PASS"
    assert result["live_trading"] == "LOCKED"
    assert result["audit_record_counts"]["risk_decision"] == 1
    assert result["report_artifacts"][0]["sha256"]
    serialized = json.dumps(result)
    assert "mode: PAPER" not in serialized
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "REVIEW_REQUIRED"
