from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

from refactored_engine.persistence.database import Database
from refactored_engine.monitoring.security_scan import find_potential_secrets


def build_release_evidence(
    *,
    config_path: Path,
    database: Database,
    test_report: Path,
    dependency_audit_report: Path,
    reports_directory: Path,
    output: Path,
) -> dict[str, object]:
    root = Path(__file__).resolve().parents[2]
    tests = _junit_summary(test_report)
    dependency_audit = _dependency_audit_summary(dependency_audit_report)
    findings = find_potential_secrets(root)
    records = database.records()
    counts = Counter(item["record_type"] for item in records)
    artifacts = []
    if reports_directory.exists():
        for path in sorted(reports_directory.glob("*.json")):
            if path.resolve() == output.resolve():
                continue
            artifacts.append({
                "path": str(path),
                "sha256": _file_hash(path),
                "bytes": path.stat().st_size,
            })
    commit = _git(root, ["rev-parse", "HEAD"]) or "unavailable"
    dirty = bool(_git(root, ["status", "--porcelain"]))
    blocked = (
        tests["status"] != "PASS"
        or dependency_audit["status"] != "PASS"
        or bool(findings)
        or not database.writable()
    )
    report = {
        "schema_version": "1.0",
        "status": "BLOCKED" if blocked else "REVIEW_REQUIRED",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "path": str(config_path),
            "sha256": _file_hash(config_path),
        },
        "code": {"git_commit": commit, "working_tree_dirty": dirty},
        "tests": tests,
        "dependency_audit": dependency_audit,
        "secret_pattern_check": {
            "status": "PASS" if not findings else "FAIL",
            "finding_count": len(findings),
            # Suspected values are never copied into the bundle.
            "locations": [
                {"path": str(item.path), "line": item.line, "rule": item.rule}
                for item in findings
            ],
        },
        "audit_record_counts": dict(sorted(counts.items())),
        "report_artifacts": artifacts,
        "live_trading": "LOCKED",
        "unresolved_limitations": [
            "No real-money account, credential, order, or live-release manifest was used.",
            "MT5 behavior is fake-terminal tested but still requires selected-demo-broker certification.",
            "World Monitor needs prospective provider observations and human-reviewed warning thresholds.",
            "A positive replay result cannot prove future profitability.",
            "An independent safety review is required before any separate LIVE-capability change.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _junit_summary(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {
            "status": "MISSING",
            "path": str(path),
            "tests": 0,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "time_seconds": 0,
        }
    root = ElementTree.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    values = {
        key: sum(float(item.attrib.get(key, 0)) for item in suites)
        for key in ("tests", "failures", "errors", "skipped", "time")
    }
    failures = int(values["failures"])
    errors = int(values["errors"])
    return {
        "status": "PASS" if not failures and not errors and values["tests"] else "FAIL",
        "path": str(path),
        "sha256": _file_hash(path),
        "tests": int(values["tests"]),
        "failures": failures,
        "errors": errors,
        "skipped": int(values["skipped"]),
        "time_seconds": values["time"],
    }


def _dependency_audit_summary(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"status": "MISSING", "path": str(path), "vulnerability_count": 0}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        dependencies = payload.get("dependencies", []) if isinstance(payload, dict) else payload
        vulnerabilities = sum(
            len(item.get("vulns", []))
            for item in dependencies
            if isinstance(item, dict)
        )
    except (OSError, json.JSONDecodeError, TypeError) as error:
        return {
            "status": "INVALID",
            "path": str(path),
            "error_type": type(error).__name__,
            "vulnerability_count": 0,
        }
    return {
        "status": "PASS" if vulnerabilities == 0 else "FAIL",
        "path": str(path),
        "sha256": _file_hash(path),
        "dependency_count": len(dependencies),
        "vulnerability_count": vulnerabilities,
    }


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(root: Path, arguments: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=root, capture_output=True, text=True, check=False,
        )
    except OSError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""
