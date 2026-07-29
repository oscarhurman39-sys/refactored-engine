from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from refactored_engine.persistence.database import Database
from refactored_engine.risk.emergency_stop import EmergencyStop


def run_emergency_drill(policy_version: str, output: Path) -> dict[str, object]:
    """Exercise persistent stop/reset state in an isolated temporary database."""
    started = datetime.now(timezone.utc)
    checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="refactored-engine-emergency-drill-") as directory:
        url = f"sqlite:///{(Path(directory) / 'drill.db').as_posix()}"
        try:
            first_database = Database(url)
            first_database.initialize()
            first = EmergencyStop(first_database, policy_version)
            activated = first.activate("emergency-drill", "isolated persistence rehearsal")
            checks["activation_is_active"] = activated.active

            restarted_database = Database(url)
            restarted_database.initialize()
            restarted = EmergencyStop(restarted_database, policy_version)
            checks["active_state_survives_restart"] = restarted.state().active
            try:
                restarted.reset("emergency-drill", "WRONG CONFIRMATION")
            except ValueError:
                checks["wrong_reset_confirmation_is_rejected"] = True
            else:
                checks["wrong_reset_confirmation_is_rejected"] = False
            reset = restarted.reset("emergency-drill", "RESET EMERGENCY STOP")
            checks["manual_reset_clears_active_state"] = not reset.active
            checks["audit_contains_activation_and_reset"] = (
                len(restarted_database.records("emergency_stop")) == 1
                and len(restarted_database.records("emergency_stop_reset")) == 1
            )
        finally:
            # SQLite file handles must be released before Windows removes the
            # isolated temporary directory.
            if "first_database" in locals():
                first_database.engine.dispose()
            if "restarted_database" in locals():
                restarted_database.engine.dispose()

    report = {
        "schema_version": "1.0",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "started_at_utc": started.isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy_version": policy_version,
        "checks": checks,
        "scope": "Isolated local persistence only; no market feed, MT5 terminal, account, or order was used.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
