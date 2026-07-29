from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class LiveManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    approved_account_id: str
    instrument: str
    policy_version: str
    strategy_version: str
    code_commit: str
    expires_at_utc: datetime
    payload_sha256: str


def canonical_manifest_hash(payload: dict[str, object]) -> str:
    unsigned = {key: value for key, value in payload.items() if key != "payload_sha256"}
    return hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def verify_live_lock(*, manifest_path: Path | None, expected_account_id: str | None,
                     policy_version: str, strategy_version: str, code_commit: str,
                     environment_value: str, confirmation_code_env: str,
                     reconciliation_ok: bool, emergency_stop_active: bool,
                     database_writable: bool, health_green: bool) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if os.getenv("REFACTORED_ENGINE_ENABLE_LIVE") != environment_value:
        reasons.append("LIVE_ENVIRONMENT_LOCKED")
    if not os.getenv(confirmation_code_env):
        reasons.append("LIVE_CONFIRMATION_MISSING")
    if manifest_path is None or not manifest_path.exists():
        return False, reasons + ["LIVE_MANIFEST_MISSING"]
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = LiveManifest.model_validate(payload)
    if canonical_manifest_hash(payload) != manifest.payload_sha256:
        reasons.append("LIVE_MANIFEST_HASH_INVALID")
    if manifest.expires_at_utc <= datetime.now(timezone.utc):
        reasons.append("LIVE_MANIFEST_EXPIRED")
    if manifest.approved_account_id != expected_account_id:
        reasons.append("LIVE_ACCOUNT_MISMATCH")
    if manifest.instrument != "XAUUSD":
        reasons.append("LIVE_INSTRUMENT_NOT_PERMITTED")
    if manifest.policy_version != policy_version:
        reasons.append("LIVE_POLICY_MISMATCH")
    if manifest.strategy_version != strategy_version:
        reasons.append("LIVE_STRATEGY_MISMATCH")
    if manifest.code_commit != code_commit:
        reasons.append("LIVE_COMMIT_MISMATCH")
    if not reconciliation_ok:
        reasons.append("LIVE_RECONCILIATION_FAILED")
    if emergency_stop_active:
        reasons.append("EMERGENCY_STOP_ACTIVE")
    if not database_writable:
        reasons.append("DATABASE_UNAVAILABLE")
    if not health_green:
        reasons.append("HEALTH_NOT_GREEN")
    return not reasons, reasons
