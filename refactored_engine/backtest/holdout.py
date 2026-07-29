from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from refactored_engine.persistence.database import Database


def claim_holdout_access(
    database: Database,
    *,
    input_sha256: str,
    config_sha256: str,
    label: str,
    acknowledge_reuse: bool,
) -> dict[str, object]:
    if not label.strip():
        raise ValueError("A non-empty holdout label is required")
    identity = hashlib.sha256(
        json.dumps(
            {"input_sha256": input_sha256, "label": label},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    previous = [
        row for row in database.records("holdout_access")
        if row["payload"].get("holdout_identity") == identity
    ]
    if previous and not acknowledge_reuse:
        raise RuntimeError(
            "This final holdout was already accessed. Use --acknowledge-reuse "
            "only to record a deliberate contaminated rerun."
        )
    access_number = len(previous) + 1
    accessed_at = datetime.now(timezone.utc)
    record = {
        "holdout_identity": identity,
        "label": label,
        "input_sha256": input_sha256,
        "config_sha256": config_sha256,
        "access_number": access_number,
        "reused": bool(previous),
        "acknowledged_reuse": acknowledge_reuse,
        "accessed_at_utc": accessed_at.isoformat(),
    }
    if not database.append(
        "holdout_access",
        f"holdout-access-{identity[:24]}-{access_number}",
        record,
        accessed_at,
    ):
        raise RuntimeError("Holdout access could not be persisted")
    return record
