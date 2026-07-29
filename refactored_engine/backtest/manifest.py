from __future__ import annotations

import hashlib
import json
import subprocess
from typing import Iterable

from refactored_engine.config.models import AppConfig
from refactored_engine.strategies.cautious_gold import Bar


def sha256_json(value: object) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def hash_bars(bars: Iterable[Bar]) -> str:
    return sha256_json([
        {
            "event_id": item.event_id,
            "completed_at_utc": item.completed_at_utc.isoformat(),
            "open": str(item.open), "high": str(item.high),
            "low": str(item.low), "close": str(item.close),
        }
        for item in bars
    ])


def hash_config(config: AppConfig) -> str:
    return sha256_json(config.model_dump(mode="json"))


def current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNKNOWN"
