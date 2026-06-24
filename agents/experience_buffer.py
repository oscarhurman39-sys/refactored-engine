"""
ExperienceBuffer — append-only JSONL log of agent cycle outcomes.

Each line is one cycle record:
    {ts, bot_id, cycle, observe: {...}, think: {...}, act: {...}, ...}

Used for:
  · Offline RL / policy gradient updates (replay buffer)
  · Drift diagnostics — feature distribution shift over time
  · Audit trail for paper trades

Files: data/experience/<bot_id>_<YYYY-MM-DD>.jsonl  (one per bot per day)
PAPER-ONLY: no real P&L is recorded, only simulation outcomes.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

_ROOT       = Path(__file__).parent.parent
_BUFFER_DIR = _ROOT / "data" / "experience"
_lock       = threading.Lock()


class ExperienceBuffer:

    @staticmethod
    def log(bot_id: str, experience: dict) -> None:
        """Append a cycle record to today's JSONL file. Thread-safe."""
        try:
            _BUFFER_DIR.mkdir(parents=True, exist_ok=True)
            date_str = datetime.utcnow().strftime("%Y-%m-%d")
            path     = _BUFFER_DIR / f"{bot_id}_{date_str}.jsonl"
            record   = {
                "ts":     datetime.utcnow().isoformat() + "Z",
                "bot_id": bot_id,
                **{k: _to_json(v) for k, v in experience.items()},
            }
            with _lock:
                with open(path, "a") as fh:
                    fh.write(json.dumps(record) + "\n")
        except Exception:
            pass  # buffer write failure must never crash the cycle

    @staticmethod
    def tail(bot_id: str, n: int = 20) -> list[dict]:
        """Return the last n records for a bot from today's buffer."""
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        path     = _BUFFER_DIR / f"{bot_id}_{date_str}.jsonl"
        if not path.exists():
            return []
        lines = path.read_text().splitlines()[-n:]
        out: list[dict] = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out

    @staticmethod
    def count(bot_id: str) -> int:
        """Count records written today for this bot."""
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        path     = _BUFFER_DIR / f"{bot_id}_{date_str}.jsonl"
        if not path.exists():
            return 0
        return sum(1 for _ in path.open())


def _to_json(v: Any) -> Any:
    """Coerce numpy / pandas types to JSON-serialisable Python."""
    try:
        import numpy as np
        if isinstance(v, np.integer): return int(v)
        if isinstance(v, np.floating): return float(v)
        if isinstance(v, np.ndarray): return v.tolist()
    except ImportError:
        pass
    if hasattr(v, "item"):   return v.item()
    if hasattr(v, "tolist"): return v.tolist()
    if isinstance(v, dict):  return {kk: _to_json(vv) for kk, vv in v.items()}
    if isinstance(v, (list, tuple)): return [_to_json(i) for i in v]
    return v
