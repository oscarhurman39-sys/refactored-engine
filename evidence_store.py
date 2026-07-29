"""Append-only JSONL storage for point-in-time research signals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from research_models import ResearchSignal, parse_utc


class EvidenceStore:
    def __init__(self, path: str = "data/research_signals.jsonl") -> None:
        self.path = Path(path)

    def append(self, signal: ResearchSignal) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(signal.to_dict(), separators=(",", ":"), sort_keys=True))
            handle.write("\n")

    def load(self, ticker: Optional[str] = None) -> List[ResearchSignal]:
        if not self.path.exists():
            return []
        signals: List[ResearchSignal] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    signal = ResearchSignal.from_dict(json.loads(line))
                except (TypeError, ValueError, json.JSONDecodeError) as error:
                    raise ValueError(f"Invalid research record on line {line_number}: {error}") from error
                if ticker is None or signal.ticker.upper() == ticker.upper():
                    signals.append(signal)
        return sorted(signals, key=lambda item: parse_utc(item.as_of))

    def append_many(self, signals: Iterable[ResearchSignal]) -> None:
        for signal in signals:
            self.append(signal)

