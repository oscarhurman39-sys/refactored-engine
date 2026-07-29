import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from evidence_store import EvidenceStore
from research_gate import ResearchRiskGate
from research_models import EvidenceItem, ResearchSignal
from worldmonitor_research import WorldMonitorResearchClient


def make_signal(**overrides):
    defaults = {
        "signal_id": "signal-1",
        "ticker": "SPY",
        "as_of": "2026-01-02T00:00:00Z",
        "expires_at": "2026-01-04T00:00:00Z",
        "direction": "bearish",
        "confidence": 0.8,
        "risk_multiplier": 0.5,
        "horizon_days": 1,
        "evidence": [EvidenceItem(
            source="worldmonitor", source_id="wm-1", evidence_type="market",
            observed_at="2026-01-02T00:00:00Z",
        )],
    }
    defaults.update(overrides)
    return ResearchSignal(**defaults)


class ResearchGateTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"])

    def test_gate_never_creates_exposure(self):
        positions = pd.Series(0.0, index=self.index)
        result = ResearchRiskGate().apply(positions, [make_signal()], "SPY")
        self.assertTrue((result == 0).all())

    def test_conflicting_research_reduces_only_while_active(self):
        positions = pd.Series(1.0, index=self.index)
        result = ResearchRiskGate().apply(positions, [make_signal()], "SPY")
        self.assertEqual(result.tolist(), [1.0, 0.25, 0.25, 1.0])

    def test_stale_evidence_vetoes_position(self):
        stale = EvidenceItem(
            source="worldmonitor", source_id="wm-stale", evidence_type="market",
            observed_at="2026-01-02T00:00:00Z", stale=True,
        )
        positions = pd.Series(1.0, index=self.index)
        result = ResearchRiskGate().apply(positions, [make_signal(evidence=[stale])], "SPY")
        self.assertEqual(result.iloc[1], 0.0)

    def test_store_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EvidenceStore(str(Path(directory) / "signals.jsonl"))
            store.append(make_signal())
            loaded = store.load("spy")
            self.assertEqual(loaded[0].signal_id, "signal-1")


class FakeWorldMonitorClient:
    def call_tool(self, name, **arguments):
        payload = {"cached_at": "2026-01-02T12:00:00Z", "stale": False, "data": arguments}
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}

    def list_tools(self):
        return {"tools": []}


class WorldMonitorAdapterTests(unittest.TestCase):
    def test_mcp_content_is_unwrapped_and_timestamped(self):
        client = WorldMonitorResearchClient(client=FakeWorldMonitorClient())
        evidence = client.collect_evidence([
            {"tool": "get_market_data", "arguments": {"limit": 1}}
        ])
        self.assertEqual(evidence[0].observed_at, "2026-01-02T12:00:00Z")
        self.assertEqual(evidence[0].payload["data"], {"limit": 1})


if __name__ == "__main__":
    unittest.main()

