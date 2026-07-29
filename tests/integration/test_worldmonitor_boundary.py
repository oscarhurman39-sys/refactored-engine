import json
from pathlib import Path

from refactored_engine.research.worldmonitor import WorldMonitorBoundary, WorldMonitorMCPClient


class FlakyClient:
    def __init__(self):
        self.calls = 0

    def list_tools(self):
        return {"tools": ["get_market_data"]}

    def call_tool(self, name, **arguments):
        self.calls += 1
        if self.calls == 1:
            raise ConnectionError("temporary failure")
        return {"content": [{"type": "text", "text": json.dumps({
            "cached_at": "2026-07-29T12:00:00Z", "stale": False,
            "tool": name, "arguments": arguments,
        })}]}


def test_collection_retries_then_stores_raw_evidence(tmp_path):
    client = FlakyClient()
    boundary = WorldMonitorBoundary(client, tmp_path)
    evidence = boundary.collect("get_market_data", {"symbol": "XAUUSD"}, retry_delay_seconds=0)
    assert client.calls == 2
    assert evidence.retry_count == 1
    assert evidence.request_time_utc <= evidence.response_time_utc
    raw = Path(evidence.raw_payload_location).read_text(encoding="utf-8")
    assert "XAUUSD" in raw


def test_collection_failure_is_bounded(tmp_path):
    class BrokenClient:
        def call_tool(self, name, **arguments):
            raise RuntimeError("offline")
    boundary = WorldMonitorBoundary(BrokenClient(), tmp_path)
    try:
        boundary.collect("get_market_data", {}, max_attempts=2, retry_delay_seconds=0)
    except RuntimeError as error:
        assert "2 attempts" in str(error)
    else:
        raise AssertionError("bounded collection should fail")


def test_discovery_validates_required_and_unknown_arguments(tmp_path):
    class CatalogClient:
        def list_tools(self):
            return {"tools": [{
                "name": "get_market_data",
                "inputSchema": {
                    "type": "object",
                    "properties": {"region": {"type": "string"}},
                    "required": ["region"],
                    "additionalProperties": False,
                },
            }]}

    boundary = WorldMonitorBoundary(CatalogClient(), tmp_path)
    catalog = boundary.discover_tools()
    assert catalog[0].name == "get_market_data"
    try:
        boundary.validate_request("get_market_data", {"unexpected": True})
    except ValueError as error:
        assert "(required)" in str(error)
    else:
        raise AssertionError("invalid discovered-tool arguments must be rejected")


def test_discovered_schema_validates_nested_arrays_and_constraints(tmp_path):
    class CatalogClient:
        def list_tools(self):
            return {"tools": [{
                "name": "get_news_intelligence",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "filters": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "topic": {"type": "string", "minLength": 3},
                                },
                                "required": ["topic"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["filters"],
                    "additionalProperties": False,
                },
            }]}

    boundary = WorldMonitorBoundary(CatalogClient(), tmp_path)
    boundary.discover_tools()
    boundary.validate_request(
        "get_news_intelligence", {"filters": [{"topic": "gold"}]},
    )
    try:
        boundary.validate_request(
            "get_news_intelligence", {"filters": [{"topic": "x"}]},
        )
    except ValueError as error:
        assert "filters.0.topic" in str(error)
        assert "(minLength)" in str(error)
    else:
        raise AssertionError("nested discovered-tool constraints must be enforced")


def test_missing_provider_freshness_is_never_treated_as_permission(tmp_path):
    class NoFreshnessClient:
        def call_tool(self, name, **arguments):
            return {"content": [{"type": "text", "text": '{"data":{"price":2300}}'}]}

    evidence = WorldMonitorBoundary(NoFreshnessClient(), tmp_path).collect(
        "get_market_data", {}, max_attempts=1,
    )
    assert evidence.is_stale is True


def test_documented_mcp_client_uses_tools_call_and_key_header_without_bearer():
    captured = {}

    def transport(payload, headers, timeout):
        captured.update(payload=payload, headers=dict(headers), timeout=timeout)
        return {"jsonrpc": "2.0", "id": payload["id"], "result": {"content": []}}

    client = WorldMonitorMCPClient("wm_test_key", transport=transport)
    client.call_tool("get_market_data", jmespath="data")
    assert captured["payload"]["method"] == "tools/call"
    assert captured["payload"]["params"]["arguments"] == {"jmespath": "data"}
    assert captured["headers"]["X-WorldMonitor-Key"] == "wm_test_key"
    assert "Authorization" not in captured["headers"]
