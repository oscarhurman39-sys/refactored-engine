from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for

from refactored_engine.domain.models import ResearchEvidence, ResearchToolDefinition


class WorldMonitorCollectionError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        attempts: int,
        request_time: datetime,
        response_time: datetime,
        cause_type: str,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.request_time = request_time
        self.response_time = response_time
        self.cause_type = cause_type


class WorldMonitorMCPClient:
    """Small synchronous client for World Monitor's documented MCP endpoint."""

    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = "https://worldmonitor.app/mcp",
        timeout_seconds: float = 15,
        transport: Callable[[dict[str, Any], Mapping[str, str], float], dict[str, Any]] | None = None,
    ) -> None:
        if not api_key:
            raise RuntimeError("WORLDMONITOR_API_KEY is required for World Monitor collection")
        self._api_key = api_key
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self._transport = transport or self._post_json
        self._request_id = 0

    def list_tools(self) -> dict[str, Any]:
        return self._rpc("tools/list", {})

    def call_tool(self, name: str, **arguments: Any) -> dict[str, Any]:
        return self._rpc("tools/call", {"name": name, "arguments": arguments})

    def describe_tool(self, name: str) -> dict[str, Any]:
        return self.call_tool("describe_tool", tool_name=name)

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._request_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            "params": params,
        }
        headers = {
            "X-WorldMonitor-Key": self._api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "refactored-engine/0.1 worldmonitor-read-only",
        }
        response = self._transport(payload, headers, self.timeout_seconds)
        if not isinstance(response, dict):
            raise RuntimeError("World Monitor returned a non-object JSON-RPC response")
        if response.get("error"):
            error = response["error"]
            raise RuntimeError(
                f"World Monitor JSON-RPC error {error.get('code')}: {error.get('message')}"
            )
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("World Monitor JSON-RPC response has no object result")
        return result

    def _post_json(
        self, payload: dict[str, Any], headers: Mapping[str, str], timeout: float
    ) -> dict[str, Any]:
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            headers=dict(headers),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"World Monitor HTTP {error.code}: {body}") from error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise RuntimeError(f"World Monitor transport failed: {type(error).__name__}") from error


class WorldMonitorBoundary:
    """Read-only World Monitor adapter that stores raw evidence before interpretation."""

    def __init__(
        self,
        client: Any,
        evidence_directory: str | Path,
        *,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.directory = Path(evidence_directory)
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep
        self.tool_catalog: dict[str, ResearchToolDefinition] = {}
        self.catalog_hash: str | None = None

    def discover_tools(self) -> list[ResearchToolDefinition]:
        discovered_at = self._utc_now()
        raw = self.client.list_tools()
        items = raw.get("tools", raw) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise RuntimeError("World Monitor tools/list returned an invalid catalog")
        normalized: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, str):
                normalized.append({
                    "name": item,
                    "description": "",
                    "input_schema": {"type": "object", "additionalProperties": True},
                })
                continue
            if not isinstance(item, dict) or not item.get("name"):
                raise RuntimeError("World Monitor tool catalog contains an unnamed tool")
            schema = item.get("inputSchema", item.get("input_schema", {"type": "object"}))
            if not isinstance(schema, dict):
                raise RuntimeError(f"World Monitor tool {item['name']} has an invalid input schema")
            normalized.append({
                "name": str(item["name"]),
                "description": str(item.get("description", "")),
                "input_schema": schema,
            })
        names = [item["name"] for item in normalized]
        if len(set(names)) != len(names):
            raise RuntimeError("World Monitor tool catalog contains duplicate names")
        catalog_hash = self._hash(normalized)
        definitions = [
            ResearchToolDefinition(
                name=item["name"],
                description=item["description"],
                input_schema=item["input_schema"],
                discovered_at_utc=discovered_at,
                catalog_hash=catalog_hash,
            )
            for item in normalized
        ]
        self.tool_catalog = {item.name: item for item in definitions}
        self.catalog_hash = catalog_hash
        return definitions

    def validate_request(self, tool_name: str, arguments: dict[str, Any]) -> None:
        definition = self.tool_catalog.get(tool_name)
        if definition is None:
            raise ValueError(f"Configured World Monitor tool was not discovered: {tool_name}")
        _validate_json_schema(arguments, definition.input_schema, tool_name)

    def collect(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        ttl_minutes: int = 120,
        max_attempts: int = 3,
        retry_delay_seconds: float = 1,
    ) -> ResearchEvidence:
        if max_attempts < 1 or max_attempts > 5:
            raise ValueError("max_attempts must be between 1 and 5")
        if ttl_minutes < 1:
            raise ValueError("ttl_minutes must be positive")
        if self.tool_catalog:
            self.validate_request(tool_name, arguments)
        request_time = self._utc_now()
        result = None
        last_error: Exception | None = None
        attempts = 0
        while attempts < max_attempts:
            attempts += 1
            try:
                result = self.client.call_tool(tool_name, **arguments)
                if isinstance(result, dict) and result.get("isError") is True:
                    raise RuntimeError(
                        f"World Monitor tool-level error: {self._error_text(result)}"
                    )
                break
            except Exception as error:
                last_error = error
                result = None
                if attempts < max_attempts:
                    delay = min(30.0, retry_delay_seconds * (2 ** (attempts - 1)))
                    self._sleep(delay)
        if result is None:
            response_time = self._utc_now()
            cause_type = type(last_error).__name__ if last_error else "UnknownError"
            raise WorldMonitorCollectionError(
                f"World Monitor collection failed after {attempts} attempts: {cause_type}",
                attempts=attempts,
                request_time=request_time,
                response_time=response_time,
                cause_type=cause_type,
            ) from last_error

        collected = self._utc_now()
        payload = self._unwrap(result)
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), default=str,
        ).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        self.directory.mkdir(parents=True, exist_ok=True)
        safe_tool = "".join(character if character.isalnum() else "-" for character in tool_name)
        location = self.directory / f"{safe_tool}-{digest}.json"
        self._write_immutable(location, canonical)

        raw_observed = payload.get("cached_at") or payload.get("observed_at")
        freshness_missing = raw_observed is None
        observed_at = collected if freshness_missing else _parse_provider_time(raw_observed)
        provider_stale = payload.get("stale") is True
        clock_invalid = observed_at > collected + timedelta(minutes=5)
        expires_at = min(
            observed_at + timedelta(minutes=ttl_minutes),
            collected + timedelta(minutes=ttl_minutes),
        )
        evidence_key = {
            "provider": "worldmonitor",
            "tool_name": tool_name,
            "arguments": arguments,
            "observed_at": observed_at.isoformat(),
            "payload_sha256": digest,
        }
        evidence_id = f"evidence-{self._hash(evidence_key)[:32]}"
        return ResearchEvidence(
            evidence_id=evidence_id,
            provider="worldmonitor",
            provider_record_id=digest[:20],
            tool_name=tool_name,
            request_arguments=arguments,
            observed_at_utc=observed_at,
            collected_at_utc=collected,
            expires_at_utc=expires_at,
            is_stale=provider_stale or freshness_missing or clock_invalid or expires_at <= collected,
            raw_payload_hash=digest,
            raw_payload_location=str(location),
            summary=f"World Monitor raw snapshot from {tool_name}",
            request_time_utc=request_time,
            response_time_utc=collected,
            retry_count=attempts - 1,
            error=None,
        )

    @staticmethod
    def _unwrap(result: Any) -> dict[str, Any]:
        if isinstance(result, dict) and "content" in result:
            for block in result.get("content", []):
                if not isinstance(block, dict) or block.get("type") != "text":
                    continue
                try:
                    decoded = json.loads(block.get("text") or "{}")
                except (TypeError, json.JSONDecodeError) as error:
                    raise RuntimeError("World Monitor text content was not valid JSON") from error
                return decoded if isinstance(decoded, dict) else {"data": decoded}
            raise RuntimeError("World Monitor result contained no JSON text block")
        if isinstance(result, dict):
            return result
        raise RuntimeError("World Monitor result was not a JSON object")

    @staticmethod
    def _error_text(result: dict[str, Any]) -> str:
        for block in result.get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                return str(block.get("text", "unknown error"))[:500]
        return "unknown error"

    @staticmethod
    def _hash(value: Any) -> str:
        canonical = json.dumps(
            value, sort_keys=True, separators=(",", ":"), default=str,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def _write_immutable(path: Path, payload: bytes) -> None:
        if path.exists():
            if path.read_bytes() != payload:
                raise RuntimeError(f"Immutable evidence hash collision at {path}")
            return
        temporary = path.with_suffix(f".tmp-{os.getpid()}")
        temporary.write_bytes(payload)
        os.replace(temporary, path)

    def _utc_now(self) -> datetime:
        current = self._now()
        if current.tzinfo is None:
            raise RuntimeError("World Monitor clock must return a timezone-aware timestamp")
        return current.astimezone(timezone.utc)


def _parse_provider_time(value: Any) -> datetime:
    if isinstance(value, (int, float, Decimal)):
        numeric = float(value)
        if numeric > 10_000_000_000:
            numeric /= 1000
        return datetime.fromtimestamp(numeric, tz=timezone.utc)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise RuntimeError("World Monitor provider timestamp has no timezone")
    return parsed.astimezone(timezone.utc)


def _validate_json_schema(
    arguments: dict[str, Any], schema: dict[str, Any], tool_name: str
) -> None:
    if not isinstance(arguments, dict):
        raise ValueError(f"Arguments for {tool_name} must be an object")
    try:
        validator_class = validator_for(schema)
        validator_class.check_schema(schema)
    except SchemaError as error:
        raise ValueError(
            f"World Monitor published an invalid input schema for {tool_name}"
        ) from error
    errors = sorted(
        validator_class(schema).iter_errors(arguments),
        key=lambda error: [str(part) for part in error.absolute_path],
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "arguments"
        # Avoid echoing the supplied value: configuration errors are user-facing
        # and request arguments must never become an accidental secret channel.
        raise ValueError(
            f"Arguments for {tool_name} fail discovered schema at {location} "
            f"({error.validator})"
        )
