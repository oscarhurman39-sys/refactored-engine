from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from refactored_engine.config.models import ResearchConfig, ResearchToolConfig
from refactored_engine.domain.models import ResearchCollectionEvent
from refactored_engine.persistence.database import Database
from .approval import SCHEDULER_STATE_KEY, PolicyApprovalVerifier
from .policy import DeterministicWarningPolicy
from .repository import ResearchRepository, ResearchSnapshot
from .worldmonitor import WorldMonitorBoundary, WorldMonitorCollectionError


class WorldMonitorScheduler:
    STATE_KEY = SCHEDULER_STATE_KEY

    def __init__(
        self,
        boundary: WorldMonitorBoundary,
        database: Database,
        config: ResearchConfig,
        *,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.boundary = boundary
        self.database = database
        self.config = config
        self.repository = ResearchRepository(database)
        self.policy = DeterministicWarningPolicy(config)
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep
        self.state = database.get_state(self.STATE_KEY) or {"tools": {}, "last_run_utc": None}

    def run_once(self, *, force: bool = False) -> dict[str, Any]:
        started = self._utc_now()
        collected = 0
        failed = 0
        warnings_created = 0
        try:
            definitions = self.boundary.discover_tools()
        except Exception as error:
            ended = self._utc_now()
            snapshot = self.repository.snapshot(ended, self.config)
            result = {
                "started_at_utc": started.isoformat(),
                "completed_at_utc": ended.isoformat(),
                "catalog_hash": None,
                "collected": 0,
                "failed": len(self.config.tools),
                "warnings_created": 0,
                "required_tools_fresh": snapshot.required_tools_fresh,
                "active_multiplier": snapshot.active_multiplier,
                "tool_status": snapshot.tool_status,
                "discovery_error_type": type(error).__name__,
                "discovery_error": "World Monitor tool discovery failed; no calls were attempted",
            }
            self.state["last_run_utc"] = ended.isoformat()
            self.state["last_discovery_error"] = result["discovery_error"]
            self.database.put_state(self.STATE_KEY, self.state)
            self.database.append(
                "research_scheduler_run",
                f"worldmonitor-run-{self._hash(result)[:32]}",
                result,
                ended,
            )
            return result
        catalog_hash = self.boundary.catalog_hash or self._hash([])
        self.state["last_catalog_hash"] = catalog_hash
        self.state["last_catalog_discovered_at_utc"] = started.isoformat()
        self.database.append(
            "research_tool_catalog",
            f"worldmonitor-catalog-{catalog_hash}",
            {
                "provider": "worldmonitor",
                "catalog_hash": catalog_hash,
                "discovered_at_utc": started.isoformat(),
                "tools": [item.model_dump(mode="json") for item in definitions],
            },
            started,
        )
        for plan in self.config.tools:
            if not force and not self._is_due(plan, started):
                continue
            try:
                self.boundary.validate_request(plan.name, plan.arguments)
                evidence = self.boundary.collect(
                    plan.name,
                    plan.arguments,
                    ttl_minutes=plan.ttl_minutes,
                    max_attempts=self.config.maximum_attempts,
                    retry_delay_seconds=float(self.config.initial_retry_seconds),
                )
                # This append is deliberately before warning interpretation.
                self.repository.append_evidence(evidence)
                event = ResearchCollectionEvent(
                    event_id=self._event_id(plan.name, evidence.response_time_utc, "SUCCESS"),
                    provider="worldmonitor",
                    tool_name=plan.name,
                    request_arguments=plan.arguments,
                    request_time_utc=evidence.request_time_utc or started,
                    response_time_utc=evidence.response_time_utc or started,
                    status="SUCCESS",
                    retry_count=evidence.retry_count,
                    evidence_id=evidence.evidence_id,
                    response_hash=evidence.raw_payload_hash,
                )
                self.repository.append_collection_event(event)
                for warning in self.policy.evaluate(evidence, evidence.collected_at_utc):
                    if self.repository.append_warning(warning):
                        warnings_created += 1
                self._record_success(plan, evidence.collected_at_utc)
                collected += 1
            except WorldMonitorCollectionError as error:
                event = ResearchCollectionEvent(
                    event_id=self._event_id(plan.name, error.response_time, "ERROR"),
                    provider="worldmonitor",
                    tool_name=plan.name,
                    request_arguments=plan.arguments,
                    request_time_utc=error.request_time,
                    response_time_utc=error.response_time,
                    status="ERROR",
                    retry_count=max(error.attempts - 1, 0),
                    error_type=error.cause_type,
                    error_message=str(error),
                )
                self.repository.append_collection_event(event)
                self._record_failure(plan, error.response_time, str(error))
                failed += 1
            except Exception as error:
                ended = self._utc_now()
                event = ResearchCollectionEvent(
                    event_id=self._event_id(plan.name, ended, "ERROR"),
                    provider="worldmonitor",
                    tool_name=plan.name,
                    request_arguments=plan.arguments,
                    request_time_utc=started,
                    response_time_utc=ended,
                    status="ERROR",
                    retry_count=0,
                    error_type=type(error).__name__,
                    error_message=f"Research validation or persistence failed: {type(error).__name__}",
                )
                self.repository.append_collection_event(event)
                self._record_failure(plan, ended, event.error_message or "research failure")
                failed += 1

        ended = self._utc_now()
        self.state["last_run_utc"] = ended.isoformat()
        self.database.put_state(self.STATE_KEY, self.state)
        snapshot = self.repository.snapshot(ended, self.config)
        result = {
            "started_at_utc": started.isoformat(),
            "completed_at_utc": ended.isoformat(),
            "catalog_hash": catalog_hash,
            "collected": collected,
            "failed": failed,
            "warnings_created": warnings_created,
            "required_tools_fresh": snapshot.required_tools_fresh,
            "active_multiplier": snapshot.active_multiplier,
            "tool_status": snapshot.tool_status,
        }
        if self.config.approval is not None:
            result["policy_approval"] = (
                PolicyApprovalVerifier(self.config, self.database).verify(ended).as_payload()
            )
        self.database.append(
            "research_scheduler_run",
            f"worldmonitor-run-{self._hash(result)[:32]}",
            result,
            ended,
        )
        return result

    def snapshot(self, as_of: datetime | None = None) -> ResearchSnapshot:
        return self.repository.snapshot(as_of or self._utc_now(), self.config)

    def run_forever(
        self,
        stop_requested: Callable[[], bool],
        *,
        max_cycles: int | None = None,
        on_result: Callable[[dict[str, Any]], None] | None = None,
    ) -> int:
        cycles = 0
        while not stop_requested() and (max_cycles is None or cycles < max_cycles):
            result = self.run_once()
            if on_result:
                on_result(result)
            cycles += 1
            if not stop_requested() and (max_cycles is None or cycles < max_cycles):
                self._sleep(self.config.collection_interval_seconds)
        return cycles

    def _is_due(self, plan: ResearchToolConfig, now: datetime) -> bool:
        state = self.state["tools"].get(plan.name, {})
        next_due = state.get("next_due_utc")
        return not next_due or datetime.fromisoformat(next_due) <= now

    def _record_success(self, plan: ResearchToolConfig, when: datetime) -> None:
        self.state["tools"][plan.name] = {
            "consecutive_failures": 0,
            "last_success_utc": when.isoformat(),
            "last_error": None,
            "next_due_utc": (when + timedelta(minutes=plan.poll_minutes)).isoformat(),
        }

    def _record_failure(self, plan: ResearchToolConfig, when: datetime, message: str) -> None:
        previous = self.state["tools"].get(plan.name, {})
        failures = int(previous.get("consecutive_failures", 0)) + 1
        backoff = min(
            self.config.maximum_backoff_minutes,
            plan.poll_minutes * (2 ** min(failures, 8)),
        )
        self.state["tools"][plan.name] = {
            "consecutive_failures": failures,
            "last_success_utc": previous.get("last_success_utc"),
            "last_error": message[:500],
            "next_due_utc": (when + timedelta(minutes=backoff)).isoformat(),
        }

    def _event_id(self, tool_name: str, when: datetime, status: str) -> str:
        return f"research-collection-{self._hash([tool_name, when.isoformat(), status])[:32]}"

    @staticmethod
    def _hash(value: Any) -> str:
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()

    def _utc_now(self) -> datetime:
        current = self._now()
        if current.tzinfo is None:
            raise RuntimeError("Research scheduler clock must return a timezone-aware timestamp")
        return current.astimezone(timezone.utc)
