from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from refactored_engine.config.models import AppConfig
from refactored_engine.monitoring.health import HealthRegistry
from refactored_engine.monitoring.audit import AuditChainBuilder
from refactored_engine.persistence.database import Database
from refactored_engine.risk.emergency_stop import EmergencyStop
from refactored_engine.app.dashboard import DASHBOARD_HTML
from refactored_engine.domain.models import MarketObservation
from refactored_engine.research.repository import ResearchRepository
from refactored_engine.strategies.cautious_gold import Bar


class CompletedBarRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bar_event_id: str
    market_event_id: str
    completed_at_utc: datetime
    open: Decimal = Field(gt=0)
    high: Decimal = Field(gt=0)
    low: Decimal = Field(gt=0)
    close: Decimal = Field(gt=0)
    bid: Decimal = Field(gt=0)
    ask: Decimal = Field(gt=0)
    source: str
    source_sequence: str

    @model_validator(mode="after")
    def validate_prices(self):
        if self.ask < self.bid:
            raise ValueError("ask must be greater than or equal to bid")
        if self.low > min(self.open, self.close) or self.high < max(self.open, self.close) or self.low > self.high:
            raise ValueError("invalid completed-bar OHLC values")
        if self.completed_at_utc.tzinfo is None:
            raise ValueError("completed_at_utc must include a timezone")
        return self


def create_app(config: AppConfig, database: Database, health: HealthRegistry,
               emergency_stop: EmergencyStop, runtime=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        yield
        if runtime is not None and runtime.status()["running"]:
            runtime.shutdown()

    app = FastAPI(title="Refactored Engine Safety Console", lifespan=lifespan)
    research_repository = ResearchRepository(database)
    audit_chains = AuditChainBuilder(database)

    def research_status() -> dict:
        if not config.research.enabled:
            return {
                "enabled": False,
                "status": "DISABLED",
                "required_tools_fresh": True,
                "active_multiplier": "1",
                "tool_status": {},
                "active_warnings": [],
                "latest_errors": [],
                "last_scheduler_run": None,
            }
        try:
            snapshot = research_repository.snapshot(datetime.now(timezone.utc), config.research)
            errors = research_repository.latest_collection_errors(limit=10)
            status = (
                "BLOCKED" if not snapshot.required_tools_fresh
                else "REDUCED" if snapshot.active_multiplier != "1"
                else "HEALTHY"
            )
            return {
                "enabled": True,
                "status": status,
                "failure_policy": config.research.failure_policy,
                "required_tools_fresh": snapshot.required_tools_fresh,
                "active_multiplier": snapshot.active_multiplier,
                "tool_status": snapshot.tool_status,
                "active_warnings": [
                    {
                        "warning_id": item.warning_id,
                        "instrument": item.instrument,
                        "severity": item.severity,
                        "confidence": str(item.confidence),
                        "maximum_risk_multiplier": str(item.maximum_risk_multiplier),
                        "direction": item.direction,
                        "reason_codes": item.reason_codes,
                        "evidence_ids": item.evidence_ids,
                        "as_of_utc": item.as_of_utc.isoformat(),
                        "expires_at_utc": item.expires_at_utc.isoformat(),
                        "generator_name": item.generator_name,
                        "generator_version": item.generator_version,
                    }
                    for item in snapshot.warnings
                ],
                # Arguments and raw provider payloads are deliberately omitted.
                "latest_errors": [
                    {
                        "event_id": item.event_id,
                        "tool_name": item.tool_name,
                        "response_time_utc": item.response_time_utc.isoformat(),
                        "error_type": item.error_type,
                        "error_message": item.error_message,
                        "retry_count": item.retry_count,
                    }
                    for item in errors
                ],
                "last_scheduler_run": database.get_state("worldmonitor_scheduler"),
            }
        except Exception as error:
            # A broken audit record or unavailable database is never displayed as
            # permission to trade. Keep the response generic to avoid leaking data.
            return {
                "enabled": True,
                "status": "BLOCKED",
                "required_tools_fresh": False,
                "active_multiplier": "0",
                "tool_status": {},
                "active_warnings": [],
                "latest_errors": [],
                "last_scheduler_run": None,
                "error": f"Research safety status unavailable: {type(error).__name__}",
            }

    def require_control_token(x_control_token: str | None = Header(default=None)) -> None:
        expected = os.getenv(config.dashboard.control_token_env)
        if not expected or x_control_token != expected:
            raise HTTPException(status_code=403, detail="Valid local control token required")

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return DASHBOARD_HTML

    @app.get("/health")
    def get_health():
        components = health.all()
        levels = {item.level for item in components}
        research = research_status()
        research_blocks = research["enabled"] and not research["required_tools_fresh"]
        runtime_state = runtime.status() if runtime is not None else None
        runtime_blocks = bool(
            runtime_state
            and runtime_state["running"]
            and (
                not runtime_state["market_data_fresh"]
                or not runtime_state["account_data_fresh"]
                or not runtime_state["reconciliation"]["matched"]
                or not runtime_state["broker_connection"]["connected"]
            )
        )
        runtime_stopped = bool(runtime_state and not runtime_state["running"])
        overall = (
            "BLOCKED" if "BLOCKED" in levels or research_blocks or runtime_blocks
            else "DEGRADED" if (
                "DEGRADED" in levels
                or research["status"] == "REDUCED"
                or runtime_stopped
            )
            else "HEALTHY"
        )
        pause_state = database.get_state("new_entries_paused") or {"paused": False}
        return {
            "mode": config.mode,
            "overall": overall,
            "new_trades_permitted": (
                health.new_trades_permitted()
                and not research_blocks
                and not runtime_blocks
                and not runtime_stopped
                and not emergency_stop.state().active
                and not pause_state["paused"]
            ),
            "emergency_stop": emergency_stop.state().model_dump(mode="json"),
            "paused": pause_state,
            "research": {
                "enabled": research["enabled"],
                "status": research["status"],
                "required_tools_fresh": research["required_tools_fresh"],
                "active_multiplier": research["active_multiplier"],
                "active_warning_count": len(research["active_warnings"]),
            },
            "runtime_readiness": {
                "available": runtime_state is not None,
                "running": runtime_state["running"] if runtime_state else None,
                "market_data_fresh": runtime_state["market_data_fresh"] if runtime_state else None,
                "account_data_fresh": runtime_state["account_data_fresh"] if runtime_state else None,
                "reconciled": runtime_state["reconciliation"]["matched"] if runtime_state else None,
            },
            "components": [item.model_dump(mode="json") for item in components],
        }

    @app.get("/research")
    def get_research():
        return research_status()

    @app.get("/audit")
    def get_audit():
        return database.records()

    @app.get("/audit/chains")
    def get_audit_chains(limit: int = 20):
        try:
            return audit_chains.recent(limit)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/audit/chains/{broker_event_id}")
    def get_audit_chain(broker_event_id: str):
        chain = audit_chains.build(broker_event_id)
        if chain is None:
            raise HTTPException(status_code=404, detail="Broker event was not found")
        return chain

    @app.get("/runtime")
    def get_runtime():
        if runtime is None:
            return {"available": False, "reason": "Paper runtime is not fully configured"}
        return {"available": True, **runtime.status()}

    @app.post("/controls/emergency-stop", dependencies=[])
    def activate_emergency_stop(reason: str, x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        if not reason.strip():
            raise HTTPException(status_code=400, detail="A reason is required")
        return emergency_stop.activate("dashboard", reason).model_dump(mode="json")

    @app.post("/controls/reset-emergency-stop")
    def reset_emergency_stop(review_note: str, confirmation: str,
                             x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        if not review_note.strip():
            raise HTTPException(status_code=400, detail="A safety-review note is required")
        if confirmation != "RESET EMERGENCY STOP":
            raise HTTPException(status_code=400, detail="Exact emergency-reset confirmation is required")
        if runtime is not None and not runtime.status()["reconciliation"]["matched"]:
            raise HTTPException(status_code=409, detail="Position reconciliation must pass before reset")
        state = emergency_stop.reset("dashboard", confirmation)
        database.append(
            "emergency_stop_reset_review",
            f"emergency-reset-review-{state.policy_version}-{datetime.now(timezone.utc).timestamp()}",
            {"review_note": review_note, "policy_version": state.policy_version},
        )
        return state.model_dump(mode="json")

    @app.post("/controls/pause")
    def pause_new_entries(reason: str, x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        database.put_state("new_entries_paused", {"paused": True, "reason": reason})
        return {"paused": True, "reason": reason}

    @app.post("/controls/resume")
    def resume_new_entries(confirmation: str, x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        if confirmation != "RESUME AFTER SAFETY REVIEW":
            raise HTTPException(status_code=400, detail="Exact safety-review confirmation is required")
        if emergency_stop.state().active or not health.new_trades_permitted():
            raise HTTPException(status_code=409, detail="System health does not permit resuming")
        database.put_state("new_entries_paused", {"paused": False, "reason": "manual safety review complete"})
        return {"paused": False}

    @app.post("/controls/runtime-start")
    def start_runtime(confirmation: str, x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        if runtime is None:
            raise HTTPException(status_code=409, detail="Paper simulator runtime is unavailable")
        if confirmation != "START PAPER RUNTIME":
            raise HTTPException(status_code=400, detail="Exact paper-runtime confirmation is required")
        if emergency_stop.state().active:
            raise HTTPException(status_code=409, detail="Emergency stop is active")
        return runtime.start()

    @app.post("/controls/runtime-stop")
    def stop_runtime(confirmation: str, x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        if runtime is None:
            raise HTTPException(status_code=409, detail="Paper simulator runtime is unavailable")
        if confirmation != "STOP PAPER RUNTIME":
            raise HTTPException(status_code=400, detail="Exact paper-runtime confirmation is required")
        return runtime.shutdown()

    @app.post("/controls/reconcile")
    def reconcile_runtime(reason: str, confirmation: str,
                          x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        if runtime is None:
            raise HTTPException(status_code=409, detail="Paper simulator runtime is unavailable")
        if confirmation != "RECONCILE SYSTEM STATE":
            raise HTTPException(status_code=400, detail="Exact reconciliation confirmation is required")
        try:
            return runtime.reconcile(reason)
        except Exception as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/controls/cancel-pending")
    def cancel_pending(reason: str, confirmation: str,
                       x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        if runtime is None:
            raise HTTPException(status_code=409, detail="Paper simulator runtime is unavailable")
        if confirmation != "CANCEL SYSTEM PENDING ORDERS":
            raise HTTPException(status_code=400, detail="Exact cancellation confirmation is required")
        try:
            return runtime.cancel_pending_system_orders(reason)
        except Exception as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/controls/close-positions")
    def close_positions(reason: str, confirmation: str,
                        x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        if runtime is None:
            raise HTTPException(status_code=409, detail="Paper simulator runtime is unavailable")
        if confirmation != "CLOSE SYSTEM POSITIONS":
            raise HTTPException(status_code=400, detail="Exact position-closure confirmation is required")
        try:
            return runtime.close_system_positions(reason)
        except Exception as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/paper/completed-bar")
    def process_completed_bar(request: CompletedBarRequest,
                              x_control_token: str | None = Header(default=None)):
        require_control_token(x_control_token)
        if runtime is None:
            raise HTTPException(status_code=409, detail="Paper simulator runtime is unavailable")
        bar = Bar(
            event_id=request.bar_event_id, completed_at_utc=request.completed_at_utc,
            open=request.open, high=request.high, low=request.low, close=request.close,
        )
        market = MarketObservation(
            event_id=request.market_event_id, instrument="XAUUSD",
            bid=request.bid, ask=request.ask,
            event_time_utc=request.completed_at_utc,
            received_time_utc=request.completed_at_utc,
            source=request.source, source_sequence=request.source_sequence,
            is_stale=False,
        )
        return runtime.process_completed_bar(bar, market)

    return app
