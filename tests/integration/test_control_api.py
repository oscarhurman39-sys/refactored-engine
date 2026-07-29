from datetime import datetime, timedelta, timezone
from decimal import Decimal

from fastapi.testclient import TestClient

from refactored_engine.app.api import create_app
from refactored_engine.app.paper_runtime import PaperRuntime
from refactored_engine.config.models import AppConfig, ResearchConfig, ResearchToolConfig
from refactored_engine.domain.enums import Mode
from refactored_engine.domain.models import ResearchEvidence, ResearchWarning
from refactored_engine.monitoring.health import HealthRegistry
from refactored_engine.persistence.database import Database
from refactored_engine.research.repository import ResearchRepository
from refactored_engine.risk.emergency_stop import EmergencyStop


def client(tmp_path, monkeypatch):
    config = AppConfig()
    monkeypatch.setenv(config.dashboard.control_token_env, "local-secret")
    database = Database(f"sqlite:///{tmp_path / 'api.db'}")
    database.initialize()
    health = HealthRegistry()
    health.set("database", "HEALTHY", "ready")
    health.set("risk_controller", "HEALTHY", "ready")
    stop = EmergencyStop(database, config.risk.policy_version)
    return TestClient(create_app(config, database, health, stop)), database


def test_dashboard_and_health_are_plain_read_only_surfaces(tmp_path, monkeypatch):
    api, _ = client(tmp_path, monkeypatch)
    assert "Safety Console" in api.get("/").text
    health = api.get("/health").json()
    assert health["new_trades_permitted"] is True
    assert health["overall"] == "HEALTHY"
    assert api.get("/audit/chains").json() == []
    assert api.get("/audit/chains/missing-event").status_code == 404
    assert api.get("/audit/chains?limit=0").status_code == 400


def test_control_token_and_confirmation_are_required(tmp_path, monkeypatch):
    api, _ = client(tmp_path, monkeypatch)
    assert api.post("/controls/pause?reason=review").status_code == 403
    headers = {"X-Control-Token": "local-secret"}
    assert api.post("/controls/pause?reason=review", headers=headers).status_code == 200
    assert api.get("/health").json()["new_trades_permitted"] is False
    assert api.post("/controls/resume?confirmation=wrong", headers=headers).status_code == 400
    assert api.post("/controls/resume?confirmation=RESUME%20AFTER%20SAFETY%20REVIEW", headers=headers).status_code == 200


def test_emergency_stop_blocks_and_persists(tmp_path, monkeypatch):
    api, database = client(tmp_path, monkeypatch)
    headers = {"X-Control-Token": "local-secret"}
    response = api.post("/controls/emergency-stop?reason=drill", headers=headers)
    assert response.status_code == 200
    assert api.get("/health").json()["new_trades_permitted"] is False
    assert EmergencyStop(database, "cautious-v1").state().active is True
    assert api.post(
        "/controls/reset-emergency-stop?review_note=checked&confirmation=wrong",
        headers=headers,
    ).status_code == 400
    reset = api.post(
        "/controls/reset-emergency-stop?review_note=account%20and%20positions%20checked"
        "&confirmation=RESET%20EMERGENCY%20STOP",
        headers=headers,
    )
    assert reset.status_code == 200
    assert reset.json()["active"] is False
    assert len(database.records("emergency_stop_reset_review")) == 1


def test_authenticated_completed_bar_api_updates_persistent_runtime(tmp_path, monkeypatch):
    config = AppConfig(mode=Mode.PAPER)
    monkeypatch.setenv(config.dashboard.control_token_env, "local-secret")
    database = Database(f"sqlite:///{tmp_path / 'runtime-api.db'}")
    database.initialize()
    health = HealthRegistry()
    health.set("database", "HEALTHY", "ready")
    health.set("risk_controller", "HEALTHY", "ready")
    runtime = PaperRuntime(config, database)
    api = TestClient(create_app(
        config, database, health,
        EmergencyStop(database, config.risk.policy_version), runtime=runtime))
    headers = {"X-Control-Token": "local-secret"}
    assert api.post(
        "/controls/runtime-start?confirmation=START%20PAPER%20RUNTIME", headers=headers).status_code == 200
    now = datetime.now(timezone.utc).replace(microsecond=0)
    payload = {
        "bar_event_id": "bar-api-1", "market_event_id": "market-api-1",
        "completed_at_utc": now.isoformat(),
        "open": "2300", "high": "2301", "low": "2299", "close": "2300.5",
        "bid": "2300.45", "ask": "2300.55", "source": "test", "source_sequence": "1",
    }
    response = api.post("/paper/completed-bar", headers=headers, json=payload)
    assert response.status_code == 200
    assert response.json()["status"] == "PROCESSED"
    runtime_status = api.get("/runtime").json()
    assert runtime_status["hourly_bars"] == 1
    assert runtime_status["market_data_fresh"] is True
    assert runtime_status["account_data_fresh"] is True
    assert api.get("/health").json()["new_trades_permitted"] is True
    assert api.post(
        "/controls/reconcile?reason=operator%20check"
        "&confirmation=RECONCILE%20SYSTEM%20STATE",
        headers=headers,
    ).status_code == 200
    cancel = api.post(
        "/controls/cancel-pending?reason=operator%20drill"
        "&confirmation=CANCEL%20SYSTEM%20PENDING%20ORDERS",
        headers=headers,
    )
    assert cancel.status_code == 200
    assert cancel.json()["cancelled"] == 0
    assert api.post(
        "/controls/close-positions?reason=operator%20drill&confirmation=wrong",
        headers=headers,
    ).status_code == 400
    closed = api.post(
        "/controls/close-positions?reason=operator%20drill"
        "&confirmation=CLOSE%20SYSTEM%20POSITIONS",
        headers=headers,
    )
    assert closed.status_code == 200
    assert closed.json()["closed"] == 0
    duplicate = api.post("/paper/completed-bar", headers=headers, json=payload).json()
    assert duplicate["reason"] == "DUPLICATE_EVENT"


def research_client(tmp_path, monkeypatch):
    config = AppConfig(
        mode=Mode.PAPER,
        research=ResearchConfig(
            enabled=True,
            tools=[ResearchToolConfig(name="get_market_data", required=True)],
        ),
    )
    monkeypatch.setenv(config.dashboard.control_token_env, "local-secret")
    database = Database(f"sqlite:///{tmp_path / 'research-api.db'}")
    database.initialize()
    health = HealthRegistry()
    health.set("database", "HEALTHY", "ready")
    health.set("risk_controller", "HEALTHY", "ready")
    app = create_app(
        config, database, health,
        EmergencyStop(database, config.risk.policy_version),
    )
    return TestClient(app), database


def test_missing_required_worldmonitor_input_blocks_dashboard_permission(tmp_path, monkeypatch):
    api, _ = research_client(tmp_path, monkeypatch)

    research = api.get("/research").json()
    health = api.get("/health").json()

    assert research["status"] == "BLOCKED"
    assert research["tool_status"]["get_market_data"]["status"] == "MISSING"
    assert health["overall"] == "BLOCKED"
    assert health["new_trades_permitted"] is False
    assert "World Monitor" in api.get("/").text


def test_research_endpoint_shows_reduction_without_exposing_raw_payload(tmp_path, monkeypatch):
    api, database = research_client(tmp_path, monkeypatch)
    now = datetime.now(timezone.utc)
    repository = ResearchRepository(database)
    evidence = ResearchEvidence(
        evidence_id="evidence-api-1",
        provider="worldmonitor",
        provider_record_id="provider-api-1",
        tool_name="get_market_data",
        request_arguments={"symbol": "XAUUSD"},
        observed_at_utc=now - timedelta(minutes=1),
        collected_at_utc=now - timedelta(minutes=1),
        expires_at_utc=now + timedelta(minutes=30),
        is_stale=False,
        raw_payload_hash="a" * 64,
        raw_payload_location="data/evidence/private-provider-payload.json",
        summary="Stored provider evidence",
    )
    assert repository.append_evidence(evidence)
    assert repository.append_warning(ResearchWarning(
        warning_id="warning-api-1",
        instrument="XAUUSD",
        as_of_utc=now - timedelta(seconds=30),
        expires_at_utc=now + timedelta(minutes=15),
        severity="CAUTION",
        confidence=Decimal("1"),
        maximum_risk_multiplier=Decimal("0.5"),
        direction="NEUTRAL",
        reason_codes=["REVIEWED_MARKET_CAUTION"],
        evidence_ids=[evidence.evidence_id],
        generator_name="deterministic_warning_policy",
        generator_version="test-v1",
    ))

    response = api.get("/research")
    body = response.json()

    assert response.status_code == 200
    assert body["status"] == "REDUCED"
    assert body["active_multiplier"] == "0.5"
    assert body["active_warnings"][0]["reason_codes"] == ["REVIEWED_MARKET_CAUTION"]
    assert "private-provider-payload" not in response.text
    assert api.get("/health").json()["overall"] == "DEGRADED"
