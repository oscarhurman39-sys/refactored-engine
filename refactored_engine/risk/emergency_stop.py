from datetime import datetime, timezone

from refactored_engine.domain.models import EmergencyStopState
from refactored_engine.persistence.database import Database


class EmergencyStop:
    KEY = "emergency_stop"

    def __init__(self, database: Database, policy_version: str) -> None:
        self.database = database
        self.policy_version = policy_version

    def state(self) -> EmergencyStopState:
        stored = self.database.get_state(self.KEY)
        if stored:
            return EmergencyStopState.model_validate(stored)
        return EmergencyStopState(
            active=False, activated_at_utc=None, activated_by="system",
            reason="not activated", policy_version=self.policy_version,
        )

    def activate(self, activated_by: str, reason: str) -> EmergencyStopState:
        state = EmergencyStopState(
            active=True, activated_at_utc=datetime.now(timezone.utc),
            activated_by=activated_by, reason=reason,
            manual_reset_required=True, policy_version=self.policy_version,
        )
        self.database.put_state(self.KEY, state)
        self.database.append("emergency_stop", f"emergency-{state.activated_at_utc.isoformat()}", state)
        return state

    def reset(self, reset_by: str, confirmation: str) -> EmergencyStopState:
        if confirmation != "RESET EMERGENCY STOP":
            raise ValueError("exact manual reset confirmation is required")
        state = EmergencyStopState(
            active=False, activated_at_utc=None, activated_by=reset_by,
            reason="manually reset after review", manual_reset_required=True,
            policy_version=self.policy_version,
        )
        self.database.put_state(self.KEY, state)
        self.database.append("emergency_stop_reset", f"emergency-reset-{datetime.now(timezone.utc).isoformat()}", state)
        return state
