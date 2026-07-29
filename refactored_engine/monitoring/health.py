from datetime import datetime, timezone

from refactored_engine.domain.models import HealthState


class HealthRegistry:
    def __init__(self) -> None:
        self._states: dict[str, HealthState] = {}

    def set(self, component: str, level: str, message: str) -> HealthState:
        state = HealthState(component=component, level=level, message=message,
                            checked_at_utc=datetime.now(timezone.utc))
        self._states[component] = state
        return state

    def all(self) -> list[HealthState]:
        return list(self._states.values())

    def new_trades_permitted(self) -> bool:
        return bool(self._states) and all(item.level == "HEALTHY" for item in self._states.values())
