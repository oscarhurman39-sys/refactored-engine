from datetime import datetime, timezone


class ClockDriftMonitor:
    def __init__(self, maximum_drift_seconds: int) -> None:
        self.maximum_drift_seconds = maximum_drift_seconds

    def check(self, reference_time: datetime, local_time: datetime) -> tuple[bool, float]:
        reference = reference_time.astimezone(timezone.utc)
        local = local_time.astimezone(timezone.utc)
        drift = abs((local - reference).total_seconds())
        return drift <= self.maximum_drift_seconds, drift
