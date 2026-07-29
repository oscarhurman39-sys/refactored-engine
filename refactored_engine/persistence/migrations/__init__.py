from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    apply: Callable[[Any], None]


def migration_plan(metadata: Any) -> tuple[Migration, ...]:
    """Ordered, append-only schema upgrades for the local SQLite store."""

    def create_baseline(connection: Any) -> None:
        metadata.create_all(bind=connection)

    return (
        Migration(1, "baseline_audit_and_state_tables", create_baseline),
    )
