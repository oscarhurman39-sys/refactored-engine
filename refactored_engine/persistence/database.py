from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool

from refactored_engine.persistence.migrations import migration_plan


class Base(DeclarativeBase):
    pass


class AuditRecord(Base):
    __tablename__ = "audit_records"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    record_type: Mapped[str] = mapped_column(String(80), index=True)
    record_id: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    payload_json: Mapped[str] = mapped_column(Text)


class StateRecord(Base):
    __tablename__ = "state_records"
    key: Mapped[str] = mapped_column(String(120), primary_key=True)
    version: Mapped[int] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload_json: Mapped[str] = mapped_column(Text)


class SchemaMigration(Base):
    __tablename__ = "schema_migrations"
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), unique=True)
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Database:
    """Local durable store. Audit rows are insert-only through this API."""

    def __init__(self, url: str) -> None:
        self._sqlite_file = url.startswith("sqlite:///") and url != "sqlite:///:memory:"
        if url.startswith("sqlite:///"):
            database_path = Path(url.removeprefix("sqlite:///"))
            database_path.parent.mkdir(parents=True, exist_ok=True)
        if url == "sqlite:///:memory:":
            self.engine = create_engine(
                url, future=True, connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
        else:
            connect_args = (
                {"check_same_thread": False, "timeout": 10}
                if self._sqlite_file else {}
            )
            self.engine = create_engine(url, future=True, connect_args=connect_args)

    def initialize(self) -> None:
        if self._sqlite_file:
            # The research collector and local safety console are intentionally
            # separate processes. WAL allows their ordinary reads/writes to
            # coexist; the busy timeout is bounded so a genuinely stuck store
            # still fails and blocks new exposure.
            with self.engine.begin() as connection:
                connection.execute(text("PRAGMA journal_mode=WAL"))
                connection.execute(text("PRAGMA busy_timeout=10000"))
        if self.engine.dialect.name == "sqlite":
            with self.engine.begin() as connection:
                connection.exec_driver_sql(
                    "CREATE TABLE IF NOT EXISTS schema_migrations ("
                    "version INTEGER NOT NULL PRIMARY KEY, "
                    "name VARCHAR(160) NOT NULL UNIQUE, "
                    "applied_at DATETIME NOT NULL)"
                )
        else:
            SchemaMigration.__table__.create(self.engine, checkfirst=True)
        for migration in migration_plan(Base.metadata):
            with self.engine.connect() as connection:
                transaction = None
                if self.engine.dialect.name == "sqlite":
                    connection.exec_driver_sql("BEGIN IMMEDIATE")
                else:
                    transaction = connection.begin()
                try:
                    applied = connection.execute(
                        select(SchemaMigration.version).where(
                            SchemaMigration.version == migration.version
                        )
                    ).scalar_one_or_none()
                    if applied is None:
                        migration.apply(connection)
                        connection.execute(
                            SchemaMigration.__table__.insert().values(
                                version=migration.version,
                                name=migration.name,
                                applied_at=datetime.now(timezone.utc),
                            )
                        )
                    if transaction is None:
                        connection.commit()
                    else:
                        transaction.commit()
                except Exception:
                    if transaction is None:
                        connection.rollback()
                    else:
                        transaction.rollback()
                    raise

    def schema_version(self) -> int:
        with Session(self.engine) as session:
            versions = session.scalars(select(SchemaMigration.version)).all()
            return max(versions, default=0)

    def writable(self) -> bool:
        try:
            with self.engine.begin() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def append(self, record_type: str, record_id: str, payload: Any,
               occurred_at: datetime | None = None) -> bool:
        data = payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload
        record = AuditRecord(
            record_type=record_type,
            record_id=record_id,
            occurred_at=occurred_at or datetime.now(timezone.utc),
            payload_json=json.dumps(data, sort_keys=True, separators=(",", ":"), default=str),
        )
        with Session(self.engine) as session:
            existing = session.scalar(select(AuditRecord).where(AuditRecord.record_id == record_id))
            if existing:
                return False
            session.add(record)
            try:
                session.commit()
                return True
            except IntegrityError:
                # Another local process may have won the same idempotent append.
                session.rollback()
                return False

    def records(self, record_type: str | None = None) -> list[dict[str, Any]]:
        with Session(self.engine) as session:
            query = select(AuditRecord).order_by(AuditRecord.id)
            if record_type:
                query = query.where(AuditRecord.record_type == record_type)
            return [
                {
                    "record_type": row.record_type,
                    "record_id": row.record_id,
                    "occurred_at": row.occurred_at.isoformat(),
                    "payload": json.loads(row.payload_json),
                }
                for row in session.scalars(query)
            ]

    def has_record(self, record_type: str, record_id: str) -> bool:
        """Return whether an exact append-only audit record is durable.

        Execution adapters use this immediately before a broker mutation.  A
        matching ID of another record type is deliberately not sufficient.
        """
        with Session(self.engine) as session:
            row = session.scalar(
                select(AuditRecord).where(
                    AuditRecord.record_type == record_type,
                    AuditRecord.record_id == record_id,
                )
            )
            return row is not None

    def record(self, record_type: str, record_id: str) -> dict[str, Any] | None:
        """Read one audit record without changing append-only history."""
        with Session(self.engine) as session:
            row = session.scalar(
                select(AuditRecord).where(
                    AuditRecord.record_type == record_type,
                    AuditRecord.record_id == record_id,
                )
            )
            if row is None:
                return None
            return {
                "record_type": row.record_type,
                "record_id": row.record_id,
                "occurred_at": row.occurred_at.isoformat(),
                "payload": json.loads(row.payload_json),
            }

    def put_state(self, key: str, payload: Any) -> None:
        data = payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload
        with Session(self.engine) as session:
            row = session.get(StateRecord, key)
            if row is None:
                row = StateRecord(key=key, version=1, updated_at=datetime.now(timezone.utc), payload_json="{}")
                session.add(row)
            else:
                row.version += 1
            row.updated_at = datetime.now(timezone.utc)
            row.payload_json = json.dumps(data, sort_keys=True, default=str)
            session.commit()

    def get_state(self, key: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.get(StateRecord, key)
            return json.loads(row.payload_json) if row else None
