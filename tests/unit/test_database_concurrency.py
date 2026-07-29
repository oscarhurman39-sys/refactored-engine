from concurrent.futures import ThreadPoolExecutor

from refactored_engine.persistence.database import Database


def test_file_database_uses_wal_and_bounded_busy_timeout(tmp_path):
    database = Database(f"sqlite:///{tmp_path / 'wal.db'}")
    database.initialize()

    with database.engine.connect() as connection:
        journal_mode = connection.exec_driver_sql("PRAGMA journal_mode").scalar_one()
        busy_timeout = connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one()

    assert journal_mode.lower() == "wal"
    assert busy_timeout == 10000
    assert database.schema_version() == 1


def test_schema_migration_ledger_is_idempotent_across_restart(tmp_path):
    url = f"sqlite:///{tmp_path / 'migrations.db'}"
    first = Database(url)
    first.initialize()
    second = Database(url)
    second.initialize()

    with second.engine.connect() as connection:
        rows = connection.exec_driver_sql(
            "SELECT version, name FROM schema_migrations ORDER BY version"
        ).all()

    assert rows == [(1, "baseline_audit_and_state_tables")]
    assert second.schema_version() == 1


def test_concurrent_startup_applies_each_schema_migration_once(tmp_path):
    url = f"sqlite:///{tmp_path / 'concurrent-migrations.db'}"

    def initialize(_index):
        database = Database(url)
        database.initialize()
        return database.schema_version()

    with ThreadPoolExecutor(max_workers=4) as executor:
        versions = list(executor.map(initialize, range(8)))

    database = Database(url)
    database.initialize()
    with database.engine.connect() as connection:
        count = connection.exec_driver_sql("SELECT COUNT(*) FROM schema_migrations").scalar_one()

    assert versions == [1] * 8
    assert count == 1


def test_concurrent_idempotent_append_creates_one_audit_record(tmp_path):
    url = f"sqlite:///{tmp_path / 'idempotent.db'}"
    first = Database(url)
    second = Database(url)
    first.initialize()
    second.initialize()

    def append(index):
        database = first if index % 2 else second
        return database.append("test", "same-record-id", {"index": index})

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(append, range(16)))

    assert results.count(True) == 1
    assert len(first.records("test")) == 1
