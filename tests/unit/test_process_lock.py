import json

import pytest

from refactored_engine.monitoring.process_lock import ProcessLock


def test_process_lock_is_exclusive_and_releasable(tmp_path):
    path = tmp_path / "runtime.lock"
    first = ProcessLock(path)
    second = ProcessLock(path)
    first.acquire()
    with pytest.raises(RuntimeError, match="Another runtime"):
        second.acquire()
    first.release()
    second.acquire()
    second.release()
    assert not path.exists()


def test_unreadable_lock_requires_manual_review(tmp_path):
    path = tmp_path / "runtime.lock"
    path.write_text("not-json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="manual review"):
        ProcessLock(path).acquire()
