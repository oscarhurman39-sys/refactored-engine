from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class ProcessLock:
    """Exclusive local lock preventing two runtimes from sharing one paper state."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.owner_id = f"{os.getpid()}-{uuid4().hex}"
        self.acquired = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._remove_stale_lock()
        payload = json.dumps({
            "pid": os.getpid(), "owner_id": self.owner_id,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise RuntimeError(f"Another runtime owns process lock: {self.path}") from error
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
        self.acquired = True

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("owner_id") != self.owner_id:
                raise RuntimeError("Process lock ownership changed; refusing to remove it")
            self.path.unlink()
        finally:
            self.acquired = False

    def _remove_stale_lock(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(payload["pid"])
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Process lock is unreadable and requires manual review: {self.path}") from error
        if self._pid_is_running(pid):
            return
        self.path.unlink()

    @staticmethod
    def _pid_is_running(pid: int) -> bool:
        if pid <= 0:
            return False
        if pid == os.getpid():
            return True
        if os.name == "nt":
            import ctypes
            process_query_limited_information = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(
                process_query_limited_information, False, pid)
            if not handle:
                return False
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
