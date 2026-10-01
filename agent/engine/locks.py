"""Small filesystem locks for serialized harness operations."""

from __future__ import annotations

import fcntl
import time
from pathlib import Path


class LockError(RuntimeError):
    """Raised when a harness lock cannot be acquired or released."""


class FileLock:
    """An advisory exclusive lock backed by one filesystem path.

    The lock file is deliberately separate from task state.  It remains after
    release, while the kernel lock itself is held only by the open descriptor.
    """

    def __init__(self, path: str | Path, *, timeout_seconds: float = 30.0, poll_seconds: float = 0.05) -> None:
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must be non-negative")
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")
        self.path = Path(path)
        self.timeout_seconds = float(timeout_seconds)
        self.poll_seconds = float(poll_seconds)
        self._handle = None

    @property
    def locked(self) -> bool:
        return self._handle is not None

    def acquire(self) -> "FileLock":
        if self.locked:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+")
        deadline = time.monotonic() + self.timeout_seconds
        try:
            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._handle = handle
                    return self
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise LockError(f"timed out acquiring lock: {self.path}")
                    time.sleep(self.poll_seconds)
        except BaseException:
            handle.close()
            raise

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def __enter__(self) -> "FileLock":
        return self.acquire()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()


def task_lock(root: str | Path, *, timeout_seconds: float = 30.0) -> FileLock:
    """Return the shared lock used to serialize one harness task tree."""

    return FileLock(Path(root) / "agent" / "tmp" / ".task.lock", timeout_seconds=timeout_seconds)


__all__ = ["FileLock", "LockError", "task_lock"]
