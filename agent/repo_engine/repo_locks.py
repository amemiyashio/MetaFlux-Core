"""Small filesystem locks for serialized harness operations."""

from __future__ import annotations

import fcntl
import time
from pathlib import Path
from .repo_write_boundary import repo_writable_path


class RepoLockError(RuntimeError):
    """Raised when a harness lock cannot be acquired or released."""


class RepoFileLock:
    """An advisory exclusive lock backed by one filesystem path.

    The lock file is deliberately separate from task state.  It remains after
    release, while the kernel lock itself is held only by the open descriptor.
    """

    def __init__(self, path: str | Path, *, repo_timeout_seconds: float = 30.0, poll_seconds: float = 0.05) -> None:
        if repo_timeout_seconds < 0:
            raise ValueError("repo_timeout_seconds must be non-negative")
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")
        self.path = Path(path)
        self.repo_timeout_seconds = float(repo_timeout_seconds)
        self.poll_seconds = float(poll_seconds)
        self._handle = None

    @property
    def locked(self) -> bool:
        return self._handle is not None

    def acquire(self) -> "RepoFileLock":
        if self.locked:
            return self
        self.path = repo_writable_path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+")
        deadline = time.monotonic() + self.repo_timeout_seconds
        try:
            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._handle = handle
                    return self
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise RepoLockError(f"timed out acquiring lock: {self.path}")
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

    def __enter__(self) -> "RepoFileLock":
        return self.acquire()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()


def repo_task_lock(root: str | Path, *, repo_timeout_seconds: float = 30.0) -> RepoFileLock:
    """Return the shared lock used to serialize one harness task tree."""

    return RepoFileLock(Path(root) / "agent" / "agent_tmp" / ".task.lock", repo_timeout_seconds=repo_timeout_seconds)


def repo_scheduler_lock(path: str | Path, *, repo_timeout_seconds: float = 30.0) -> RepoFileLock:
    """Return the cross-worktree lock used for scheduler plan mutations."""

    return RepoFileLock(Path(path), repo_timeout_seconds=repo_timeout_seconds)


__all__ = ["RepoFileLock", "RepoLockError", "repo_scheduler_lock", "repo_task_lock"]
