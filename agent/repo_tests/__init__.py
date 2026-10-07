"""Harness tests."""

from pathlib import Path
import tempfile

from agent.repo_engine.repo_write_boundary import repo_writable_path

# Test discovery must not silently fall back to the host's /tmp, even when
# invoked without the entrypoint launcher.
_repo_temp = repo_writable_path(Path(__file__).resolve().parents[1] / "agent_tmp" / "tmp")
_repo_temp.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_repo_temp)
