"""Deterministic Nix execution policy for MetaFlux tasks.

The environment is part of an attempt's evidence.  A task may request a
profile explicitly; otherwise the project policy derives one from owner, risk,
scope and task kind.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence
from .repo_write_boundary import repo_boundary_command


REPO_NIX_PROFILES = (
    "default", "provider", "runtime", "release", "rocm", "vulkan",
    "vulkan-runtime", "pytorch-baseline", "pytorch-frontier", "vfio-user",
    "linux-debug",
)


class RepoEnvironmentError(RuntimeError):
    """Raised when a task cannot be mapped to a project Nix shell."""


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class RepoEnvironmentSpec:
    repo_shell_profile: str
    repo_flake_revision: str
    repo_environment_digest: str

    def to_dict(self) -> dict[str, str]:
        return {
            "repo_shell_profile": self.repo_shell_profile,
            "repo_flake_revision": self.repo_flake_revision,
            "repo_environment_digest": self.repo_environment_digest,
        }


def repo_flake_revision(root: str | Path) -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(root), capture_output=True, text=True, check=False)
    if result.returncode != 0 or not result.stdout.strip():
        raise RepoEnvironmentError("repository has no fixed flake revision")
    return result.stdout.strip()


def repo_select_shell_profile(task: Mapping[str, Any]) -> str:
    explicit = task.get("repo_shell_profile")
    if explicit:
        if explicit not in REPO_NIX_PROFILES:
            raise RepoEnvironmentError(f"unknown repo_shell_profile: {explicit}")
        return str(explicit)
    owner = str(task.get("repo_owner", "project")).lower()
    risk = str(task.get("repo_risk", "component")).lower()
    scope = " ".join(str(item).lower() for item in task.get("repo_scope", []))
    kind = str(task.get("repo_task_kind", "execution"))
    if "rocm" in scope or "hip" in scope or "amd" in scope:
        return "rocm"
    if "vulkan" in scope:
        return "vulkan-runtime" if kind == "execution" else "vulkan"
    if "vfio" in scope:
        return "vfio-user"
    if "pytorch" in scope or "torch" in scope:
        return "pytorch-frontier" if risk in {"performance", "release"} else "pytorch-baseline"
    if risk == "release" or owner in {"release", "toolchain"}:
        return "release"
    if "linux" in scope or "kernel" in scope:
        return "linux-debug"
    if owner in {"provider", "backend"}:
        return "provider"
    if owner in {"runtime", "compiler"}:
        return "runtime"
    return "default"


def resolve_repo_environment(root: str | Path, task: Mapping[str, Any]) -> RepoEnvironmentSpec:
    profile = repo_select_shell_profile(task)
    revision = repo_flake_revision(root)
    spec = RepoEnvironmentSpec(profile, revision, _environment_digest(root, profile, revision))
    validate_repo_environment(root, spec)
    return spec


def _environment_digest(root: str | Path, profile: str, revision: str | None = None) -> str:
    root_path = Path(root).resolve()
    argv = ["git", "ls-tree", "-r", "--name-only", "-z", revision] if revision else ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    result = subprocess.run(argv, cwd=root_path, capture_output=True, check=True)
    names = sorted({name.decode() for name in result.stdout.split(b"\0") if name and (name.endswith(b".nix") or name == b"flake.lock")})
    inputs = {}
    for name in names:
        if revision:
            content = subprocess.run(["git", "show", f"{revision}:{name}"], cwd=root_path, capture_output=True, check=True).stdout
        else:
            path = root_path / name
            content = path.read_bytes() if path.is_file() else b"repo-missing-nix-input"
        inputs[name] = hashlib.sha256(content).hexdigest()
    return _digest({"repo_shell_profile": profile, "repo_nix_inputs": inputs})


def validate_repo_environment(root: str | Path, spec: RepoEnvironmentSpec) -> None:
    if spec.repo_shell_profile not in REPO_NIX_PROFILES:
        raise RepoEnvironmentError(f"unknown repo_shell_profile: {spec.repo_shell_profile}")
    try:
        pinned = _environment_digest(root, spec.repo_shell_profile, spec.repo_flake_revision)
        current = _environment_digest(root, spec.repo_shell_profile)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RepoEnvironmentError(f"invalid pinned Nix environment: {error}") from error
    if pinned != spec.repo_environment_digest or current != pinned:
        raise RepoEnvironmentError("Nix inputs differ from the attempt's pinned environment; replan before execution")


def repo_nix_command(root: str | Path, spec: RepoEnvironmentSpec, command: Sequence[str]) -> list[str]:
    if not command or not all(isinstance(item, str) and item for item in command):
        raise RepoEnvironmentError("repo command must be a non-empty argv")
    return [
        "nix", "develop", f"git+{Path(root).resolve().as_uri()}?rev={spec.repo_flake_revision}#{spec.repo_shell_profile}",
        "--ignore-environment", "--keep", "HOME", "--keep", "USER",
        "--keep", "TMPDIR", "--keep", "TMP", "--keep", "TEMP", "--keep", "XDG_CACHE_HOME",
        "--command", *command,
    ]


def run_repo_in_environment(
    root: str | Path,
    spec: RepoEnvironmentSpec,
    command: Sequence[str],
    *,
    timeout: int = 300,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    validate_repo_environment(root, spec)
    return subprocess.run(
        repo_boundary_command(repo_nix_command(root, spec, command), cwd=root), cwd=Path(root), capture_output=True,
        text=True, timeout=timeout, input=input_text, check=False,
    )


__all__ = [
    "REPO_NIX_PROFILES", "RepoEnvironmentError", "RepoEnvironmentSpec",
    "repo_flake_revision", "repo_nix_command", "repo_select_shell_profile",
    "resolve_repo_environment", "run_repo_in_environment", "validate_repo_environment",
]
