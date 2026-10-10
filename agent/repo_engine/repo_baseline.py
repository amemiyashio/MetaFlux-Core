"""Freeze and inherit the accepted W4 baseline and pinned project inputs."""
from __future__ import annotations

import hashlib
from contextlib import closing
import fcntl
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess

from .repo_measurements import RepoMeasurementError, repo_artifact_record, repo_file_digest, repo_policy_digest, repo_validate_measurements
from .repo_policy import load_repo_acceptance_policy
from .repo_write_boundary import REPO_WORKSPACE, repo_writable_path


def _manifest(root):
    return root / "agent/agent_tmp/serving-baseline/repo-baseline.json"


def _checked_manifest(root, manifest):
    if manifest.get("repo_format") != 2 or manifest.get("repo_weights_mode") != "w4":
        raise RepoMeasurementError("baseline requires a fresh W4 acceptance under the current contract")
    capsule = repo_writable_path(root / manifest["repo_directory"], root=root)
    if not capsule.is_relative_to((root / "agent/agent_tmp/serving-baseline").resolve()):
        raise RepoMeasurementError("baseline capsule must stay under agent/agent_tmp/serving-baseline")
    saved = capsule / "repo-baseline.json"
    if json.loads(saved.read_text()) != manifest:
        raise RepoMeasurementError("baseline pointer differs from immutable capsule")
    receipt = json.loads((capsule / "repo-baseline-acceptance.json").read_text())
    policy = load_repo_acceptance_policy("serving-baseline", root)
    if policy is None or receipt.get("repo_policy_digest") != repo_policy_digest(policy):
        raise RepoMeasurementError("baseline acceptance uses an old contract")
    if subprocess.run(["git", "merge-base", "--is-ancestor", manifest["repo_source_head"], "HEAD"], cwd=root, capture_output=True).returncode:
        raise RepoMeasurementError("baseline commit is not integrated into the current task")
    repo_validate_measurements(root, "serving-baseline", receipt["repo_artifacts"], receipt["repo_measurements"],
                               expected_head=manifest["repo_source_head"], expected_run=receipt["repo_run_id"], policy_root=root)
    return capsule


def _inherit_inputs(root, source, capsule):
    receipt = json.loads((capsule / "repo-baseline-acceptance.json").read_text())
    for record in receipt["repo_artifacts"]:
        if record["repo_role"] not in {"model", "corpus"}:
            continue
        original = repo_writable_path(source / record["repo_path"], root=source)
        destination = repo_writable_path(root / record["repo_path"], root=root)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            # A reflink isolates future writes without duplicating model pages.
            # Filesystems without clone support receive an ordinary byte copy.
            with original.open("rb") as src, destination.open("xb") as dst:
                try:
                    fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())  # Linux FICLONE
                except OSError:
                    dst.seek(0)
                    dst.truncate()
                    shutil.copyfileobj(src, dst)
        if repo_file_digest(destination) != record["repo_digest"]:
            raise RepoMeasurementError("inherited baseline input differs: " + record["repo_path"])


def repo_inherit_serving_baseline(root: Path, *, repo_source_root: Path | None = None) -> None:
    """Resolve the accepted prerequisite's capsule before any client rebuild."""
    local = _manifest(root)
    if local.is_file() and repo_source_root is None:
        _checked_manifest(root, json.loads(local.read_text()))
        return
    if repo_source_root is not None:
        owner = REPO_WORKSPACE
        source = repo_writable_path(repo_source_root, root=owner)
        manifest = json.loads(_manifest(source).read_text())
        rows = [(str(source), manifest["repo_source_head"])]
    else:
        context = root / "agent/agent_tmp/harness/repo-scheduler.json"
        if not context.is_file():
            raise RepoMeasurementError("accepted W4 baseline must be inherited before candidate measurements")
        owner = repo_writable_path(json.loads(context.read_text())["repo_scheduler_root"], root=REPO_WORKSPACE)
        database = owner / "agent/agent_tmp/harness/metaflux-agent-scheduler.sqlite"
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
            rows = connection.execute("SELECT repo_workspace_path, repo_commit FROM repo_attempts "
                                      "WHERE repo_task_id = 'task-serving-baseline' AND repo_status = 'completed' "
                                      "AND repo_acceptance_passed = 1 AND repo_candidate_status NOT IN ('discarded', 'superseded') "
                                      "ORDER BY repo_updated_at DESC").fetchall()
        # Integration preserves accepted capsules in the scheduler repository
        # before removing worktrees. Resolve that copy against an accepted row,
        # never against an arbitrary pointer or a retired contract.
        rows = [(source, commit) for workspace, commit in rows
                for source in dict.fromkeys((workspace, str(owner)))]
    for workspace, commit in rows:
        source = repo_writable_path(workspace, root=owner)
        pointer = _manifest(source)
        if not pointer.is_file():
            continue
        manifest = json.loads(pointer.read_text())
        if manifest.get("repo_source_head") != commit:
            continue
        source_capsule = _checked_manifest(source, manifest)
        if subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=root, capture_output=True).returncode:
            raise RepoMeasurementError("baseline commit is not integrated into the current task")
        destination = repo_writable_path(root / manifest["repo_directory"], root=root)
        if destination.exists() and repo_source_root is None:
            raise RepoMeasurementError("partial baseline capsule already exists; preserve it and use a fresh attempt")
        if not destination.exists():
            shutil.copytree(source_capsule, destination)
        _inherit_inputs(root, source, source_capsule)
        # Client libraries form part of the frozen client identity, including
        # the server child launched by llama-cli. Models stay repository inputs.
        _checked_manifest(root, manifest)
        local.parent.mkdir(parents=True, exist_ok=True)
        if local.is_file() and local.read_bytes() != pointer.read_bytes():
            archive = local.parent / "historical" / (hashlib.sha256(local.read_bytes()).hexdigest() + ".json")
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                shutil.copyfile(local, archive)
        local.write_text(pointer.read_text())
        return
    raise RepoMeasurementError("no accepted W4 prerequisite capsule is available")


def repo_accept_serving_baseline(root: Path, artifacts, measurements, run_id: str) -> None:
    """Keep an immutable replayable raw bundle only after the check passes."""
    manifest = json.loads(_manifest(root).read_text())
    capsule = repo_writable_path(root / manifest["repo_directory"], root=root)
    receipt_path = capsule / "repo-baseline-acceptance.json"
    if receipt_path.exists():
        raise RepoMeasurementError("accepted baseline capsule is immutable")
    frozen = []
    for record in artifacts:
        record = dict(record)
        source = repo_writable_path(root / record["repo_path"], root=root)
        if not source.is_relative_to(capsule) and record["repo_role"] not in {"model", "corpus"}:
            destination = capsule / "evidence" / (record["repo_id"] + source.suffix)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            record = repo_artifact_record(root, destination, record["repo_role"], record["repo_id"],
                                          check_id="serving-baseline", run_id=run_id)
        frozen.append(record)
    receipt = {"repo_source_head": manifest["repo_source_head"], "repo_run_id": run_id,
               "repo_policy_digest": repo_policy_digest(load_repo_acceptance_policy("serving-baseline", root)),
               "repo_artifacts": frozen, "repo_measurements": measurements}
    repo_validate_measurements(root, "serving-baseline", frozen, measurements,
                               expected_head=manifest["repo_source_head"], expected_run=run_id)
    receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


__all__ = ["repo_inherit_serving_baseline", "repo_accept_serving_baseline"]
