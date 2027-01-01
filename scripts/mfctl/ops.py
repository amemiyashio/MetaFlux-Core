"""Operations subcommands: Nix GC, Git identity/delivery, packaging, and read-only harness."""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any

from mfctl.core import (
    CliError,
    add_common_flags,
    nix_wrap,
    opt,
    repo_root,
    run_cmd,
    safe_subpath,
)

EXPECTED_AUTHOR_NAME = "Shion Amamiya"
EXPECTED_AUTHOR_EMAIL = "amamiyashion@local.com"

_COMMIT_SUBJECT_RE = re.compile(r"^[a-z0-9]+(\([a-z0-9_,.-]+\))?: .+")
_FORBIDDEN_TRAILER_RE = re.compile(
    r"(?im)^(co-authored-by|signed-off-by|reviewed-by|generated-by)\s*:"
)


def validate_commit_message(msg: str) -> None:
    """Validate Conventional Commit subject format and reject forbidden trailers."""
    if not isinstance(msg, str) or not msg.strip():
        raise CliError("commit message must not be empty", exit_code=2)
    lines = msg.strip().splitlines()
    subject = lines[0].strip()
    if _COMMIT_SUBJECT_RE.fullmatch(subject) is None:
        raise CliError(
            "commit message subject must match '^[a-z0-9]+(\\([a-z0-9_,.-]+\\))?: .+'",
            exit_code=2,
            details={"subject": subject},
        )
    match = _FORBIDDEN_TRAILER_RE.search(msg)
    if match:
        raise CliError(
            f"commit message contains forbidden trailer '{match.group(1)}:'",
            exit_code=2,
        )


def check_git_identity_values(name: str, email: str) -> tuple[bool, list[str]]:
    """Verify git author/committer name and email against expected repository identity."""
    issues: list[str] = []
    if name != EXPECTED_AUTHOR_NAME:
        issues.append(f"user.name={name!r} does not match expected {EXPECTED_AUTHOR_NAME!r}")
    if email != EXPECTED_AUTHOR_EMAIL:
        issues.append(f"user.email={email!r} does not match expected {EXPECTED_AUTHOR_EMAIL!r}")
    return len(issues) == 0, issues


def _git_config_local(key: str) -> str:
    res = run_cmd(
        ["git", "config", "--local", "--get", key],
        cwd=repo_root(),
        capture=True,
        check=False,
    )
    return (res.stdout or "").strip() if res.returncode == 0 else ""


def _inspect_commit_range(rev_range: str) -> dict[str, Any]:
    fmt = "%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e"
    res = run_cmd(
        ["git", "log", f"--format={fmt}", rev_range],
        cwd=repo_root(),
        capture=True,
        check=False,
    )
    if res.returncode != 0:
        raise CliError(
            f"git log failed for range {rev_range!r}: {(res.stderr or '').strip()}",
            exit_code=1,
        )
    authors: set[tuple[str, str]] = set()
    committers: set[tuple[str, str]] = set()
    bad_identity: list[dict[str, str]] = []
    bad_trailers: list[dict[str, str]] = []
    count = 0

    for record in (res.stdout or "").split("\x1e"):
        record = record.strip()
        if not record:
            continue
        parts = record.split("\x1f", 5)
        if len(parts) < 6:
            continue
        sha, an, ae, cn, ce, body = parts
        count += 1
        authors.add((an, ae))
        committers.add((cn, ce))
        if an != EXPECTED_AUTHOR_NAME or ae != EXPECTED_AUTHOR_EMAIL:
            bad_identity.append({"commit": sha, "role": "author", "name": an, "email": ae})
        if cn != EXPECTED_AUTHOR_NAME or ce != EXPECTED_AUTHOR_EMAIL:
            bad_identity.append({"commit": sha, "role": "committer", "name": cn, "email": ce})
        for match in _FORBIDDEN_TRAILER_RE.finditer(body):
            bad_trailers.append({"commit": sha, "trailer": match.group(1)})

    issues: list[str] = []
    if len(authors) > 1:
        issues.append(f"multiple author identities in {rev_range}: {sorted(authors)}")
    if len(committers) > 1:
        issues.append(f"multiple committer identities in {rev_range}: {sorted(committers)}")
    if bad_identity:
        issues.append(f"{len(bad_identity)} commit author/committer mismatch(es) in {rev_range}")
    if bad_trailers:
        issues.append(f"{len(bad_trailers)} forbidden trailer(s) found in {rev_range}")

    return {
        "range": rev_range,
        "commit_count": count,
        "unique_authors": [{"name": n, "email": e} for n, e in sorted(authors)],
        "unique_committers": [{"name": n, "email": e} for n, e in sorted(committers)],
        "bad_identity": bad_identity,
        "bad_trailers": bad_trailers,
        "issues": issues,
        "ok": len(issues) == 0,
    }


def _handle_nix(args: argparse.Namespace) -> dict[str, Any] | tuple[int, dict[str, Any]]:
    action: str = args.action
    dry_run = bool(opt(args, "dry_run", False))
    use_json = bool(opt(args, "json", False))
    verbose = bool(opt(args, "verbose", False))

    script = safe_subpath(repo_root(), "tools/nix-gc.sh")
    if not script.is_file():
        raise CliError(f"nix-gc helper script not found: {script}", exit_code=1)

    if action == "run":
        cmd = list(args.cmd or [])
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            raise CliError("metaflux nix run requires -- <cmd...>", exit_code=2)
        argv = ["bash", str(script), "exec", args.shell]
        for keep_var in args.keep:
            argv.extend(["--keep", keep_var])
        argv.extend(["--", *cmd])
        res = run_cmd(argv, dry_run=dry_run, cwd=repo_root(), capture=False, check=False, verbose=verbose)
        return (
            0 if dry_run else res.returncode,
            {
                "action": "run",
                "shell": args.shell,
                "dry_run": dry_run,
                "command": argv,
                "returncode": res.returncode,
            },
        )

    subcmd = "prune-workspace" if action == "prune" else action
    argv = ["bash", str(script), subcmd]

    if action == "status":
        if args.fast:
            argv.append("--fast")
        if args.deep:
            argv.append("--deep")
    elif action == "pin":
        if args.shells:
            argv.extend(["--shells", args.shells])
        if args.all:
            argv.append("--all")
        if args.force:
            argv.append("--force")
    elif action == "prune":
        if args.tier:
            argv.extend(["--tier", args.tier])
        if args.categories:
            argv.extend(["--categories", args.categories])
        if args.keep_days is not None:
            argv.extend(["--keep-days", str(args.keep_days)])
        if args.min_age_hours is not None:
            argv.extend(["--min-age-hours", str(args.min_age_hours)])
        if args.apply and not dry_run:
            argv.append("--yes")
        else:
            argv.append("--dry-run")

    if use_json:
        argv.append("--json")

    res = run_cmd(
        argv,
        dry_run=dry_run,
        cwd=repo_root(),
        capture=use_json,
        check=False,
        verbose=verbose,
    )
    payload: dict[str, Any] = {
        "action": action,
        "script_command": subcmd,
        "dry_run": dry_run or (action == "prune" and not args.apply),
        "command": argv,
        "returncode": res.returncode,
    }
    if use_json and not dry_run:
        raw_out = (res.stdout or "").strip()
        if raw_out:
            try:
                payload["report"] = json.loads(raw_out)
            except json.JSONDecodeError:
                payload["stdout"] = res.stdout
        if res.stderr:
            payload["stderr"] = res.stderr
    return (0 if dry_run else res.returncode, payload)


def _handle_git(args: argparse.Namespace) -> dict[str, Any] | tuple[int, dict[str, Any]]:
    action: str = args.action
    dry_run = bool(opt(args, "dry_run", False))
    use_json = bool(opt(args, "json", False))
    verbose = bool(opt(args, "verbose", False))
    root = repo_root()

    if action == "status":
        st = run_cmd(
            ["git", "status", "--short", "--branch"],
            cwd=root,
            capture=True,
            check=False,
            verbose=verbose,
        )
        if st.returncode != 0:
            raise CliError(f"git status failed: {(st.stderr or '').strip()}", exit_code=1)
        return {
            "action": "status",
            "lines": (st.stdout or "").splitlines(),
            "output": st.stdout or "",
        }

    if action == "check-identity":
        name = _git_config_local("user.name")
        email = _git_config_local("user.email")
        ok, issues = check_git_identity_values(name, email)
        result: dict[str, Any] = {
            "action": "check-identity",
            "local_name": name,
            "local_email": email,
            "expected_name": EXPECTED_AUTHOR_NAME,
            "expected_email": EXPECTED_AUTHOR_EMAIL,
            "issues": list(issues),
            "ok": ok,
        }
        rev_range: str | None = args.range
        if args.all_main and not rev_range:
            rev_range = "main"
        elif args.all_main and rev_range:
            raise CliError("pass either --range or --all-main, not both", exit_code=2)
        if rev_range:
            history = _inspect_commit_range(rev_range)
            result["history"] = history
            result["issues"].extend(history["issues"])
            result["ok"] = result["ok"] and history["ok"]
        return (0 if result["ok"] else 1, result)

    if action == "commit":
        if dry_run:
            raise CliError("git commit does not support --dry-run mutations", exit_code=2)
        if not args.message:
            raise CliError("git commit requires --message", exit_code=2)
        validate_commit_message(args.message)
        name = _git_config_local("user.name")
        email = _git_config_local("user.email")
        ok, issues = check_git_identity_values(name, email)
        if not ok:
            raise CliError(
                "local git identity check failed: " + "; ".join(issues),
                exit_code=1,
                details={"issues": issues},
            )
        if args.paths:
            add_res = run_cmd(
                ["git", "add", "--", *args.paths],
                cwd=root,
                capture=True,
                check=False,
                verbose=verbose,
            )
            if add_res.returncode != 0:
                raise CliError(
                    f"git add failed: {(add_res.stderr or add_res.stdout or '').strip()}",
                    exit_code=1,
                )
        diff_res = run_cmd(
            ["git", "diff", "--cached", "--quiet"],
            cwd=root,
            capture=True,
            check=False,
        )
        if diff_res.returncode == 0:
            raise CliError("no staged changes to commit", exit_code=2)
        if diff_res.returncode not in (0, 1):
            raise CliError(
                f"git diff --cached failed: {(diff_res.stderr or '').strip()}",
                exit_code=1,
            )
        commit_cmd = ["git", "commit", "-m", args.message]
        res = run_cmd(
            commit_cmd,
            cwd=root,
            capture=use_json,
            check=False,
            verbose=verbose,
        )
        return (
            res.returncode,
            {
                "action": "commit",
                "command": commit_cmd,
                "returncode": res.returncode,
                "stdout": res.stdout,
                "stderr": res.stderr,
            },
        )

    # action == "push-all"
    if args.force:
        raise CliError(
            "plain --force push is forbidden; use --force-with-lease together with --confirm-force",
            exit_code=2,
        )
    if args.force_with_lease and not args.confirm_force:
        raise CliError(
            "--force-with-lease requires explicit --confirm-force",
            exit_code=2,
        )
    if args.confirm_force and not args.force_with_lease:
        raise CliError(
            "--confirm-force only applies when paired with --force-with-lease",
            exit_code=2,
        )

    remotes = list(args.remotes)
    branch: str = args.branch
    results: list[dict[str, Any]] = []
    all_ok = True
    for remote in remotes:
        push_cmd = ["git", "push"]
        if args.force_with_lease and args.confirm_force:
            push_cmd.append("--force-with-lease")
        push_cmd.extend([remote, branch])
        res = run_cmd(
            push_cmd,
            dry_run=dry_run,
            cwd=root,
            capture=use_json,
            check=False,
            verbose=verbose,
        )
        ok = dry_run or res.returncode == 0
        if not ok:
            all_ok = False
        results.append(
            {
                "remote": remote,
                "branch": branch,
                "command": push_cmd,
                "returncode": res.returncode,
                "ok": ok,
                "stdout": res.stdout if use_json and not dry_run else None,
                "stderr": res.stderr if use_json and not dry_run else None,
            }
        )
    return (
        0 if all_ok else 1,
        {
            "action": "push-all",
            "branch": branch,
            "force_with_lease": bool(args.force_with_lease and args.confirm_force),
            "dry_run": dry_run,
            "results": results,
            "ok": all_ok,
        },
    )


def _handle_package(args: argparse.Namespace) -> dict[str, Any] | tuple[int, dict[str, Any]]:
    kind: str = args.kind
    dry_run = bool(opt(args, "dry_run", False))
    use_json = bool(opt(args, "json", False))
    use_nix = bool(opt(args, "nix", False))
    verbose = bool(opt(args, "verbose", False))

    builder = safe_subpath(repo_root(), "packaging/build.py")
    if not builder.is_file():
        raise CliError(f"packaging builder script not found: {builder}", exit_code=1)

    py_bin = "python3" if use_nix else sys.executable
    argv = [
        py_bin,
        "-B",
        str(builder),
        "--kind",
        kind,
        "--build-dir",
        str(args.build_dir),
        "--output-dir",
        str(args.out_dir),
    ]
    for fmt in args.formats or []:
        argv.extend(["--format", fmt])
    if args.target_sdk:
        argv.extend(["--target-sdk", str(args.target_sdk)])
    if args.generic_toolchain:
        argv.extend(["--generic-toolchain", str(args.generic_toolchain)])
    if use_nix:
        argv = nix_wrap(argv, shell="default")

    res = run_cmd(
        argv,
        dry_run=dry_run,
        cwd=repo_root(),
        capture=use_json,
        check=False,
        verbose=verbose,
    )
    payload: dict[str, Any] = {
        "action": "package",
        "kind": kind,
        "dry_run": dry_run,
        "command": argv,
        "returncode": res.returncode,
    }
    if use_json and not dry_run:
        payload["stdout"] = res.stdout
        payload["stderr"] = res.stderr
    return (0 if dry_run else res.returncode, payload)


def _handle_harness(args: argparse.Namespace) -> dict[str, Any] | tuple[int, dict[str, Any]]:
    action: str = args.action
    dry_run = bool(opt(args, "dry_run", False))
    verbose = bool(opt(args, "verbose", False))

    agentctl = safe_subpath(repo_root(), ".agent/repo_entry/repo_agentctl.py")
    if not agentctl.is_file():
        raise CliError(f"harness entrypoint not found: {agentctl}", exit_code=1)

    inner: list[str] = ["python3", "-B", str(agentctl), "--json"]
    if action == "inspect":
        inner.append("inspect")
    elif action == "verify-index":
        inner.extend(["index", "--repo-verify"])
    else:
        inner.append("index")
        if args.brief:
            inner.extend(["--repo-brief", args.brief])
        if args.query:
            inner.extend(["--repo-query", args.query])
        if args.path:
            inner.extend(["--repo-path", args.path])
        if args.check:
            inner.extend(["--repo-check", args.check])

    argv = nix_wrap(inner, shell="default")
    res = run_cmd(
        argv,
        dry_run=dry_run,
        cwd=repo_root(),
        capture=True,
        check=False,
        verbose=verbose,
    )
    payload: dict[str, Any] = {
        "action": action,
        "read_only": True,
        "dry_run": dry_run,
        "command": argv,
        "returncode": res.returncode,
    }
    if not dry_run:
        raw_out = (res.stdout or "").strip()
        if raw_out:
            try:
                payload["report"] = json.loads(raw_out)
            except json.JSONDecodeError:
                payload["stdout"] = res.stdout
        if res.stderr:
            payload["stderr"] = res.stderr
    return (0 if dry_run else res.returncode, payload)


def register(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register operations subcommands (nix, git, package, harness)."""
    nix_p = subparsers.add_parser(
        "nix",
        help="Project-scoped Nix GC, devShell pinning, and cached shell execution",
    )
    nix_p.add_argument("action", choices=("status", "doctor", "pin", "prune", "run"))
    nix_p.add_argument("--fast", action="store_true", help="Skip workspace du for status")
    nix_p.add_argument("--deep", action="store_true", help="Include dead /nix/store path count")
    nix_p.add_argument("--apply", action="store_true", help="Execute prune deletions (default is dry-run)")
    nix_p.add_argument("--shell", default="default", help="devShell name for nix run")
    nix_p.add_argument("--shells", help="Space-separated shells for pin")
    nix_p.add_argument("--all", action="store_true", help="Pin all configured devShells")
    nix_p.add_argument("--force", action="store_true", help="Force refresh pinned devShells")
    nix_p.add_argument("--tier", choices=("safe", "deep"), help="Prune cleanup tier")
    nix_p.add_argument("--categories", help="Comma-separated prune categories")
    nix_p.add_argument("--keep-days", type=int, default=None, help="Retention days for deep prune")
    nix_p.add_argument("--min-age-hours", type=float, default=None, help="Minimum entry age in hours")
    nix_p.add_argument("--keep", action="append", default=[], help="Extra env var to preserve for nix run")
    add_common_flags(nix_p)
    nix_p.add_argument("cmd", nargs=argparse.REMAINDER, help="Command for nix run after --")
    nix_p.set_defaults(handler=_handle_nix)

    git_p = subparsers.add_parser(
        "git",
        help="Repository Git status, identity enforcement, commits, and multi-remote pushes",
    )
    git_sub = git_p.add_subparsers(dest="action", required=True)

    git_status = git_sub.add_parser("status", help="Show concise branch and working-tree status")
    add_common_flags(git_status)
    git_status.set_defaults(handler=_handle_git)

    git_ident = git_sub.add_parser(
        "check-identity",
        help="Verify local Git identity and optional commit range authorship/trailers",
    )
    git_ident.add_argument("--range", help="Git revision range to audit")
    git_ident.add_argument("--all-main", action="store_true", help="Audit all commits reachable from main")
    add_common_flags(git_ident)
    git_ident.set_defaults(handler=_handle_git)

    git_commit = git_sub.add_parser(
        "commit",
        help="Create a verified Conventional Commit without bypassing hooks",
    )
    git_commit.add_argument("--message", required=True, help="Conventional Commit message")
    git_commit.add_argument("--paths", nargs="+", help="Optional paths to stage before committing")
    add_common_flags(git_commit)
    git_commit.set_defaults(handler=_handle_git)

    git_push = git_sub.add_parser(
        "push-all",
        help="Push branch to configured remotes (force-with-lease requires explicit confirmation)",
    )
    git_push.add_argument("--remotes", nargs="+", default=["origin"])
    git_push.add_argument("--branch", default="main")
    git_push.add_argument("--force", action="store_true", help=argparse.SUPPRESS)
    git_push.add_argument("--force-with-lease", action="store_true")
    git_push.add_argument("--confirm-force", action="store_true")
    add_common_flags(git_push)
    git_push.set_defaults(handler=_handle_git)

    pkg_p = subparsers.add_parser(
        "package",
        help="Build reproducible MetaFlux release packages via packaging/build.py",
    )
    pkg_p.add_argument("kind", choices=("complete", "provider"))
    pkg_p.add_argument("--build-dir", required=True, help="CMake build directory")
    pkg_p.add_argument("--out-dir", required=True, help="Output directory for built packages")
    pkg_p.add_argument(
        "--formats",
        nargs="+",
        choices=("deb", "rpm", "tar", "all"),
        help="Package formats to emit",
    )
    pkg_p.add_argument("--target-sdk", help="Target SDK manifest/directory (for complete)")
    pkg_p.add_argument("--generic-toolchain", help="Generic LLVM toolchain path (for complete)")
    add_common_flags(pkg_p)
    pkg_p.set_defaults(handler=_handle_package)

    harness_p = subparsers.add_parser(
        "harness",
        help="Read-only harness inspection and index queries (no review/approval mutations)",
    )
    harness_p.add_argument("action", choices=("inspect", "index", "verify-index"))
    harness_p.add_argument("--brief", help="Action brief topic or path for index")
    harness_p.add_argument("--query", help="Search query for index")
    harness_p.add_argument("--path", help="Repo path reverse-lookup for index")
    harness_p.add_argument("--check", help="Check ID lookup for index")
    add_common_flags(harness_p)
    harness_p.set_defaults(handler=_handle_harness)
