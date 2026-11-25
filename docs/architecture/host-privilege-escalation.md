---
status: Current
updated: 2026-10-02
---

# Host Helper Boundary

Host privilege is a narrow utility, separate from the task state machine. The
entry point is [`.agent/repo_entry/repo_host_privilege.py`](../../.agent/repo_entry/repo_host_privilege.py)
and it exposes only the package and driver actions required by existing build
and qualification tools.

The helper validates package names, driver action arity, performance levels,
and repository-local artifact paths before invoking the fixed root-owned
helpers. Benchmark callers use the same entry point; they do not reach into a
workflow directory or duplicate validation.

Repeatable tools remain Nix inputs. A host operation belongs in a task context
with an owner, scope, and captured command output. The harness records the
result as evidence; it does not turn host privilege into another lifecycle
state or acceptance authority.
