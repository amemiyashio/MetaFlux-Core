# Agent Harness Protocol

`repo_agentctl.py` is the single project entrypoint. It exposes six operations:

```text
inspect -> run -> settle -> deliver
             \-> handoff
             \-> replan
```

`inspect` reports the project objective, acceptance progress, delivered blocks,
active or blocked product tasks, and one next project action. `--detail` adds
scheduler diagnostics.

`run` claims one ready execution leaf, creates its isolated worktree, binds the
Nix shell profile, and optionally executes the task checks with `--repo-execute`.
Passing `--repo-lease-id` resumes that agent's existing claim after it has
edited the worktree, so implementation and verification remain one operation.
Passing checks run the task challenge, produce an evidence bundle and findings,
and close the leaf attempt as `delivered` only when the challenge also passes;
the parent remains pending until `settle` integrates it.

`handoff` releases an interrupted lease while preserving the worktree, branch,
attempt, evidence, and event history for the next agent.

`settle` selects and challenges a candidate group or integrates ordinary child
tasks into a parent worktree. Parent acceptance checks run in that integration
worktree. Only a successful parent integration advances the project graph.

`replan` applies a validated recursive patch or deterministic decomposer output.
It updates the task graph revision and invalidates affected execution facts.

`deliver` fast-forwards the verified parent integration into the clean project
root and writes the delivery identity. Publication can remain local, create a
commit, or invoke the configured canonical transport.

Task states are only `ready`, `implementing`, `checking`, `blocked`, and
`delivered`. Dependency waiting is derived from the graph. Agent, lease, attempt,
worktree, event, and candidate values are scheduler facts, not project states.

All execution commands run through the repository Flake. An attempt records the
selected shell profile, Flake revision, environment digest, base revision, actual
HEAD, command output, and evidence digest.

The ignored runtime directory `agent/repo_tmp/` contains evidence, findings,
integration records, delivery receipts, and scheduler context. Product goal and
plan files remain versioned and workers only read the goal.

Writes are restricted to the repository workspace. The shared PreToolUse hook
`repo_write_hook.py` checks native edit targets and rewrites shell commands into
the mandatory bubblewrap launcher. Host filesystems are read-only, including
home directories and host `/tmp`; repository `agent/repo_tmp/tmp` and
`agent/repo_tmp/cache` supply temporary storage and caches. CLI entries and check
runners enforce the same boundary independently of host hooks. Missing runtime
support stops the command. Unknown tool contracts are denied until classified.

Codex and Claude hook registrations are tracked in their project configuration.
Changed Codex hook definitions require host trust review (`/hooks`). Repository
configuration does not change an already-running host's permissions or protect
tool paths that the host excludes from hooks. Keep the host in workspace-write
mode as well; never extend writable roots outside the repository.
