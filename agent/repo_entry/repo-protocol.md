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
