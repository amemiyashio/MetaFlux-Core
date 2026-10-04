# MetaFlux Agent Harness

This directory contains the project-specific Agent Harness for MetaFlux. It
coordinates implementation, verification, challenge, delivery, and recovery
for Codex, Claude, ZCode, DeepSeek Harness, and generic Agent clients.

## Public flow

```text
inspect -> run -> settle -> deliver
```

The executable task graph uses one project lifecycle vocabulary:
`ready`, `implementing`, `checking`, `blocked`, and `delivered`. Dependency
waiting is a derived view (`repo_planned_tasks`); repair is a finding with
`repo_next_action=repair-findings`. Agent, lease, attempt and worktree data
are execution diagnostics and never define project progress.

## Layout

- `repo_engine/`: task context, state transitions, evidence, findings, diagnostics,
  and Git boundaries.
- `repo_entry/`: the `repo_agentctl` command and lifecycle hook.
- `repo_project/`: MetaFlux repo goal, owners, constraints, risk profiles, and current
  product facts.
- `repo_workflows/`: concise contracts for each public operation.
- `repo_adapters/`: normalized mappings for supported Agent harnesses.
- `repo_schemas/`: machine-readable task, state, evidence, finding, delivery, and
  adapter contracts.
- `repo_tests/`: Harness contract and behavior tests.
- `repo_tmp/`: ignored `repo-run.json`, evidence, diagnostics, delivery artifacts,
  and scheduler context.

## Operating rules

1. Start with an objective, scope, owner, risk, and success condition.
2. Keep implementation inside the task scope.
3. Record actual command output as evidence.
4. Challenge only the checks selected by the risk profile.
5. Deliver only an exact checked tree with no open blocking finding.
6. Every active operation returns one preferred `next_action`.

Success conditions bind to concrete check results (`check:<id>` or
`check:<id>:<status>`). Performance and hardware challenge inputs are supplied
as JSON metadata; `publication=commit` creates one guarded Git commit,
`publication=publish` pushes that commit to the configured `origin` remote by
default, and `publication=local` records a local delivery identity.

`repo-goal.json` is the single product objective and accepted-progress authority.
Git history retains prior harness designs; this directory contains only the
current operating model.

## Product planning model

`repo-goal.json` keeps four different concerns separate:

- `repo_release` names a product release and its milestone gate. A deferred
  release is not an active implementation state.
- `repo_initiative` names a product direction that can prepare work for a
  release without entering that release gate.
- `repo_work_items` lists independently executable implementation slices. Their
  `repo_progress` is the only current plan progress record.
- `repo_execution` contains epoch, batch, and active task execution state. It
  does not redefine the product plan.

The executable task graph lives in `repo_project/repo-plan.json` and is the
canonical task lifecycle record. `inspect` shows the project view, ready leaves,
blocked work, and next action. `run` prepares the next leaf in an isolated
worktree. `handoff` preserves an interrupted attempt. `settle` performs parent
integration. `replan` applies a deterministic recursive graph patch. Low-level
`plan` and `scheduler` commands are for adapters and diagnostics.

The current initiative is planned, its one work item has completed zero of one
iteration and zero of three acceptance conditions, and there is no active task.

## Multi-agent scheduling

The scheduler coordinates independent execution children around one coordination
task. Dynamic facts are stored in the ignored Git common-directory database
`.git/metaflux-agent-scheduler.sqlite`; `repo-plan.json` remains the only task
lifecycle authority.

```text
repo-agentctl inspect
repo-agentctl run --repo-agent-id A --repo-adapter codex --repo-session-id S
repo-agentctl handoff --repo-agent-id A --repo-lease-id LEASE --repo-reason interrupted
repo-agentctl settle --repo-candidate-group-id GROUP --repo-check "ctest --test-dir BUILD"
repo-agentctl replan --repo-patch PATCH.json
```

Each execution child has one active lease, an isolated `agent/<task>/<attempt>`
branch and a worktree. Handoff releases the lease while retaining its worktree,
commits, snapshots, events and evidence for the next Agent. `scheduler propose`
adds a validated execution child below a coordination node. After candidates
pass acceptance checks, `settle` compares evidence completeness,
blocking findings, priority and stable task ID, and records one winner while
retaining losing diagnostics.
`scheduler cleanup` removes only a completed clean worktree. The selected
candidate worktree stays available for guarded integration; dirty and
incomplete worktrees remain available for handoff.

`repo_acceptance` entries bind required check IDs from the persisted evidence
bundle. A passing progress report includes `--repo-evidence-digest`; the
scheduler verifies that bundle against the candidate worktree HEAD and content
digest, then derives evidence completeness and blocking findings. The configured
30-second heartbeat is the client reporting interval; the 120-second lease
expiry is enforced by the scheduler.

## Nix execution

Each task has an optional `repo_shell_profile`. The project derives it from
owner, risk, scope and task kind when omitted. Profiles are `default`,
`provider`, `runtime`, `release`, `rocm`, `vulkan`, `vulkan-runtime`,
`pytorch-baseline`, `pytorch-frontier`, `vfio-user`, and `linux-debug`.
Checks run through `nix develop .#PROFILE --command ...`; attempt and evidence
records bind the profile, Flake revision and environment digest.
