# MetaFlux Agent Harness

`agent/` is the project delivery harness. It validates goal decompositions from
the host agent or a planner command, runs executable leaves in isolated Nix
environments, records evidence, integrates verified children, and advances the
project only after delivery.

The `repo` prefix marks interfaces specific to this repository. Runtime scratch
files live in `agent_tmp/`, the harness temporary directory.

## Project navigation

Start with the [project README](../README.md) for the current architecture and
full-model measurements, then the [capability scan](../docs/architecture/module-capabilities.md)
and [plugin contracts](../docs/architecture/plugin-architecture.md).
The [project guide](repo_project/repo-readme.md) maps implementation owners,
GPU checks and retained serving/bandwidth contracts.

The measured ggml AMD route and the CUDA service route have different hosts
and qualification. The [GPU report](../docs/performance/2026-11-10-gpu-midsize.md)
records the delivered short-context result, rejected baseline and corrected
kernel evidence. Aggregate concurrent throughput does not complete the retained
single-stream target. These guides explain evidence; Goal remains the sole
accepted-progress authority.

## Public flow

```text
inspect -> self-check -> human review -> run -> settle -> deliver
                                           ├-> handoff
                                           └-> replan
```

The only project task states are `ready`, `implementing`, `checking`, `blocked`,
and `delivered`. Dependency waiting is derived from the graph. Agent, lease,
attempt, worktree, and candidate data belongs to the scheduler and never defines
project progress.

The runtime enforces a workspace admission gate before product work.
`self-check` runs an isolated lifecycle rehearsal; a new Harness version stops
for human review. An identical healthy recheck retains its existing approval.
`review` records an explicit decision for that exact report without claiming a
task. A changed harness/Nix configuration requires a new check; normal task
advancement retains approval. This gate adds no product task states or progress.
The Skill at `.agents/skills/repo-agent-conformance/SKILL.md` guides the same CLI.

## Layout

- `repo_engine/`: task graph, scheduler, Nix environment, execution, evidence,
  integration, and delivery services.
- `repo_entry/`: `repo_agentctl.py` and the host hook.
- `repo-goal.json`: product objective and accepted results.
- `repo_project/`: plan, owners, constraints, risk profiles, and product facts.
- `repo_adapters/`: Codex, Claude, ZCode, generic, and DeepSeek Harness mappings.
- `repo_schemas/`: machine-readable project and scheduler contracts.
- `repo_tests/`: behavior and contract tests.
- `agent_tmp/`: ignored evidence, findings, integration records, delivery receipts,
  and scheduler context.

## Operating rules

1. Every task has an outcome, scope, owner, risk, and acceptance checks.
2. Workers edit only their assigned worktree and report actual command output.
3. `run` binds the task to a Flake profile, records the environment digest, and
   resumes the same lease for checks and challenge after implementation when
   `--repo-execute --repo-lease-id` is used.
4. `handoff` preserves the full attempt for another agent.
5. `settle` performs candidate challenge or parent integration.
6. `deliver` requires a clean root, fresh evidence, and a verified parent.
7. If an optional local, Git-excluded [GEMINI.md](../GEMINI.md) exists at the
   repository root, read and follow its local operator rules before committing
   or publishing.

`repo-goal.json` is the product objective and accepted-progress authority.
`repo_project/repo-plan.json` is the recursive orchestration graph. Git history
retains prior states; the working harness contains one current operating model.

A user-requested objective change can activate a new coordination root through
`replan`, retaining earlier task contracts, failure budgets and evidence in the
same plan and scheduler. Retained roots stay read-only and do not contribute
to active scheduling or acceptance. See the root-activation fields and boundary
in `repo_entry/repo-protocol.md`.

## Automatic acceptance checks

Tasks declare `repo_acceptance` as `check:<id>`. The harness automatically binds
missing `repo_checks` to `repo_checkctl.py`; `run --repo-execute` and parent
`settle` need no manually supplied check commands. Task-specific commands remain
supported, and required acceptance checks are never optional.

The runner derives an existing CMake preset from the task's Nix profile and risk
(`provider`, `vulkan`, `release`, or `dev`), discovers CTest tests, builds, then
runs the matching tests.
A test binds through a `.<id>` name segment or an exact `check:<id>` CTest label.
No match, a build failure, a skipped/disabled test, or a failed test fails the
acceptance check. JUnit results and their digest stay in `agent/agent_tmp/`.
The implementing Agent supplies missing regression tests as part of the task;
a generic passing suite does not stand in for an unrelated acceptance target.
Replan regenerates automatic commands when acceptance or risk changes. Actual
hardware and benchmark evidence is still required by the challenge policy.

## Implementation ownership

- `repo_admission.py` owns the one runtime self-check/review gate;
  `repo_conformance.py` runs qualification and `repo_rehearsal.py` exercises it.
- `repo_lifecycle.py` owns all persisted task status changes and ancestor aggregation.
  Plan views derive dependency waiting without modifying the input graph.
- `RepoIntegrator` is the only project integration API. Its internal candidate
  selection and integration implementation lives in `repo_integration.py`.
- `RepoScheduler` owns leases, attempts, worktrees, events, and graph mutations.
- `repo_executor.py` provides the shared check and evidence pipeline for leaves
  and integration worktrees.
- Adapters translate host events into project actions at the same admission gate. Host event names
  remain transport metadata, with no separate project lifecycle.

Goal, plan, and scheduler records are the current project/execution facts.
Risk profiles select challenge plugins at runtime. Owner cards describe source
responsibilities; executable checks are declared on each task. Manifest and
project profile describe entrypoints and project context. The CLI and JSON
schemas define the operation and data contracts.

Commands execute directly on the host through the pinned Nix environment.
The hook checks the working directory, literal command paths, redirections,
quoted inline paths, and resolved native read/edit targets. It sets
repository-local temporary/cache paths. External directories need explicit
human approval with a read or write scope and purpose. `agentctl review` records
or revokes those grants on the exact current self-check report; the single
ignored `agent_tmp/harness/repo-admission.json` contains them. Changed harness
inputs invalidate these grants; an identical healthy recheck retains them,
while pending or failed health checks suspend access. Declare external shell targets with `--repo-read-path` or
`--repo-write-path`. Every shell write target must follow the granted scope;
computed paths and script-internal writes remain the executing Agent's rule
obligation. The launcher performs no syscall containment. Host `ps` and separate
hook commands see the actual PIDs.
For debugging, use the write hook with
`ps -eo pid,ppid,pgid,etime,pcpu,stat,wchan:24,args --forest`, then inspect the
selected PID's command and working directory through `/proc/<pid>/cmdline` and
`/proc/<pid>/cwd` after human approval of the external diagnostic directory.
Existing processes retain the environment they started with
until they finish or are restarted.

Long checks renew their lease automatically. Integration holds only a parent
lock while Git and Nix commands run; scheduler transactions remain short.
Plan mutations persist a rollback snapshot before replacing the plan, and the
next operation restores it after an interrupted SQLite commit. Completed
mutations retain digests rather than another copy of project progress.

Environment evidence is bound to the committed Nix inputs and shell profile.
Execution uses the saved Flake revision and rejects changed Nix inputs. Project
acceptance counts root checks backed by an exact delivery receipt in the main
tree; additional agents, attempts, or hierarchy levels do not increase it.

All scheduler-created worktrees, integration trees, locks, evidence, and
runtime databases stay under `agent/agent_tmp/`. The scheduler rejects any
derived path outside that boundary before creating it.
Acceptance and host-helper entries verify current admission against a real
live lease or recorded parent integration. Copying an old context does not
authorize execution. Completed worktree cleanup checks shared attempts and
leases; active or recoverable handoff worktrees are retained.

Claim verifies completed dependencies and merges their checked commits into
the new worktree before recording its base revision. A leaf's implementation
scope excludes these upstream outputs. Merge conflicts block the task and
retain all worktrees and diagnostics. Every successful CLI action derives its
next action from the current project graph, including nested integrations.

`replan` accepts a structured patch or invokes a stateless planner through
`--repo-decompose-command` in the parent's Nix profile. The planner receives
Goal, parent, current plan, tracked source paths, project profile and owner cards
as JSON and returns a patch. The planner reads actual implementation and test
files before choosing scope; an owner name is not a directory mapping. Semantic decomposition
belongs to that agent or planner; the harness has no embedded model service.
It validates the resulting graph as a whole, independent of output order.
Failed decomposition records a blocked parent and can be retried with `replan`.

Leaf scopes name the implementation, test and build paths needed for their
outcome, including changes across owners. Parent integration scope includes
all descendant scopes automatically, so it can carry their checked commits.

Leaf tasks inherit ancestor prerequisites. Scope overlap is allowed for
dependency-ordered tasks and alternative candidates in the same group;
parallel independent tasks require disjoint scopes. Replan invalidates checked
downstream results when an upstream contract changes and requires handoff of
active dependents first. Parent integration executes its declared `repo_checks`
when no explicit check override is supplied.

Replan can add an unclaimed child while sibling tasks are running. Validated
edits keep unaffected leases active. A changed interrupted task starts a fresh
attempt and retains its old worktree as diagnostic history. Integration checks
revalidate the parent contract before accepting a result.
