# Agent Harness Protocol

`repo_agentctl.py` is the single project entrypoint. It owns rehearsal, human admission, and project operations:

```text
inspect -> admission if needed -> run --repo-execute (leaf)
                              -> settle -> deliver (parent)
                              -> handoff / replan (when needed)
```

`inspect` reports the project objective, acceptance progress, delivered blocks,
active or blocked product tasks, and one next project action. `--detail` adds
scheduler diagnostics and the full plan. Default output includes compact leaf
summaries and `repo_next_action_args`. Before admission, the next action is `self-check` or
`review`, while the product task graph and acceptance progress remain visible.
Each task exposes derived `repo_claimable` and `repo_waiting_on`; a stored
`ready` task with unfinished dependencies is waiting and cannot be claimed.

`self-check` runs the Nix-bound conformance suite and a recursive fixture
rehearsal and records the exact report. A new Harness version stops at
`awaiting-human-review`. `--full` adds the independent architecture CTests;
Python contract, adapter and boundary tests run once in the full Python suite.
Pending or failed checks block product work. A healthy recheck of identical
approved Harness/Nix content retains the original exact-report approval.

`review --repo-report PATH --repo-decision approve|reject --repo-reviewer NAME`
records the explicit human decision for the current passed report. It does not
claim a task. An Agent records approval only after explicit human approval of
that report. Adapter events cannot perform review. This is a local workspace
gate, not an authenticated reviewer identity service.

The CLI rejects `run`, `replan`, `settle`, and `deliver` until admission is
approved. `inspect` and recovery `handoff` stay available. Approval is bound to
the report digest, workspace, harness policy, and Nix inputs. Changed inputs
require another self-check and review when they affect execution, policy,
formal acceptance, normative instructions, hooks or Nix. Product Goal/plan
records, explanatory `repo-readme.md` files and development-only regression
modules are excluded from the approval digest. Modules used for formal
acceptance, test helpers and package entry files remain included. Every
self-check still runs the complete Python suite. A pending or failed health
check blocks product work; recovery of the same reviewed version retains its
original approval. Batch related Harness fixes before the final full self-check
and submit one report for review, then continue product tasks without per-task
confirmation.
The single admission record lives under `agent/agent_tmp/harness/` and never
contributes to product progress or adds a project task state.

`run` claims one ready execution leaf, creates its isolated worktree, binds the
Nix shell profile, and optionally executes the task checks with `--repo-execute`.
Passing `--repo-lease-id` resumes that agent's existing claim after it has
edited the worktree, so implementation and verification remain one operation.
Passing checks run the task challenge, produce an evidence bundle and findings,
and close the leaf attempt as `delivered` only when the challenge also passes;
the parent remains pending until `settle` integrates it.
Reports distinguish a passed attempt, a delivered leaf, verified parent
integration and publication into the project root. A leaf's branch commit does
not imply that the main branch contains it or that the root goal is accepted.

`handoff` releases an interrupted lease while preserving the worktree, branch,
attempt, evidence, and event history for the next agent.

The scheduler retains at most three attempt branches per task when creating a
new worktree, counted from Git refs across all contracts, including branches
whose worktrees have been removed. Same-contract recovery reuses its branch
and worktree and remains available at or above this limit. Existing excess
branches are preserved, but no additional branch is created for that task.
Changing the contract does not free a branch slot. This storage limit is
independent of the repair budget: refusal to create a branch adds no attempt
or verified failure. Retiring a historical branch requires reviewing its unique
commits, dirty work, dependency use and retained evidence; the scheduler does
not automatically delete them. A failed claim removes its newly created
worktree and unchanged branch, without deleting a branch that has advanced.

The default repair budget is three verified failures per task contract. Ordinary
handoff, lease expiry and infrastructure interruption do not spend it. Contract
changes start a new budget; unrelated plan revisions do not.
Ordinary reclaim preserves the recorded source/dependency baseline and Nix
environment. After deliberately incorporating a new main or dependencies,
claim with `run --repo-refresh-baseline`. The baseline is constructed explicitly
from main and verified dependency commits, excluding the task's own edits.
Missing dependency provenance blocks recovery instead of hiding differences.

`settle` selects and challenges a candidate group or integrates ordinary child
tasks into a parent worktree. Parent acceptance checks run in that integration
worktree. Only a successful parent integration advances the project graph.

`replan` applies a validated recursive patch or deterministic decomposer output.
It updates the task graph revision and invalidates affected execution facts.

For an explicitly requested new objective, the same patch may add a new
coordination root and set `repo_activate_root_task_id`. `repo_plan_context`
supplies the new `repo_plan_id`, `repo_initiative`, and `repo_work_item`.
The patch's `repo_parent_task_id` identifies the previous active root. This
operation requires all leases to be handed off and pending parent integrations
to finish. It adds only the new root and its descendants; it cannot edit or
remove any existing task or import retained task results as new dependencies.
Shared source scopes are checked within the new active graph.

The plan records `repo_active_root_task_id` and retains the previous roots and
task contracts verbatim, including their five-state lifecycle values. Retained
roots are read-only execution context: claim, resume, selection, integration,
and publication use the active graph. Retention does not change failure budgets,
attempts, evidence, branches, or worktrees. `inspect` reports the active objective
and labels retained roots; `inspect --detail` still exposes the complete plan
and scheduler history. A switch is not a new attempt at any retained contract.
The parent updates the canonical Goal to the requested objective and commits
the coherent Goal/plan before claiming new product work. Git retains the prior
Goal; no parallel progress ledger is created.

`deliver` fast-forwards the verified parent integration into the clean project
root and writes the delivery identity. Publication can remain local, create a
commit, or invoke the configured canonical transport. Before committing or
publishing, also read and follow any optional local, Git-excluded `GEMINI.md`
present at the repository root.

Task states are only `ready`, `implementing`, `checking`, `blocked`, and
`delivered`. Dependency waiting is derived from the graph. Agent, lease, attempt,
worktree, event, and candidate values are scheduler facts, not project states.

All execution commands run through the repository Flake. An attempt records the
selected shell profile, Flake revision, environment digest, base revision, actual
HEAD, command output, and evidence digest.

The ignored runtime directory `agent/agent_tmp/` contains evidence, findings,
integration records, delivery receipts, and scheduler context. Product goal and
plan files remain versioned and workers only read the goal.

The repository workspace is the default scope for project file access. The
shared PreToolUse hook `repo_write_hook.py` checks resolved native read/edit
targets and literal shell paths, including redirections and quoted inline
code. Commands execute directly with a checked working directory.
The human-approved `repo_read_only_directories` in
`agent/repo_project/repo-profile.json` grants persistent read access to
`/home/amamiya/.codex/`, including attachments, independently of product
admission. It does not grant write access or follow symlinks into another
directory. Other external directories require an explicit human decision
specifying read or write access and purpose. Repository
`agent/agent_tmp/tmp` and `agent/agent_tmp/cache` supply temporary storage and
caches; direct CLI entries prepare the same context. Agents are responsible for
keeping every shell write target inside the workspace or an approved write
directory. Declare external targets with `--repo-read-path` or
`--repo-write-path` before `--`. The hook does not parse
computed paths, script internals or arbitrary subprocess behavior; these remain
the invoking Agent's rule obligation. It performs no kernel filesystem isolation. Actual
host process IDs and normal device access remain available for debugging.
Unknown file tool contracts are denied until classified; web and host
presentation tools are outside the file hook matcher. Nix/system dependency
loading belongs to the authorized execution environment.

After explicit human approval, record the directory decision through the
existing `review --repo-report EXACT_REPORT --repo-decision approve
--repo-reviewer HUMAN_NAME --repo-path ABS_DIRECTORY --repo-access read|write
--repo-reason PURPOSE`. On the same review command, use `--repo-revoke-path
ABS_DIRECTORY --repo-reason PURPOSE` to revoke it. A directory decision can
extend an already approved current report. The single ignored
`agent/agent_tmp/harness/repo-admission.json` contains these grants in its
review; changed Harness/Nix content invalidates them. Pending or failed health
checks suspend access; a healthy unchanged recheck retains the original grants.
Read permission never permits writes,
and retargeting a symlink does not move a grant. Agents do not approve themselves
or edit this record to manufacture permissions. Harness worktrees, caches and
result files continue to use repository-local paths.

Codex, Claude and ZCode hook registrations are tracked in their project configuration.
Automatic host hooks check the event's `cwd` (falling back to the invoking
directory) before running any project checks or preparing runtime directories.
They apply only inside this workspace with the same Git common directory.
Other projects, nested independent repositories and external worktrees receive
no output, command rewriting or runtime writes. External file grants do not
expand hook scope. The Git pre-commit hook uses the same workspace/common-dir
boundary and the hooksPath remains in the repository-local Git configuration.
Changed Codex hook definitions require host trust review (`/hooks`). Repository
configuration does not change an already-running host's permissions or protect
tool paths that the host excludes from hooks. The Codex project configuration
uses direct host execution; directory grants are checked by the hook. Any
additional host permission prompt is managed by that application and must match
the human's explicit decision.

The repository Skill `.agents/skills/repo-agent-conformance/SKILL.md` guides
this same `self-check` and human review flow. Its implementation lives in
`repo_engine/repo_conformance.py`, `repo_rehearsal.py`, and `repo_admission.py`;
there is no standalone Skill runtime. Reports are stored under ignored
`agent/agent_tmp/skill-tests/`.

## Automatic acceptance binding

`repo_acceptance: ["check:<id>"]` produces executable `repo_checks` automatically.
`repo_checkctl.py` configures and builds the task's CMake preset and executes
CTest tests matching a `.<id>` name segment or the exact `check:<id>` label.
Parent integration uses the same binding. Absent, skipped, disabled or failing
tests fail acceptance; the implementing Agent adds the required regression test
and retries within the existing lifecycle. Optional commands cannot discharge
required acceptance. Explicit task checks remain available for non-CTest tools.
The internal checker and host-helper entry require current human admission
and a real active task lease or recorded parent integration. They reject
missing, invented, expired, handed-off, or contract-mismatched execution
contexts before running commands. Invoke acceptance through `run` or `settle`.

Successful acceptance tests may emit a JSON object with `repo_metadata` on a
standalone stdout line. The existing measurement sections `benchmark`,
`hardware` and `qualification` are collected from selected CTest JUnit output
and captured command output into `repo_metadata.repo_check_metadata[check_id]`
in the evidence bundle used by leaf and parent challenge. A section must be an
object; conflicting summaries within one check fail validation. Dev and Release
checks retain distinct summaries and raw artifacts.
Emit one canonical summary per section, with detailed samples nested inside it.
Failed commands and skipped tests supply no successful measurements. Execution
identity, changed paths and accepted progress always come from the harness.
Serving quality reports input tokens separately from scored prediction tokens.
Route acceptance replays digest-bound raw logs: quality and generation counts
have separate scopes, and generation prefill plus decode equals generation
dispatches. Layer and projection coverage requires named target and successful
dispatch events for every graph. For the pinned single-sequence workload, the
first GPU query starts each graph and its input row count determines prefill
(more than one row) or decode (one row). Output-row selection can reduce a
prefill's final FFN to one row; those operators retain the graph's phase.
Small client warmup graphs are also prefill computations. Historical unnamed
logs expose unverified shape buckets and do not establish phase or layer coverage.
Copied counts or a coverage string supply no
proof. The policy requires explicit CPU-retention observations for W4 routing.

Example checker output (values must come from its actual assertions and
measurements):

```json
{"repo_metadata":{"benchmark":{"repo_status":"passed","repo_decode_tokens_per_second":55.2},"qualification":{"repo_status":"passed"}}}
```

A passing exit code without benchmark/qualification output does not create
those measurements and still fails the corresponding challenge.
