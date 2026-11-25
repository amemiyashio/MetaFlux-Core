---
status: Current
updated: 2026-10-05
---

# Agent Harness Execution

MetaFlux uses the rebuilt harness under `.agent/`. The generic engine owns task
state, evidence, diagnostics, and Git boundaries. MetaFlux-specific policy
lives under [`.agent/repo_project/`](../../.agent/repo_project/). The CLI defines
public operations and tests exercise those operations directly.

## Public flow

The project-facing operation path is:

```text
inspect -> run -> settle -> deliver
             ├-> handoff
             └-> replan
```

`run` claims and executes one ready leaf. `handoff` preserves an interrupted
attempt for another agent. `settle` challenges candidates or integrates child
tasks into a parent. `replan` applies one validated task-graph mutation. Only
successful parent integration and delivery advance the project result.

## Project authority

- [`.agent/repo-goal.json`](../../.agent/repo-goal.json) is the single product objective
  and accepted-progress authority.
- [`.agent/repo_project/repo-profile.json`](../../.agent/repo_project/repo-profile.json) maps source
  boundaries and declares the public flow.
- [`.agent/repo_project/repo_owners/`](../../.agent/repo_project/repo_owners/) assigns technical
  responsibility and required evidence to source roots.
- [`.agent/repo_project/repo-risk-profiles.json`](../../.agent/repo_project/repo-risk-profiles.json)
  selects the challenge plugins used at execution and integration boundaries.
- [`.agent/repo_project/repo-product-facts.md`](../../.agent/repo_project/repo-product-facts.md)
  records stable product context without copying progress state.
- [`.agent/repo_project/repo-plan.json`](../../.agent/repo_project/repo-plan.json)
  stores the editable task dependency graph. CRUD edits recompute its execution
  chain but do not advance product acceptance.

Workers read these records to construct a task context. Workers do not update
Goal, allocate accepted product work, or create a second progress ledger. Plan
edits are explicit orchestration changes, separate from acceptance. Scope is
explicit. Each task declares its owner and concrete acceptance commands;
owner cards provide source responsibility and verification guidance.

## Operations

Runtime validation happens at the CLI, plan, evidence, and integration boundaries:

| Workflow | Responsibility |
| --- | --- |
| `inspect` | Show the project objective, acceptance progress, active work, blockers, and next action |
| `run` | Claim a ready leaf, bind its Nix environment, and execute declared checks |
| `handoff` | Preserve an interrupted attempt and return the leaf to the queue |
| `settle` | Challenge candidates or integrate verified children into a parent |
| `replan` | Apply a validated recursive task-graph mutation |
| `deliver` | Publish the exact verified parent result |

The only task states are `ready`, `implementing`, `checking`, `blocked`, and
`delivered`. Challenge and roast produce evidence or findings; they are not
additional states.

## Implementation boundaries

`repo_lifecycle.py` is the single writer of task status changes and ancestor
aggregation. `repo_plan.py` validates graph structure and derives readiness;
reading a plan view leaves the input unchanged.

`RepoIntegrator` owns candidate convergence, parent integration, and delivery.
Its internal implementation lives in `repo_integration.py`. `RepoScheduler`
owns execution resources and graph mutations; it has no integration API.
Leaves and integration worktrees share the check/evidence runner in
`repo_executor.py`.

Replan validates a candidate graph before replacing the current graph. Accepted
contract changes reopen affected results and invalidate their evidence; rejected
edits preserve the accepted results.

Unclaimed children can be added while siblings run. Replan updates unaffected
running attempts to the validated graph without revoking their leases. Changed
interrupted contracts retain their old worktrees but start fresh attempts.
Integration checks compare the current parent contract before committing the
result, so a concurrent contract edit produces a retained diagnostic result.

Manifest and project profile provide entrypoints and context. JSON schemas
define data contracts; risk profiles select runtime challenge plugins. Owner
cards provide guidance. There is no separate operation catalog to maintain.

The executor automatically renews leases during checks and challenge. Parent
integration uses a per-parent lock, leaving the scheduler available to other
workers during Nix commands. Plan mutations save a durable rollback snapshot
before file replacement; an interrupted database commit is recovered at the
next scheduler operation. Finished journal entries retain only revision and
digest metadata.

Nix execution uses the attempt's pinned Git revision and verifies the shell
profile and committed Nix inputs. Product-only commits preserve the environment
binding; changed Nix inputs require replanning. Inspect reconciles once and
reports one coherent project and execution snapshot. Root acceptance counts
only checks backed by an exact main-tree delivery receipt; intermediate tasks
do not change the denominator.

## Evidence and delivery

Verification records the command, exit status, relevant output, base revision,
content digest, and toolchain identity. A reported result without captured tool
output is unverified. Challenge findings are blocking when they cite evidence
and a concrete remediation. Delivery binds the exact tree and evidence digest,
and rejects stale evidence, out-of-scope paths, or unresolved blocking
findings.

For `publication=publish`, delivery first creates the exact guarded commit,
then pushes it to the configured Git remote by default, or sends the candidate
identity to an explicit canonical transport over a JSON-in/JSON-out boundary.
The harness accepts the published result only when
the transport echoes the task, commit, tree digest, evidence digest, and
changed paths from that candidate. A recorded transport exists for local
integration tests and does not publish remotely.

The engine stores current-run state, evidence, diagnostics, and delivery
artifacts only under ignored `.agent/agent_tmp/`. Product facts and accepted progress
remain in Goal and Git history.
[`.agent/repo_entry/repo_adapterctl.py`](../../.agent/repo_entry/repo_adapterctl.py) provides the
JSONL runtime bridge for Generic, Codex, Claude, ZCode, and DeepSeek Harness event shapes.
Adapters under [`.agent/repo_adapters/`](../../.agent/repo_adapters/) translate host events
and transport fields; they do not contain owner policy, risk policy, acceptance
state, or Goal updates. All host event names map to the same six internal
project actions and remain transport metadata.
