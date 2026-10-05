---
status: Current
updated: 2026-10-05
---

# Agent Harness Execution

MetaFlux uses the rebuilt harness under `agent/`. The generic engine owns task
state, evidence, diagnostics, and Git boundaries. MetaFlux-specific policy
lives under [`agent/repo_project/`](../../agent/repo_project/), while each operation is
defined by one short contract under [`agent/repo_workflows/`](../../agent/repo_workflows/).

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

- [`agent/repo-goal.json`](../../agent/repo-goal.json) is the single product objective
  and accepted-progress authority.
- [`agent/repo_project/repo-profile.json`](../../agent/repo_project/repo-profile.json) maps source
  boundaries and declares the public flow.
- [`agent/repo_project/repo_owners/`](../../agent/repo_project/repo_owners/) assigns technical
  responsibility and required evidence to source roots.
- [`agent/repo_project/repo-risk-profiles.json`](../../agent/repo_project/repo-risk-profiles.json)
  selects the smallest adequate verification and challenge set.
- [`agent/repo_project/repo-product-facts.md`](../../agent/repo_project/repo-product-facts.md)
  records stable product context without copying progress state.
- [`agent/repo_project/repo-plan.json`](../../agent/repo_project/repo-plan.json)
  stores the editable task dependency graph. CRUD edits recompute its execution
  chain but do not advance product acceptance.

Workers read these records to construct a task context. Workers do not update
Goal, allocate accepted product work, or create a second progress ledger. Plan
edits are explicit orchestration changes, separate from acceptance. Scope is
explicit and the narrowest owner card covering every changed root is selected.

## Workflow contracts

Each contract declares its input state, purpose, required inputs, outputs, and
one preferred `next_action` for every outcome:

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
artifacts only under ignored `agent/repo_tmp/`. Product facts and accepted progress
remain in Goal and Git history.
[`agent/repo_entry/repo_adapterctl.py`](../../agent/repo_entry/repo_adapterctl.py) provides the
JSONL runtime bridge for Generic, Codex, Claude, and ZCode event shapes.
Adapters under [`agent/repo_adapters/`](../../agent/repo_adapters/) translate host events
and transport fields; they do not contain owner policy, risk policy, acceptance
state, or Goal updates. The runtime bridge supports Generic, Codex, Claude,
ZCode, and DeepSeek Harness event shapes.
