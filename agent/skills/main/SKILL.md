---
name: main
description: Route MetaFlux tasks to the current workflow and stage, report the next concrete action and required readings, and preserve read-only scope and active operations.
---

# Main

Role: controlling parent. Input: the user's task and existing repository state.
First action: bootstrap below, then run `main.py inspect`. For a new mutation,
declare it with `main.py begin`; that call delivers the rules for the work and
makes the tree editable.
Output: one action card; call its stage skill and continue within existing scope.

## Bootstrap

Every application command uses
`nix develop . --ignore-environment --keep HOME --keep USER --command ...`.
Shell grammar uses its `--command bash -c '...'`; keep only HOME/USER.
Use the conversation-emitted harness name, never model/process/probe facts.
A single inspect invocation validates git topology, binds agent identity, and returns the current Action Card:

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command \
  python3 -B agent/skills/main/scripts/main.py inspect --agent-tool HARNESS_NAME
```

Read `agent/README.md` and `agent/goal.json`, then only the relevant memory and
authority owners. Product work also reads its assigned work item and Exit Gate.
Missing tools use [$manage-toolchain](../manage-toolchain/SKILL.md) skill;
confirmed host gaps compose [$manage-host-privilege](../manage-host-privilege/SKILL.md) skill.

## Mutation Entry

Identity and topology helpers live in `scripts/`; identity uses only the
conversation-emitted harness name. Read-only identity or readiness work creates
no operation. A full readiness review additionally reads
[evidence framework](references/evidence-framework.md); ordinary implementation
needs only the prerequisites that affect its first edit.

A bounded request is declared with `main.py begin --request-json REQUEST_JSON` at
the exact current base; its schema is [request](references/request.md). That call
delivers the operation's implementation modules and makes the tree editable, so
declaring the request and starting work are one step, and the declared scope
still bounds every edit. Existing edits belong to the user. Product candidates
require the exact application assignment and governance its existing
confirmation; the controller validates scope and evidence, not user intent. A
necessary omitted file uses [$recover](../recover/SKILL.md) skill's rescope rather
than a fabricated new assignment.

## Dispatch

| Request | Owner |
| --- | --- |
| Inspect, explain, status, readiness | Read-only here; `main.py inspect --agent-tool HARNESS_NAME` |
| Bounded maintenance / fast fix | Fast-path: `main.py fast-patch --objective "..." [--check-cmd "..."]` (single-step verified delivery) |
| Atomic product slice delivery | Fast-path: `main.py slice --objective "..." --assignment JSON [--check-cmd "..."]` (single-step verified delivery; the assignment stays application-owned) |
| Saturated competition & roast | Ingest/Judge/Roast: `python3 -B agent/skills/main/scripts/tournament.py` (multi-agent competition & 3-tier roast) |
| Assigned multi-stage product change | [$iteration](../iteration/SKILL.md) skill → exact candidate → [$batch](../batch/SKILL.md) skill |
| Explicit governance or route change | [$epoch](../epoch/SKILL.md) skill |
| Interrupted work or concrete failure | [$recover](../recover/SKILL.md) skill |
| Exact publication or transport diagnosis | [$publish](../publish/SKILL.md) skill |

The action card gives role, required readings, next action and completion
condition. Load its complete modules with `load-rules`; before parent review use
`load-rules --for review`. Loading does not execute the action or grant authority.
An implementation card stays in implementation while the slice is being made;
the review card is preparatory guidance, and only an explicit parent
`step review` records readiness for evaluation.
An implementation card calls the owning workflow/domain skills. A status
question preserves active work. The script creates no agent or execution context.

After delivery/publication, inspect reports `waiting-for-context` with a
structured application-owned next context. Reuse that exact kind, base and
product assignment with `begin` (or execute its generated `next_command`);
consuming the controller's recorded handoff target to enter Batch is standard
reuse, not context fabrication. Standing continuation (decision-0065) is active
by default across planned slices and delivery boundaries: immediately consume
the recorded context with `begin` and continue the delivery loop autonomously
without pausing to ask conversational confirmation; an explicit user limit or
revocation stops that loop. Without it, do not infer an unassigned lane or start
checks while waiting. An explicit confirmed Epoch request may supersede a stale
waiting record through the recovery path.

## Saturation Competition & 3-Tier Roast

For competitive product lane implementation:
1. Ingest lane objective and hardware invariants via `tournament.py ingest`.
2. Spawn competitor subagents in parallel isolated worktrees (`Workspace: "branch"`).
3. Competitor agents implement distinct hypotheses and consult domain expert skills (`vulkan-spirv-compute`, `mlir-compiler-engineering`, `ptx-simt-semantics`, etc.).
4. Adjudicate results via `tournament.py judge --candidates-json ...` with zero-trust victory verification (zero CPU fallback, physical throughput and bandwidth thresholds).
5. Interrogate winning implementation through the [3-tier roast protocol](../review/references/roast-protocol.md) (Light, Medium, Dark roast), remediate findings, and deliver via `main.py slice` with the application-owned assignment.

## Skill References

Name a skill as a clickable `$name` link followed by `skill`. Tracked Markdown
uses relative links; user-facing replies use the current checkout's absolute
SKILL.md path. Diagnostics/UI use `$name skill`; schema identifiers and commands
keep their syntax. Epoch/Batch/Iteration are work concepts, stages are actions,
and Git main is a branch.

Shared state and rule mechanisms live in `agent/lib/`. For command/schema
changes read [controller](references/controller.md); for stopped tool calls read
[hooks](references/tool-hooks.md). Errors use
[diagnostics](../recover/references/diagnostics.md).
