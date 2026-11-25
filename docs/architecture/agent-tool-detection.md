---
status: Current
updated: 2026-10-02
---

# Agent Adapter Boundary

The harness does not infer project policy from the executable, model, process
tree, Git configuration, or prompt text. A host integration presents a
normalized event to [`.agent/repo_adapters/repo-contract.json`](../../.agent/repo_adapters/repo-contract.json)
and receives status, diagnostics, evidence, findings, and one `next_action`.

The adapter files for Codex, Claude, ZCode, and generic clients only map
transport fields. Objective, scope, owner, risk, checks, acceptance, and Goal
updates come from the task context and project records. This keeps host
presentation replaceable without creating another routing or state machine.

For the local command line, use:

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command \
  python3 -B .agent/repo_entry/repo_agentctl.py --json inspect
```
