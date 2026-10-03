# MetaFlux Agent Harness

This directory contains the project-specific Agent Harness for MetaFlux. It
coordinates implementation, verification, challenge, delivery, and recovery
for Codex, Claude, ZCode, and generic Agent clients.

## Public flow

```text
orient -> implement -> verify -> challenge -> deliver
```

The only task states are `ready`, `implementing`, `checking`,
`repair-required`, `blocked`, and `delivered`. Review and roast are challenge
actions. Verification produces evidence. Neither creates another lifecycle
state.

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
- `repo_tmp/`: ignored current-run state, evidence, diagnostics, and delivery artifacts.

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
