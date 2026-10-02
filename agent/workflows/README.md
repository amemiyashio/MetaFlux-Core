# Harness Workflows

Workflows are short contracts, not long stage manuals. Each contract declares
its input state, one purpose, required inputs, emitted evidence, and one
preferred next action for every outcome.

## Public path

```text
orient -> implement -> verify -> challenge -> deliver
```

`repair` invalidates stale evidence after a local finding and returns the task
to `implement`; `recover` handles an interrupted or failed operation and
returns it to `implement` or a clearly described `blocked` state. No workflow
advances product acceptance state by itself.

## State rules

- `ready` means the task context is complete and implementation may start.
- `implementing` means source changes are in progress.
- `checking` means a declared check is running or its evidence is being read.
- `repair-required` means a finding has a concrete remediation.
- `blocked` means required input or an external prerequisite is missing.
- `delivered` means the exact checked tree has a delivery identity.

Review, roast, and verification are actions that produce findings or evidence;
they are not additional states.
