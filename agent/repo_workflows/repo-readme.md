# Harness Workflows

The workflow contract is project centered:

```text
inspect -> run -> settle -> deliver
```

`handoff` preserves an interrupted attempt for another agent. `replan` changes
the recursive task graph through one validated mutation. Every delivered parent
has fresh evidence and a successful integration check.

Task states are `ready`, `implementing`, `checking`, `blocked`, and `delivered`.
Waiting on dependencies is derived, and challenge or roast output is evidence or
finding data rather than another state.
