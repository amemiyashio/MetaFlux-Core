# MetaFlux Project Harness

`repo-goal.json` is the product objective and accepted-progress authority.
`repo-plan.json` is the editable recursive task graph. Project owner cards and
risk profiles select scope and checks; they do not create a second progress log.

The project flow is:

```text
inspect -> run -> settle -> deliver
```

`run` executes a ready leaf in its isolated Nix environment. `handoff` preserves
an interrupted attempt for a successor. `replan` updates the graph and invalidates
affected evidence. `settle` integrates and verifies child results. `deliver`
advances the verified parent result into the project root.
