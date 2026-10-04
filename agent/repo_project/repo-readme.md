# MetaFlux Project Profile

This directory is the MetaFlux-specific layer of the rebuilt harness. It tells
the generic engine what the repository contains, who owns each source boundary,
which checks apply to a risk level, and where durable project facts live.

## Authority

- `../repo-goal.json` is the current objective, product plan, and accepted product state.
- `repo-profile.json` maps the project into the harness without duplicating the repo goal.
- `repo_owners/` maps source paths to a technical owner and its checks.
- `repo-risk-profiles.json` selects the smallest adequate verification set.
- `repo-product-facts.md` contains the concise current product facts used by the harness.

`repo_required_checks` and `repo_delivery_evidence` are named project evidence categories;
they do not invent shell commands. A task must still provide concrete `checks`
with argv. Performance tasks must provide benchmark metadata, and release tasks
must additionally provide a passing `qualification` metadata object.

The profile never stores a second progress ledger. A worker may read the repo goal and
project cards, but it does not advance product acceptance state. The goal separates
release gates, initiatives, work items, and execution records so a release milestone
cannot be mistaken for an active work item.

The executable task graph is stored in `repo-plan.json`. It is the editable
orchestration input for the current work item: CRUD operations can add, update,
remove, or rewire tasks, and the harness recomputes the dependency chain after
each valid edit. It is not a second product acceptance ledger.

## Owner selection

Choose the narrowest card matching the changed source roots. If a change spans
cards, use the higher-risk profile and list every owner in the task context.
The owner card defines responsibility and required evidence; it does not grant
permission to change unrelated paths.

## Flow

The public project flow is `inspect -> run -> handoff -> settle -> deliver`.
`repair` resumes a task after a local finding, while `recover` handles an
interruption or external blocker. Every operation returns exactly one preferred
`next_action`; diagnostics can contain supporting details but never a second
competing action.
