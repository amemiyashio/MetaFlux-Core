# MetaFlux Agent Harness

`agent/` is the project delivery harness. It decomposes a goal into executable
leaves, runs those leaves in isolated Nix environments, records evidence,
integrates verified children, and advances the project only after delivery.

## Public flow

```text
inspect -> run -> settle -> deliver
             ├-> handoff
             └-> replan
```

The only project task states are `ready`, `implementing`, `checking`, `blocked`,
and `delivered`. Dependency waiting is derived from the graph. Agent, lease,
attempt, worktree, and candidate data belongs to the scheduler and never defines
project progress.

## Layout

- `repo_engine/`: task graph, scheduler, Nix environment, execution, evidence,
  integration, and delivery services.
- `repo_entry/`: `repo_agentctl.py` and the host hook.
- `repo_project/`: goal, plan, owners, constraints, risk profiles, and product facts.
- `repo_workflows/`: the six-operation contract.
- `repo_adapters/`: Codex, Claude, ZCode, generic, and DeepSeek Harness mappings.
- `repo_schemas/`: machine-readable project and scheduler contracts.
- `repo_tests/`: behavior and contract tests.
- `repo_tmp/`: ignored evidence, findings, integration records, delivery receipts,
  and scheduler context.

## Operating rules

1. Every task has an outcome, scope, owner, risk, and acceptance checks.
2. Workers edit only their assigned worktree and report actual command output.
3. `run` binds the task to a Flake profile, records the environment digest, and
   resumes the same lease for checks and challenge after implementation when
   `--repo-execute --repo-lease-id` is used.
4. `handoff` preserves the full attempt for another agent.
5. `settle` performs candidate challenge or parent integration.
6. `deliver` requires a clean root, fresh evidence, and a verified parent.

`repo-goal.json` is the product objective and accepted-progress authority.
`repo_project/repo-plan.json` is the recursive orchestration graph. Git history
retains prior states; the working harness contains one current operating model.
