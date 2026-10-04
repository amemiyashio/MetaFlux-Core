# Harness Protocol

The harness has one command entrypoint, `agent/repo_entry/repo_agentctl.py`. Host Agent
adapters translate their lifecycle events into these commands and render the
result without changing its meaning.

## Commands

```text
inspect  -> show current status and one next_action
plan inspect -> show the executable task chain and ready tasks
plan add/update/remove -> edit the executable task graph and recompute its chain
start   -> create a complete task context
next    -> enter implementation from ready
check   -> run declared commands and capture evidence
challenge -> run selected checkers and emit findings
deliver -> guard the exact checked tree and write a delivery artifact
repair -> invalidate repair findings/evidence and resume implementation
recover -> preserve diagnostics, invalidate evidence, and resume or block
scheduler inspect/settle/reconcile/cleanup
  -> expose execution diagnostics and settle or recover scheduler facts

`run`, `handoff`, `settle`, `deliver` and `replan` are the normal project
operations. Low-level `scheduler register/heartbeat/claim/progress/release/
propose/accept` calls remain adapter-facing APIs for leases, attempts,
worktrees and candidate records.
```

Use `--json` for the normalized machine response. Human output is deliberately
short. Every response contains `repo_status`, `repo_next_action` (except a terminal
`delivered` response may use `done`), `repo_blockers`, and `repo_findings`.

## Repo Task Context

`start` selects a ready task from the executable plan (or accepts
`--repo-task-id` for one explicitly ready task) and requires a repo objective,
repo scope, repo owner, repo risk, repo success condition, repo checks,
and publication mode. The project router may select the narrowest owner and
risk checkers when the caller leaves the owner at `project`.

```json
{
  "repo_objective": "implement the requested behavior",
  "repo_scope": ["runtime/"],
  "repo_owner": "runtime",
  "repo_risk": "component",
  "repo_checks": ["unit:python3 -m unittest"],
  "repo_publication": "local",
  "repo_success_conditions": ["check:unit"]
}
```

## Evidence and Findings

`check` records command argv, exit status, output, base revision, current HEAD,
and a content digest. Evidence is valid only for the exact tree that produced
it. `challenge` runs risk-selected checkers, including the optional roast
checker, and emits common findings with severity, category, evidence, and a
concrete remediation. Performance and hardware evidence can be supplied to
`challenge` as a JSON object through repeated `--repo-metadata` arguments; it is
consumed as challenge input and never becomes a second lifecycle state. State
files keep finding IDs plus the findings and evidence digests; command
responses expand the canonical findings file so an Agent can act on the
remediation immediately.

Check failures remain in `checking` with `repo_next_action=repair-findings`.
A blocking challenge finding follows the same path; missing external inputs
enter `blocked`.
The selected plan task receives the same status after every transition. The
plan is the lifecycle authority; the ignored `agent/repo_tmp/harness/repo-run.json`
stores the current task context and execution projection, while evidence,
findings and delivery remain separate result files.

The scheduler does not add lifecycle states. It uses the same lifecycle for
execution children. Agent, lease, attempt, event, proposal and candidate
statuses are coordination records in SQLite. A coordination parent never
claims a worktree; its status is aggregated after child acceptance and guarded
serial integration.

## Delivery and Recovery

`deliver` requires fresh passing evidence, in-scope paths, a matching base and
HEAD, a passing challenge, and no open blocking finding. The response's
`repo_delivery` object follows `agent/repo_schemas/repo-delivery.schema.json` and carries one
`repo_identity_digest`, the evidence/toolchain digests, and a single
`repo_commit_or_artifact` result. `local` writes a local artifact. `commit` stages
only the validated changed paths, creates one Git commit, and records its
revision in the delivery identity. `publish` creates that same exact commit
and pushes it to the repository's configured `origin` remote by default. The transport receives a
JSON request on stdin and must return a JSON receipt on stdout. The command
is passed as an argv array with shell execution disabled; the receipt must
echo the task, commit, HEAD, content digest, evidence digest, changed paths,
and candidate delivery request digest. A missing or mismatched transport
receipt blocks delivery.

Hosts can override the Git default with `--publish-transport PATH` at `start`,
or by setting `METAFLUX_CANONICAL_PUBLISH_TRANSPORT` to a JSON config path. The
configuration supports `repo_kind: "git"` for an explicitly selected remote and
branch, `repo_kind: "argv"` for an external host process, and `repo_kind: "recorded"`
for deterministic local integration tests. The recorded transport writes only
a request fixture and performs no remote operation.

`recover` writes raw state, findings, evidence, and the supplied reason to
`agent/repo_tmp/harness/repo-diagnostics.json`, deletes invalid evidence, and returns to
`implementing` unless `--keep-blocked` is requested.

## Adapter Boundary

Adapters may change transport and presentation only. They must not invent
objectives, scope, owner policy, evidence, findings, or acceptance state.
