# Harness Protocol

The harness has one command entrypoint, `agent/entry/agentctl.py`. Host Agent
adapters translate their lifecycle events into these commands and render the
result without changing its meaning.

## Commands

```text
inspect  -> show current status and one next_action
start   -> create a complete task context
next    -> enter implementation from ready
check   -> run declared commands and capture evidence
challenge -> run selected checkers and emit findings
deliver -> guard the exact checked tree and write a delivery artifact
recover -> preserve diagnostics, invalidate evidence, and resume or block
```

Use `--json` for the normalized machine response. Human output is deliberately
short. Every response contains `status`, `next_action` (except a terminal
`delivered` response may use `done`), `blockers`, and `findings`.

## Task Context

`start` requires an objective, scope, owner, risk, success condition, checks,
and publication mode. The project router may select the narrowest owner and
risk checkers when the caller leaves the owner at `project`.

```json
{
  "objective": "implement the requested behavior",
  "scope": ["runtime/"],
  "owner": "runtime",
  "risk": "component",
  "checks": ["unit:python3 -m unittest"],
  "publication": "local",
  "success_conditions": ["check:unit"]
}
```

## Evidence and Findings

`check` records command argv, exit status, output, base revision, current HEAD,
and a content digest. Evidence is valid only for the exact tree that produced
it. `challenge` runs risk-selected checkers, including the optional Roast
checker, and emits common findings with severity, category, evidence, and a
concrete remediation. Performance and hardware evidence can be supplied to
`challenge` as a JSON object through repeated `--metadata` arguments; it is
consumed as challenge input and never becomes a second lifecycle state.

Check failures enter `repair-required` immediately. A blocking challenge
finding also enters `repair-required`; missing external inputs enter `blocked`.

## Delivery and Recovery

`deliver` requires fresh passing evidence, in-scope paths, a matching base and
HEAD, a passing challenge, and no open blocking finding. The response's
`delivery` object follows `agent/schemas/delivery.schema.json` and carries one
`identity_digest`, the evidence/toolchain digests, and a single
`commit_or_artifact` result. `local` writes a local artifact. `commit` stages
only the validated changed paths, creates one Git commit, and records its
revision in the delivery identity. `publish` is blocked unless a canonical
transport is provided by the host.

`recover` writes raw state, findings, evidence, and the supplied reason to
`agent/tmp/harness/diagnostics.json`, deletes invalid evidence, and returns to
`implementing` unless `--keep-blocked` is requested.

## Adapter Boundary

Adapters may change transport and presentation only. They must not invent
objectives, scope, owner policy, evidence, findings, or acceptance state.
