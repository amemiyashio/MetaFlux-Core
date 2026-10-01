# Harness Adapters

Adapters translate a host Agent's lifecycle and message format into the
project-neutral harness protocol. They do not select owners, alter risk, run
checks, or advance product acceptance. Those decisions belong to the engine and
MetaFlux project profile.

Every adapter must expose the same operations:

```text
identify -> receive event -> map request -> render state -> resume
```

The adapter may change presentation, but the normalized event and normalized
state must remain equivalent across Codex, Claude, ZCode, and Generic.

## Lifecycle mapping

| Host event | Harness action | Result |
| --- | --- | --- |
| session start | `inspect` | current objective, status, one next action |
| user task | `orient` | task context or a context blocker |
| tool call/result | `implement` or `verify` | changed paths or evidence |
| context resume/compact | `inspect` | re-read current context, no invented state |
| subagent start | `inspect` | re-read the current task, no second task state |
| challenge request | `challenge` | findings and one next action |
| delivery request | `deliver` | delivery identity or blocker |
| interruption/error | `recover` | preserved diagnostics and resume/block decision |

Use `contract.json` as the conformance source. Host-specific files only declare
identity and transport details.
