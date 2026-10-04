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
state must remain equivalent across Codex, Claude, ZCode, DeepSeek Harness, and Generic.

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
| repair request | `repair` | invalidate stale evidence and resume implementation |
| interruption/error | `recover` | preserved diagnostics and resume/block decision |

Use `repo-contract.json` as the conformance source. Host-specific files only declare
identity and transport details.

## Runtime bridge

`agent/repo_entry/repo_adapterctl.py` is the executable transport bridge. It consumes
JSONL on stdin and emits one compact JSON response per input event:

```sh
printf '%s\n' '{"event":"session-start","request_id":"turn-1"}' \
  | nix develop . --ignore-environment --keep HOME --keep USER --command \
      python3 -B agent/repo_entry/repo_adapterctl.py --adapter generic
```

The `--adapter` declaration selects only the host field mapping. The bridge
normalizes aliases such as `SessionStart`, `tool_call`, and `PostCompact`, then
forwards the lifecycle operation to `agentctl`. Its response always contains
`adapter`, `request_id`, `event`, `status`, `next_action`, `payload`, and
`diagnostics`. Empty stdin is treated as a `session-start` event for lifecycle
hooks. Adapter code never selects owners, supplies evidence, or changes policy.
