# Adapter Runtime

Adapters translate host events into the project operations used by
`repo_agentctl.py`. Codex, Claude, ZCode, generic, and DeepSeek Harness share the
same normalized project meaning.

| Host event | Project operation |
| --- | --- |
| session or resume | `inspect` |
| task or run request | `run` |
| interruption | `handoff` |
| challenge or settle request | `settle` |
| plan request | `replan` |
| delivery request | `deliver` |

The JSONL bridge preserves the host event name and returns the project status,
next action, payload, and diagnostics. It does not maintain a parallel lifecycle.
