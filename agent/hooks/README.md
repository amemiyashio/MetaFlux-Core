# Agent Hooks

Universal repository entry construct. Entering the repository — a fresh
session, a resumed session, a spawned subagent, or a post-compact
continuation — must read the [$main](../skills/main/SKILL.md) skill
entrypoint first. The construct is harness-neutral:

- `entry` — the single universal entry script. Every harness adapter calls
  this one file; it emits the main-skill reminder through
  [tool_gate.py](../skills/main/scripts/tool_gate.py) without creating or
  replacing an operation.
- `hooks.json` — the canonical declaration of the construct (events and the
  entry command). Harness adapters mirror it in their own configuration
  formats; keep them in sync when changing events.

## Wiring per harness

| Harness | Adapter file | Notes |
| --- | --- | --- |
| Codex | `.codex/hooks.json` | `SessionStart` / `SubagentStart` / `PostCompact` → `entry` |
| Claude | `.claude/settings.json` | `SessionStart` → `bash ${CLAUDE_PROJECT_DIR}/agent/hooks/entry` |
| ZCode | `.zcode/config.json` | `hooks.enabled: true` (configuration hooks are off by default), `events.SessionStart` → `entry`; ZCode has no `SubagentStart` event |
| any other | none | wire the harness's session-start lifecycle event to `bash <repo>/agent/hooks/entry` |

`${CLAUDE_PROJECT_DIR}` / `${ZCODE_PROJECT_DIR}` template variables are
expanded by those harnesses; the Codex adapter resolves the root with
`git rev-parse` instead.

## Boundary

This construct only orients entry. It creates no operation, grants no
authority, and approves no writes: project configuration keeps `PreToolUse`
disabled (AGENTS.md rule 3), and workflow stages remain owned by the skills.
[Tool hooks](../skills/main/references/tool-hooks.md) owns the loading
semantics, the trusted-definition boundary, and diagnosis.
