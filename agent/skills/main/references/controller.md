# Controller Interface

The executable remains `agent/skills/main/scripts/main.py --root .`.
Every application invocation uses the clean Nix entry in
[$main](../SKILL.md#bootstrap) skill. Shared Python mechanisms live in `agent/lib/`.

| Operation | Owner and input |
| --- | --- |
| `inspect [--agent-tool NAME]` | Action card with inline topology and tool detection; never replaces active work |
| `fast-patch --objective "..."` | Atomic single-step verified maintenance delivery |
| `slice --objective "..."` | Atomic single-step verified product iteration slice delivery |
| `begin --request-json JSON` | The bounded request; delivers the operation's implementation modules and makes the tree editable in the same call |
| `load-rules [--for ACTION] [--skill NAME]` | Emit complete action modules and bind actual versions; unchanged bodies from this operation are identified by mode and blob |
| `step review --payload-json JSON` | [$review](../../review/SKILL.md) skill's parent conclusion → evaluation |
| `preflight`, `step verify` | [$verify](../../verify/SKILL.md) skill's actual reviewed plan → `verified`; `step verify` preflights the plan itself |
| `step deliver --payload-json JSON` | [$deliver](../../deliver/SKILL.md) skill's exact guarded commit |
| `step publish` | [$publish](../../publish/SKILL.md) skill's exact commit → waiting-for-context |
| `resume`, `rescope`, `supersede`, `step repair` | [$recover](../../recover/SKILL.md) skill |

Load the card's current modules before its action. Before parent review, use
`load-rules --for review` while the state is implementation. Integration uses
the Batch wrapper's combined review/verify module and exact delivery base.
Loading review rules prepares the parent review surface but does not select the
review action or start evaluation. The implementation action remains active
until the parent records an explicit `step review` conclusion for a coherent
slice; focused checks during that interval address named uncertainties only.
Because one certificate slot serves the operation, a card reports the action
whose modules that slot actually holds: while the state is implementation and
the loaded certificate is the review one, the card reports the review action as
current and advises no reload, which would displace the certificate that
`step review` needs. The action selector does not advance state, permit an
illegal event or confer authorization. The controller validates the actual event
separately.

The schema-2 rule certificate binds action, workflow, request/run, full HEAD,
operation or integration base, selected skills and exact module modes/blobs.
The complete module set is derived from `agent/lib/stage_rules.py`; action cards,
the loader and hooks share it. A load registers the declared modules' versions by default: the certificate binds each mode and blob, and
the reader takes the text from the repository. The covered-write hook asks for complete bodies because
placing them in the tool context is its job, and `--bodies` does the same on request. Delivery is run-scoped: every declared module is
emitted in full at least once in the current operation at its current bytes, and
a later action identifies an unchanged module by its mode and blob instead of
repeating the same text. A newly required module or one whose bytes changed is
always emitted in full, and the covered-write hook always requests complete
bodies because its purpose is to place them in the current tool context. The
run-scoped ledger recording that delivery is cleared wherever the loaded-rule
receipt is cleared. Conditional deep references remain discoverable from the
owning skill; no arbitrary excerpt or truncated body qualifies as a complete
module.

Schema-3 verification receipts retain immutable review and verification
certificates, tested input/plan/toolchain and actual execution evidence.
Changing the current stage certificate does not invalidate unchanged tested
bytes. Both historical certificates are checked against the tested tree;
delivery also checks its own current request/base/HEAD-bound certificate.
Changed tested content, rule versions, modes, plan or toolchain require their
normal review/verification recovery. See
[verification](../../verify/references/verification.md).

Current operation/certificates/receipts/transactions remain ignored under
`agent/tmp/main/`. Goal alone owns product route and accepted progress.
Epoch force delivery is the exception to ordinary evidence binding: it stages
the current worktree, creates a minimal cutover checkpoint, and leaves old
operation rules and verification results without authority.
[Tool hooks](tool-hooks.md) cover supported calls only when their exact host
definition is trusted. They emit required modules before retrying a blocked call;
the repository neither activates that trust nor proves model comprehension.

The `waiting-for-context` state is the durable post-delivery boundary. Its
handoff record binds the source operation and committed tip to one exact
application-owned next context. Inspection exposes that context and states that
the record itself schedules no checks, compilation or repository edits. Only a
matching application request can begin the next operation; under standing
continuation that request is the recorded context consumed immediately by the
same session. Epoch governance remains the sole explicit supersession path.
