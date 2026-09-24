# Execution Handoff

After exact delivery/publication, report the full Epoch/Batch/Iteration/lane,
base and tip, objective, actual tests, blockers and useful knowledge candidates.
Product candidates immediately enter [$batch](../../batch/SKILL.md) skill when
the controlling parent has the matching integration context. The candidate's
coding subagents do not integrate or publish.

The controller records a structured `waiting-for-context` handoff at the
delivery/publication boundary. It includes the committed source, the exact
next base, and (for product work) the application-owned Epoch/Batch/Iteration/
lane assignment. This is an observable waiting state, not a completed Goal or
a scheduler. Reuse an already supplied matching context; otherwise the
application must supply one. When the application owner grants standing
continuation, the same session consumes each recorded context immediately at
the delivery boundary and proceeds without manufacturing a context; an explicit
user limit or revocation ends that loop. The controller never manufactures a
branch, worktree, clone, application task or agent context. A Batch close does
not complete its milestone or advance Epoch.

The boundary record is written by delivery and publication, so no explicit event
records it; `inspect` validates and reports the structured handoff. A waiting record is immutable and does not run checks, compile, edit
the repository, change Goal, or schedule external work. A matching
`main.py begin --request-json ...` consumes it: a batch or iteration context
requires the exact kind, base and assignment; an application context accepts
any well-formed request at its exact recorded base, because selecting the next
bounded work remains the application's decision. A mismatched base or
assignment is rejected. Explicit Epoch governance may supersede a stale
waiting record after preserving its committed delivery.
