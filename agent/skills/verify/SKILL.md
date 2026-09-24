---
name: verify
description: Select and execute one evidence-bound MetaFlux verification plan for the actual reviewed tree, including focused checks, fresh integration, declared skips and live-run recovery.
---

# Verify

Role: the parent qualifying this exact reviewed phase.
Input: current parent review, exact base/tree, checks and toolchain inputs.
First action: load the verification card's rules and preflight the plan.
Read [verification contract](references/verification.md) for plan and receipt fields.

`step verify` performs the plan preflight itself and refuses an unusable plan
before running anything, so it runs only when the request contains an explicit
check plan; the explicit `main.py preflight` remains available for a heavy plan. An empty plan is a
reviewed checkpoint for incremental work and proceeds directly to delivery.
A plan may configure/build first. CTest is selected only by that plan; there is
no automatic full-suite run for a small change. Preserve distinct modes/devices and required fixtures. Declared
environment skips never qualify the skipped product requirement.

During implementation, a focused check should resolve a named uncertainty.
Do not invoke the formal plan for an intermediate implementation repair; remain
in implementation and use focused checks until the parent explicitly closes the
slice for review.
Formal candidate and integration checks execute independently. Explicit release
or activation qualification may require the complete dev build/full CTest.
Batch final checks use only its fixed
acceptance metadata/state/routing plan; product checks belong to integration.

Read output from the existing live tool session; inspect exposes its check/log.
Quiet output is not failure. Fix a failed cause before a new reviewed run;
there is no retry-until-pass or reuse of another phase's receipt.

Completion: an actual passing receipt binds both review and verification rule
versions, tested content, exact plan, toolchain and executed results.
Load the delivery card and proceed. Loading another stage's rules changes no
tested content and does not itself require another review or test run.
