---
status: Verified
decision: decision-0033
updated: 2026-09-12
---

# Goal-First Multi-Agent Execution

## Decision

MetaFlux uses Epoch, Batch, and Iteration to coordinate product work. Decision-0054
consolidates the operational interface while retaining product delivery IDs and
the application ownership of execution contexts. Goal records product intent
and accepted progress; activity and identity never confer repository authority.

## Execution Scale And Ownership (decision-0054)

Epoch is one effective objective, route and governance regime. Batch is a
bounded set of dependent work. Iteration is one reviewed, verified delivery
that may cover part of a work item. Milestones/work items remain delivery
coordinates; lanes are DAG work lines. Stages name actions without extra numbers.

One controller validates events and exact evidence; the parent invokes the
owning skills. Scripts create no agent, branch, worktree, clone or application
context. Decision-0062 replaces the four-package consolidation while retaining
these execution identities, acceptance rules and application context ownership.

## Modular Stage Guidance (decision-0062)

The entry skill routes tasks and presents the next concrete action. Three
orchestration skills own governance, candidate delivery and accepted-state
integration. Six stage skills own preparation, review, verification, delivery,
publication and recovery. Eleven domain and four tool skills retain their
technical ownership. Skill count follows responsibility; packages stay flat
for discovery, with explicit control/orchestration/stage/domain/utility groups.

Stage procedures and helpers live with their owner. Common state, locks,
transactions, rule certificates and execution evidence live under `agent/lib/`.
The main package retains the controller and host-hook adapter. Its short entry
does not own Batch-specific acceptance instructions or transport/commit helpers.
The roster and explicit-only policy remain owned by the Agent state checker;
the shared action-to-module map owns runtime reading selection.

Rationale: whole-operation loading bundled entry, controller, workflow and
domain text before any action. Batch's local steps also omitted the initial
preparation sequence, and roles required cross-file reconstruction. More prose
did not ensure the first attempted action used the rule.

The read-only action card supplies current role/objective, exact required
modules, next operation/available command and completion condition. Rule loading
emits complete current modules, including their declared immediate references.
Prepare and implement are distinct; parent review explicitly selects review
while the operation is still implementation. Review includes the imminent
verification contract; integration loads both under the candidate's exact base.
Later delivery, publication and recovery procedures load when needed.

Schema-2 rule certificates bind action and exact modules in addition to request,
workflow, base, HEAD and file modes/blobs. Schema-3 verification receipts retain
both immutable review and verification certificates. Current delivery rules are
checked separately; changing only which unchanged modules are loaded does not
invalidate actual tests. Historical validation uses candidate file versions.
An action card or emitted text proves neither comprehension nor authorization.

Validation exercises complete delivery, stale/missing action rules, scope
owners, candidate/integration baselines, exact acceptance metadata, real hooks,
post-commit publication and read-only recovery. Independent first-attempt tasks
check whether the normal entry leads to the right action without coaching.
Epoch activation is a route reset that preserves product goals, IDs and accepted
outcomes. Full dev regression is reserved for an explicit release or activation
qualification request.

## Verification Scheduling (decision-0059)

The unit of formal verification is a coherent reviewed behavior slice, not an
edit count. During implementation, affected target builds and focused checks
resolve concrete uncertainties. A phase's final plan selects covering CTest
sets once, preserving fixtures, dependencies, configurations and execution
modes. Candidate and integration phases still execute independently. Incremental
checkpoints may use an empty plan; full regression is an explicit release or
qualification action.

Rationale: repeated full-plus-focused qualification, replayed hook self-tests,
late integration-baseline failures and configure-time rewrites consumed time
without adding evidence. Moving coverage and baseline checks before execution
and preserving unchanged generated inputs addresses those causes directly.

The [controller protocol](../../agent/skills/verify/references/verification.md)
owns preflight, delivery-derived integration verification, schema-3 receipts,
actual CTest/JUnit evidence, unique attempts, shared locking and exact final
acceptance metadata proof. It introduces no cross-phase test cache: source
identity alone does not prove binary, environment or device identity. The
commit hook retains both exact input guards and candidate state/routing checks;
behavioral self-tests remain formal CTest gates. Publication validates the
exact commit without rerunning the product suite.

Configure-generated provider headers and export maps use content-stable writes
and declared source/link dependencies. An unchanged configure preserves their
bytes and timestamps; source changes still trigger required compile/link work.
Nix continues to initialize tools, while CMake/Ninja own product construction.

Verification covers real CTest inventories and reports, empty/overlapping sets,
prerequisites, declared skips, repaired coverage, wrong integration bases,
transaction content/modes, concurrent/interrupted attempts and non-overwritten
logs. Real CMake fixtures check literal bytes, source-triggered rebuilds and
unchanged compile/link outputs; full dev qualification verifies the repository
consumers. This decision changes workflow/build scheduling only, preserving
product targets, accepted results and the zero-overhead design objective.

## Final Acceptance And Staging Recovery (decision-0060)

Final Batch verification uses one Batch-owned metadata/state/routing
plan. The integration wrapper owns fresh product checks; candidates retain
their own independent execution evidence. The exact pending transaction must
prove all post-integration changes before any final command executes. Product,
Exit Gate, mode or unrelated authority changes invalidate that proof.

Rationale: copying an integration plan into the Batch request caused unnecessary
third and later product-suite runs despite the existing metadata-only policy.
An omitted staging step was then misdiagnosed as stale review evidence. The
index and worktree actually differed; repeating tests did not repair that.

The [$batch](../../agent/skills/batch/SKILL.md) skill owns the generated plan;
the controller enforces it before verification. The commit guard continues
to require exact staged content, current review, receipt and rule versions.
After those facts validate, an index-only mismatch names the affected paths
and directs staging followed by the same delivery retry. No receipt, review,
log or pending transaction is discarded solely to repair staging.

Verification exercises a real integration sentinel followed by the actual
final metadata commands and guarded commit, proving the product command does
not run a third time. Further scenarios reject a product plan at begin and
preflight, a repair that replaces the fixed plan, missing transactions,
semantic/mode changes, stale evidence and unreviewed index contents. An
unstaged reviewed change commits with its original receipt after staging.
Full regression is reserved for an explicit release or activation qualification.
Product
targets, lane order, completed results and zero-overhead runtime goals retain
their existing meanings.

## Implementation Direction (decision-0061)

The Agent harness is the repository's `agent/` entry guidance, flow controller
and skills. A product-advancement request starts with an observable before/after
behavior and the first incomplete or unverified source owner. The parent implements or briefs
that coherent unit, then reviews its actual callers, admitted inputs, lifetime
and execution path. Existing profiles and matrices are reusable inputs.

The shared [implementation guidance](../../agent/skills/review/references/implementation-guidance.md)
owns task selection and review criteria. Flow skills apply it at dispatch,
candidate review, integration and governance; domain skills identify concrete
implementation paths before their broad qualification menus. Analysis,
maintenance and benchmark requests retain their requested outcomes. This is
guidance for useful work, not a line-count quota, test-time budget, extra
approval, progress score, or another authority file.

Rationale: procedural compliance can consume an Iteration without completing a
useful behavior. Existing corpus success also failed to expose a reachable
fallback during code removal. Source-path review, independent boundary evidence
and explicit before/after outcomes address that failure. Correct rejection is
a correctness result; it does not add compatibility. Zero-overhead design
requires both warm-path cost analysis and appropriately scoped measurements,
not suite duration or standalone arithmetic throughput.

The controller derives its next-operation hint from current operation and
verification facts. A running attempt points to its existing session and log;
a failed attempt points to its cause; a qualified delivery points to acceptance
or publication. Attempt/request correlation excludes stale runs, and inspection
neither launches checks nor changes state. Exact receipt and transition guards
remain authoritative. The controller protocol owns these mechanics.

Verification covers running and interrupted attempts, current versus stale
operation records, failed-cause repair, unchanged integration acceptance,
post-acceptance metadata and delivery without extra tests. Independent realistic
skill scenarios check implementation selection and preservation of user scope.
Epoch activation retains the product objective, lane dependencies, delivery IDs
and accepted results; qualification suites run only when explicitly selected.

## Rule Loading Boundary

The [skill-reference convention](../../agent/skills/main/SKILL.md#skill-references)
is the current wording authority (decision-0056). Its rationale is to separate
named workflow tools from execution concepts and Git branch names. It applies
to entry instructions, cross-skill links, user-facing dispatch and diagnostics;
machine schema values and command syntax retain their existing identity.
Keeping it inside the mandatory entry skill makes rule loading carry it into
each executing context, without a second terminology policy or a new workflow
level. Index/link validation and routing/diagnostic scenarios verify this
boundary; prose changes do not promote product maturity.


The mandatory-read rule is enforced inside [$main](../../agent/skills/main/SKILL.md) skill. Its controller
binds actual rule-body emission to the request, scope, base, HEAD, and current
file versions before preparation allows implementation. Review and verification
retain their own complete action certificates with the tested content and plan. Candidate
validation uses its own tree; integration requires fresh rule loading and
parent review. Publication reloads at the committed HEAD. The certificate is
evidence of body emission, not comprehension or user authorization. Immediate stage references are emitted in full with the skill. Conditional
references are read only when the named condition applies. The exact
preparation and reloading protocol is owned by
[controller interface](../../agent/skills/main/references/controller.md).

The project PreToolUse hook supplies missing rule bodies to the current context
and denies the current covered write until the loaded rules cover the stage's
action. The
user/application activates trust in its exact definition; a tracked hook file
does not establish host trust. This tool boundary does not sandbox arbitrary
shell execution. [Tool Hooks](../../agent/skills/main/references/tool-hooks.md) owns coverage and activation.
These checks enforce emitted current rules without treating temporary receipts
as product authority or proof of attention.

## State Model

Goal schema v4 in `agent/goal.json` is the sole active product-route and accepted
progress authority. It contains Epoch, Batch, target, objective, reference
prerequisites, and lanes; no process stage or history arrays. Lane states are
`planned`, `integrated`, and `deferred`; Batch states are `open` and `integrated`.

Ignored `agent/tmp/main/` contains only the current worktree's operation state,
rule/context evidence, verification receipts, delivery envelopes, and pending
transaction. It supplies neither authorization nor product-completion evidence.
Authority scanning skips this directory, and staged contents are rejected even
when force-added.
Build and product-test artifacts remain under root `tmp/`. Git preserves prior
committed facts; no process archive or duplicate route database exists. A
committed operation remains current `waiting-for-context` state until an
application-supplied context is consumed.

## Worker Contract

[$main](../../agent/skills/main/SKILL.md) skill keeps inspection read-only, including status questions during active work.
Maintenance uses its review/evaluation/commit/publication stages without a
product tuple or Goal change. Product work enters [$iteration](../../agent/skills/iteration/SKILL.md) skill with an exact base
and full `epoch-NNNN / batch-NNNN / iteration-NNNN` plus lane assignment from the
application. The parent briefs bounded coding subagents and reviews returned
diffs against the briefing and domain boundaries before further dispatch.
Coding subagents do not change Goal, accept, govern, commit, publish, or allocate
contexts. Parent semantic review remains necessary alongside machine checks.

Delivery schema v2 names exact base/tip and the product tuple, `acceptance_kind`
(`slice` or `work-item`), `slice_objective`, actual checks,
`verification_receipt`, `exit_gate`, blockers, and `knowledge_candidates`.
Reported passed strings without executed receipts are rejected.

## Automatic Acceptance And Advancement (decision-0052)

[$main](../../agent/skills/main/SKILL.md) skill immediately invokes
[$batch](../../agent/skills/batch/SKILL.md) skill after a qualified committed candidate. The acceptance controller
checks existing validated acceptance history before current Iteration identity
so a replay cannot advance twice. A current-HEAD candidate is accepted in place;
a divergent candidate needs its exact prepared merge and fresh integration
verification. A stale non-HEAD ancestor is not a new candidate.

Candidate and integration receipts independently bind the baseline, tested
content, loaded rule versions, toolchain inputs, reviewed check plan, actual
results, and output digests. Changed inputs invalidate affected evidence.
Optional skips are not passes for required Exit Gates. Knowledge promotion
happens before final evaluation so its changes also receive review and
verification.

A slice retains its planned lane, Active work item, and target, and assigns that
lane the Batch's maximum existing Iteration plus one. Exhaustion never wraps.
Whole-work-item acceptance requires the current complete Exit Gate, completes
the lane/work item, and selects the first array-ordered planned lane whose
dependencies are integrated. Iteration numbers carry no priority. Batch closure
does not complete a milestone or begin an Epoch.

[$batch](../../agent/skills/batch/SKILL.md) skill alone makes accepted-state changes. Its pending transaction retains
exact before/after blob IDs and modes for each affected authority. Final
evaluation covers the advanced tree before one acceptance commit.

## Commit Boundary

The [$deliver](../../agent/skills/deliver/SKILL.md) skill's helper requires expected HEAD, exact staged tree, operation kind,
and a current verification receipt with its reviewed rule certificate.
Pre-commit calls the same `commit_guard` before and after candidate-tree checks
and requires all four inputs, including full expected HEAD/tree IDs. Direct
Git invocation does not substitute for those inputs. Candidate-tree hooks load
helpers from that same tree and remain side-effect-free in the invoking
repository. Linked worktree fixtures clear Git local environment variables.
Unexpected changes are attributed to exact reflog/hook/test evidence before
another actor is blamed.

Workflow commit trailers bind the operation, tree, verification digest, and
publication policy. Acceptance additionally binds delivery identity, candidate,
kind, integration receipt, and authority blob transition. Replays verify actual
Git state rather than trusting a trailer label alone. Decision-0034 owns
conversation-derived Author/Committer identity; Epoch is not a Git identity or
environment declaration.

## Publication And Recovery

Maintenance, Batch acceptance, and Epoch activation automatically publish their
exact guarded commit unless the user limits publication. A worker candidate goes
to [$batch](../../agent/skills/batch/SKILL.md) skill. The governed transport in
[$publish](../../agent/skills/publish/SKILL.md) skill validates the canonical Git `main` branch, Nix Git/OpenSSH,
the external public fingerprint, and a narrow exact refspec without force.

Remote revision equality proves publication. A different remote revision must
be ancestry-checked; if it contains the target, that delivery is published, but
new work waits for an application-supplied current base. Divergence preserves
the local commit and reports the required context. Publication failure resumes
publication of the same commit instead of repeating acceptance.

The common Git lock serializes transitions, and expected input checks detect
concurrent changes. Pre-commit recovery restores only transaction-owned bytes
and modes, preserving external edits. Lost pre-commit state requires renewed
review and evaluation. Post-commit recovery validates Git records and restores
only publication or the structured `waiting-for-context` handoff. Temporary
flags never create authorization.

[$main](../../agent/skills/main/SKILL.md) skill continues next work when the application already supplied a matching
context. Otherwise it emits the precise tuple, lane, full base, objective, and
checks required for allocation; scripts do not allocate that context.

## Handoff Continuity (decision-0063)

After a candidate, Batch acceptance, maintenance delivery, or Epoch publication
reaches its commit boundary, the controller persists a structured
`waiting-for-context` record instead of closing the operation as `complete`.
The record binds the source workflow and committed tip to an application-owned
next context. Product contexts carry the exact Epoch, Batch, Iteration, lane,
base, objective and Exit Gate; non-product contexts carry an exact base and a
reason for application selection.

Inspection exposes the record and states that the record itself schedules no
checks, compilation, or repository edits while waiting. `begin` accepts only a
matching kind, base and assignment, so a stale candidate cannot silently
retarget a new lane. The controller never allocates a context. Explicit Epoch
governance may supersede a committed waiting record after preserving its
delivery; ordinary recovery resumes publication or validates the same handoff
without rerunning completed evidence. Standing continuation
([decision-0064](#standing-continuity-decision-0064)) consumes the record
automatically instead of pausing.

Rationale: the former handoff event changed the ignored operation state to a
terminal `complete` value and retained only free-form text. The Goal therefore
looked paused after a delivery, and a later Agent could infer or repeatedly
recreate work instead of receiving a durable next assignment. A typed waiting
record makes the queue observable while retaining the no-fabricated-context and
application-ownership boundaries.

Verification exercises automatic handoff creation at local delivery and
publication, exact context matching and rejection, immutable reinspection,
post-compact rule reload, and explicit Epoch supersession. It does not invoke a
product or PyTorch suite while the operation is waiting.

## Standing Continuity (decision-0064)

The application owner may grant standing continuation for a session. Under that
grant, each delivery/publication boundary still records the structured
`waiting-for-context` handoff of decision-0063, and the same session immediately
consumes that recorded context with `begin` at its exact base and assignment,
continuing the delivery loop without a further per-step request. The record
remains immutable, context creation remains application-owned (only the
recorded context is consumed, never an inferred one), and Goal ownership,
exact matching and guarded delivery are unchanged. An explicit user limit or
revocation stops the loop at the next boundary.

Rationale: without the grant each boundary paused work until the application
re-supplied an equivalent context, which added a round trip without changing
the selected assignment. Consuming the already-recorded context keeps the
observable waiting boundary and crash-recovery semantics while removing the
pause.

Verification keeps the decision-0063 invariants (typed record, exact matching,
immutable reinspection) and adds inspection guidance that names immediate
consumption under standing continuation while the record itself still
schedules no checks, compilation, or repository edits.

## Autonomous Continuation (decision-0065)

Standing continuation is active by default across planned slices and delivery
boundaries. When an overarching objective, route, or multi-slice work item is
active, the session maintains proactive execution momentum and does not pause to
ask conversational permission or confirmation between sequential planned slices
or routine implementation steps. At each delivery/publication boundary, the
session consumes the recorded `waiting-for-context` handoff immediately via
`begin` and continues execution until the Exit Gate is achieved, a genuine
decision point arises, or an explicit user revocation occurs.

Rationale: while decision-0064 established the technical capability for standing
continuation via recorded context consumption, conversational agents would still
frequently pause after slice completion to ask user confirmation (e.g. "Shall I
proceed to Slice 2?"). In multi-slice engineering workflows, this conversational
friction stalls momentum on fully planned and approved tracks. Making standing
continuation active by default eliminates gratuitous conversational interrupts
while preserving strict crash-recovery, exact context matching, and guarded
delivery invariants.

## Process-Named Stages And One Vocabulary (decision-0085)

A stage is named for what the operation has achieved: `prepared`, `reviewed`,
`verified`, `delivered`, and `waiting-for-context` once the boundary record is
written. An event is the transition into a stage and shares its word (`review`,
`verify`, `deliver`, `publish`, plus `repair` as the amendment back-edge), and a
rule-loading action names the work still pending in the stage it serves. The
stages are derived from the work itself rather than from the coincidence of two
stages permitting the same operations, so a card can answer where the operation
is and what it needs without re-deriving the phase from fields.

Declaring a request is the edit boundary. `begin` delivers the operation's
implementation modules and makes the tree editable in one call; the separate
preparation step, its snapshot check, and the `declared` stage are gone. The
declared scope still bounds every edit, and an undeclared change is refused at
the next transition. A settled operation holds no rule action at all, so its card
reports no action, no required modules and no completion sentence, and the loader
refuses with a message naming the recorded context.

Rationale: the same moment was previously named three ways (a stage, an event and
an action), states existed that no flow reached, and one action carried an empty
module set. A stage that only separates "declared" from "ready to edit" cost a
round trip and a snapshot check that `begin`'s own delivery had already made
redundant.

Verification: the harness suites cover the transitions and the hook's per-event
stage gates; the agent-harness end-to-end walk reaches every stage with the card
naming the pending action, and the settled stage reports no action.

## One Publication Policy (decision-0086)

Maintenance, Batch acceptance and Epoch activation publish their exact guarded
commit unless the user limits publication, and the atomic maintenance path now
follows that same rule instead of forcing a local delivery. A user limit is
expressed in the request (`publication: local`) or by the atomic path's
`--publication local`, not by a path-specific default. An iteration candidate is
never published: it hands off to Batch.

Rationale: the same maintenance work reached the remote through the governed
steps but stayed local through the atomic path, so two paths disagreed about the
documented policy instead of one rule governing both.

Verification: the atomic path's publication parameter is exercised by its
self-test, and the delivery record's trailer carries the request's publication
value for both paths.

## Scope Recovery (decision-0058)

User intent, application execution assignment, and Agent-declared file scope
are distinct. Necessary companion-file discovery inside an existing task is
handled by scope amendment, preserving objective, exact base, assignment,
checks and publication policy. An explicit confirmed Epoch request may replace
an uncommitted operation; unrelated product edits are preserved in Git and kept
outside the governance candidate and verification tree.

Rationale: freezing the declared paths without a revision transition turns an
ordinary impact-analysis omission into a stalled workflow. Scope consistency
checks remain required, and temporary declarations never create a permission
requirement of their own. Recovery invalidates evidence instead of weakening
delivery checks. The [controller interface](../../agent/skills/recover/references/recovery.md)
owns the exact commands and invariant checks; tool hooks admit only those
parsers before the previous scope guard.

Verification covers omitted-summary repair through a fresh guarded delivery,
new domain rule loading, preserved blobs/modes/index, stale and replayed tokens,
HEAD/index/content races, interrupted replacement, pending acceptance,
post-commit recovery and exact hook exceptions. Governance changes no product
qualification or accepted route state beyond its Epoch coordinate.

## Task-Stop Contract

[$recover](../../agent/skills/recover/SKILL.md) skill owns the diagnostic
shape rendered by `tools/agent_diagnostics.py`. Preserve child causes and raw
tool output. External responsibility does not authorize scheduling, privilege,
cleanup, source copies, or unchanged retries. Diagnostics are current-operation
output, not product authority or historical records.

## Route Replanning (decision-0045)

[$epoch](../../agent/skills/epoch/SKILL.md) skill is explicit-only. Stage 1 is read-only and reports the exact revision and
Epoch, objective and observable success, architecture/activation/maturity/release
matrix, DAG/critical path/lane order, node dispositions, decision timing,
affected owners, residual scans, and regression plan. Without a supplied focus,
offer at most three candidates and wait for selection.

Stage 2 requires confirmation of the unchanged proposal. A complete approved
implementation plan supplies that confirmation. Recheck HEAD, worktree, and
active Epoch; changed input invalidates the proposal. No-op leaves Epoch
unchanged. Completed milestones/work items stay closed. Active/Queued nodes may
move; unchanged delivery coordinates and outputs retain their IDs. Planning
does not close evidence-bound technical decisions or implement product code.

## Epoch Governance

The governing parent rewrites affected current authority, removes obsolete
semantics, promotes reusable facts, advances Epoch, and resets Batch/Iteration
numbering while retaining completed product facts. No aliases, compatibility
parsers, dual writes, or migration ledgers remain. The next Epoch is committed
and published only after complete regression. Older-base product work needs a
current application context and renewed verification before acceptance.

## Knowledge Promotion

Promote each measured reusable claim to one source, test, contract, plan,
decision, constraint, glossary, or validated experience owner. Discard duplicate
process material. Knowledge promotion is a normal shared step with no separate
entrypoint, grading vocabulary, or archive. Standalone promotion stays within
the user's requested scope.
