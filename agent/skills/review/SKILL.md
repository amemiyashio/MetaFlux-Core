---
name: review
description: Review a bounded MetaFlux implementation against its parent briefing and actual reachable behavior, select a covering verification plan, and promote material knowledge when in scope.
---

# Review

Role: controlling parent, distinct from its coding subagents.
Input: completed coherent diff, briefing, source boundaries and proposed checks.
First action: `main.py load-rules --for review` through the clean Nix entry;
read its complete modules before semantic review.

Use [implementation guidance](references/implementation-guidance.md) to compare
observable before/after behavior, actual callers and fresh/reused state.
A green existing corpus alone does not establish a removed path was unreachable.
Review unsupported cases and real client fallbacks against their owning contract.
State whether the briefing goal was achieved before another coding dispatch.
Keep implementation work in the implementation stage until the requested
behavior family is coherent across its owned boundaries. During implementation,
use focused checks only for named uncertainties. Small edits may use an empty
check plan and a review-only checkpoint; select a covering plan only when the
parent explicitly concludes that the slice is ready for qualification.

Choose covering checks for this exact phase. Preserve required modes, fixtures,
build prerequisites and Exit Gate claims. Read [$verify](../verify/SKILL.md) skill
when selecting or changing that plan. Batch integration reads its own workflow
and derives the exact candidate baseline; final Batch review is metadata only.

For Batch acceptance, Epoch governance or explicit knowledge work, read
[knowledge promotion](references/knowledge-promotion.md) and update the unique
owner before final review. For competitive multi-agent lane implementation,
apply the [3-tier roast protocol](references/roast-protocol.md) (Light, Medium,
Dark Roast) to interrogate winning implementations before final delivery.
Do not produce a review archive or progress diary.

After parent approval, run
`main.py step review --payload-json '{"summary":"Actual semantic conclusion"}'`.
Then follow the verification action card and load its rules before evaluation.
Changed content requires repair/review; rule loading alone does not renew evidence.
