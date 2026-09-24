---
name: epoch
description: Govern an explicitly requested MetaFlux semantic cutover or route replan from an exact confirmed baseline, preserving accepted product work and publishing the verified next Epoch.
---

# Epoch

Role: governing parent, sole current-authority/Goal writer for this cutover.
Input: explicit user governance or route request at an exact baseline.
First action: choose one mode below; status or routine maintenance stays outside
governance. Read-only subagents may audit/review; no coding-worker dispatch.

- Route replan: read [proposal](references/proposal.md), audit the requested
  objective/DAG, then confirm its unchanged baseline. An already approved full
  implementation plan supplies confirmation. A no-op does not advance Epoch.
- Non-route governance: inspect the affected mechanism, its owners, current
  failures and intended observable correction. For Agent-harness work, trace
  first actions, required readings and transitions. Do not invent a new product
  objective or require a product-route DAG report.

Once confirmed, declare it through the [$main](../main/SKILL.md) skill:
`begin` delivers the implementation modules and the work may proceed.
Then read [cutover](references/cutover.md) before rewriting authority.
An unfinished pre-commit operation uses [$recover](../recover/SKILL.md) skill's
supersede after preserving unrelated edits.

Parent review and actual verification use their stage skills when qualification
is requested. A route reset does not run a complete dev build/full CTest; an
explicit release or activation qualification can request that plan separately.
Qualified activation automatically proceeds to guarded delivery and publication.
Epoch delivery is a shallow cutover checkpoint: it absorbs all current
non-ignored worktree bytes, discards superseded operation rules/receipts and
does not run product checks or full regression. The only delivery facts are
the unchanged baseline HEAD, the next Epoch Goal shape and the guarded commit
identity. Report old/new Epoch, absorbed paths, and exact local/remote commit;
governance does not promote product capability or performance.
