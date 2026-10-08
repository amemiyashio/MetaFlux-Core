# MetaFlux Project Harness

`repo-goal.json` is the product objective and accepted-progress authority.
`repo-plan.json` is the editable recursive task graph. Project owner cards and
risk profiles select scope and checks; they do not create a second progress log.

The project flow is:

```text
inspect -> run -> settle -> deliver
```

`run` executes a ready leaf in its isolated Nix environment. `handoff` preserves
an interrupted attempt for a successor. `replan` updates the graph and invalidates
affected evidence. `settle` integrates and verifies child results. `deliver`
advances the verified parent result into the project root.

## Planning from product code

Choose a lead owner by outcome, then inspect actual source and its consumers
before defining editable paths. Include regression tests and build registration
in the same leaf. Owner cards describe responsibility; their source roots are
context, not an exclusive write fence. Parent integration inherits descendant
scopes. A leased task needs handoff before scope expansion through `replan`.

The current serving graph is in `repo-plan.json`; `inspect` provides its live
readiness and accepted progress. Its execution order is:

| Task | Concrete outcome | Acceptance |
| --- | --- | --- |
| `task-serving-baseline` | Pin/build the stock client, model and workload; register focused checks; capture repeated actual-device baseline and dispatch/fallback traces. | `check:serving-baseline` |
| `task-w4a16-route` | Audit existing W4 packing and selection; close actual gaps with parity, bounds, stock-client dispatch and baseline comparison. | `check:w4a16-route` |
| `task-swiglu-fusion` | Match the client FFN graph and integrate validated gate/up/SiLU/down macro-fusion with measured intermediate-traffic elimination. | `check:swiglu-fusion` |
| `task-aql-chain` | Batch the actual client's queue with verified ordering, visibility, final completion and recovery; regress the daemon when shared APIs change. | `check:aql-chain` |
| `task-serving-qualification` | Qualify the integrated client on Radeon 780M: correctness, long generation, fallback audit and sustained decode above 50 tokens/s. | `check:serving-qualification` |
| `goal-serving` | Integrate all child commits and rerun final hardware qualification on the exact resulting tree. | `check:serving-qualification` |

The first leaf has priority 100; subsequent leaves depend on the preceding
product results. They intentionally share graph, packing, kernel and registration
files, so their current execution order is serial. Parallelism requires a
validated decomposition into disjoint paths or explicit alternative candidates.

The token stream enters through `plugins/compat/llama_cpp/`; the daemon under
`services/metafluxd/` is a distinct execution route. Kernels live under
`plugins/backend/amd/direct/rdna3/`, and the client uses the KFD bridge under
`plugins/compat/cuda/abi/driver/src/`. The neutral `runtime/` is not the default
location for all serving work. Add runtime/compiler paths through replan only
when an inspected dependency actually needs modification.

W4 packing and kernel selection already exist in `metaflux_matmul.c`. The current
GLU dispatch in `metaflux_ops.c` uses `glu_silu_mul_f32`; this alone does not
establish whole-FFN macro-fusion. Existing symbols, historical README rates and
the old `verify_direct_route.sh` 12 tokens/s threshold do not satisfy this plan.

Build and verify the manifest-pinned stock client with declared Nix tools.
Validate model/client hashes and measure a new baseline instead of assuming
17.8 tokens/s is current. Register each missing focused check with its owning
product task; missing, skipped or failed checks remain failed acceptance.
Client/model inputs must resolve explicitly, with generated content under
repository `tmp/` or `agent/agent_tmp/`. Nix inputs remain fixed during an attempt;
a missing declared dependency needs environment maintenance before a fresh
attempt, rather than an ambient installation or a mutated environment.

The release remains deferred. Passing product qualification establishes an
accepted result; it does not publish the release.

Performance checks emit captured `repo_metadata` measurement sections following
`../repo_entry/repo-protocol.md`. Qualification produces a canonical summary
after rerunning the W4, fusion and queue checks; its assertions enforce the
actual throughput threshold. A zero exit code alone supplies no benchmark or
hardware qualification evidence.
