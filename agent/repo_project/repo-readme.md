# MetaFlux Project Harness

`repo-goal.json` is the product objective and accepted-progress authority.
`repo-plan.json` is the editable recursive task graph. Project owner cards and
risk profiles select scope and checks; they do not create a second progress log.

The project flow is:

```text
inspect -> run -> settle -> deliver
```

`run` executes a claimable leaf in its worktree through the pinned Nix shell. `handoff` preserves
an interrupted attempt for a successor. `replan` updates the graph and invalidates
affected evidence. `settle` integrates and verifies child results. `deliver`
advances the verified parent result into the project root.

## Code design rule

Every generated implementation follows KISS and Occam's razor: choose the
smallest change that satisfies a measured contract, reuse an existing path
before adding an abstraction, and remove superseded branches after migration.
A new layer, option, cache strategy or state field needs a reproducible
benefit and a focused check; otherwise it is rejected during challenge.
Measure the actual bottleneck before tuning, keep one owner for each fact, and
keep diagnostics out of the product hot path.

## Planning from product code

Choose a lead owner by outcome, then inspect actual source and its consumers
before defining editable paths. Include regression tests and build registration
in the same leaf. Owner cards describe responsibility; their source roots are
context, not an exclusive write fence. Parent integration inherits descendant
scopes. A leased task needs handoff before scope expansion through `replan`.

The current serving graph is in `repo-plan.json`; `inspect` provides its live
readiness and accepted progress. Tasks with stored `ready` status may still
wait on direct or inherited parent dependencies. Use `repo_claimable_tasks`
and each task's `repo_waiting_on` to select work. Leaf delivery validates its
contract; parent integration and root acceptance remain separate results.
Report the measured decode rate alongside the final 50 tokens/s target,
without treating a relative non-regression pass as that target's completion.

The execution order is:

| Task | Concrete outcome | Acceptance |
| --- | --- | --- |
| `task-kfd-driver-repair` | Repair KFD allocation, queue, synchronization and teardown; preserve the recorded failure and verify bounded resource behavior. | `check:kfd-driver-repair` |
| `task-aql-chain` | Verify minimal queue submission and completion overhead on the repaired KFD path, without added steady allocations, copies or waits. | `check:kfd-submit-overhead`, `check:kfd-driver-repair` |
| `task-serving-baseline` | Freeze the Release W4 backend, client, model, corpus, tokens and repeated actual-device baseline. | `check:serving-baseline` |
| `task-w4a16-route` | Verify packing, bounds, scaling, arithmetic, named route coverage and fixed-baseline non-regression. | `check:w4a16-route` |
| `task-performance-contracts` | Implement the compute acceptance policy, runner/build registration, shared cache/contention evidence validation and negative tests before tuning. | `check:performance-contracts` |
| `task-bandwidth-maximize` | Maximize useful CPU/GPU cache reuse and memory bandwidth within an independently confirmed configuration space. | `check:memory-bandwidth`, `check:w4a16-route` |
| `task-compute-kernels` | Optimize useful GPU kernel throughput and measured CPU arithmetic assistance without changing W4 semantics or accepted memory placement. | `check:compute-throughput`, `check:w4a16-route`, `check:memory-bandwidth` |
| `task-swiglu-fusion` | Integrate gate/up/SiLU/down whole-FFN fusion after kernel optimization, with independently measured critical-path and intermediate-traffic effects. | `check:swiglu-fusion` |
| `task-compute-maximize` | Integrate both required compute children and revalidate their combined result before qualification. This is a coordination parent. | `check:compute-throughput`, `check:swiglu-fusion`, `check:memory-bandwidth`, `check:w4a16-route` |
| `task-serving-qualification` | Qualify the exact integrated client tree, including useful memory/compute throughput, quality, routing and all twenty sustained decode samples above 50 tokens/s. | `check:serving-qualification`, `check:memory-bandwidth`, `check:compute-throughput`, `check:kfd-driver-repair`, `check:kfd-submit-overhead` |
| `goal-serving` | Integrate all required child commits and repeat final acceptance on the exact resulting tree. | `check:serving-qualification`, `check:memory-bandwidth`, `check:compute-throughput`, `check:kfd-driver-repair`, `check:kfd-submit-overhead` |

KFD repair is the first claimable leaf. AQL, baseline and W4 delivery precede
the performance-contract task. Bandwidth optimization waits for that executable
contract; compute children inherit the bandwidth prerequisite from their parent.
SwiGLU follows kernel optimization, and qualification waits for verified compute
parent integration. These tasks share product and registration paths, so their
execution is serial. Parallelism requires a validated decomposition into disjoint
paths or explicit alternative candidates.

The new `performance-contracts` and `compute-throughput` checks are implementation
requirements owned by `task-performance-contracts`; declaring them in the graph
does not make them registered or accepted. That task also closes the inspect
ordering gap so presentation and claim use the same inherited prerequisites.
Policy and Harness changes require a fresh full self-check and explicit review
of its exact report before product acceptance. Cache attribution without counters
remains unverified; zero extra hot-path operations does not claim zero elapsed
physical submission time. Retain only code with a measured benefit under the
shared KISS and Occam's razor rule.

Bandwidth acceptance separates CPU cache, GPU cache and streaming DRAM results.
It repairs the all-thread read oracle, retains complete samples and retry logs,
and compares shared memory, GPU coarse allocations and staging in the real
client. Twenty complete paired W4 baseline/candidate runs verify the selected
configuration, alternating backend order by round. Both the median throughput
ratio and the estimated 95% confidence interval lower bound must be at least
0.99; the fixed CPU-reference perplexity ratio must be at most 1.01
on fixed evaluation inputs. Cache-equivalent TB/s is a diagnostic measurement;
final product acceptance still requires sustained decode above 50 tokens/s.
The memory-bandwidth CTests are registered through the raw collector.
The harness acceptance entry uses the release preset: expose the bandwidth suite
there as well as its bench measurement components. The check runner enables
METAFLUX_BUILD_BENCHMARKS for this acceptance automatically. Bench-only registration does not satisfy the
contract. Prior cache-audit artifacts are leads, not accepted evidence for it.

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

Build and verify the manifest-pinned client with declared Nix tools. The only
client source instrumentation exports actual generated tokens and decode time;
it changes presentation, not model arithmetic. Acceptance runs use the frozen
client package, including its server child and libraries. UI downloads are
disabled and the build cache binds the recipe, Nix inputs and complete package.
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
after rerunning the memory-bandwidth, W4, fusion and queue checks; its assertions
enforce the actual throughput threshold. A zero exit code alone supplies no benchmark or
hardware qualification evidence.

## Bandwidth acceptance raw contract

`check:memory-bandwidth` requires the exact CTests
`metaflux.memory-bandwidth.oracle`, `metaflux.memory-bandwidth.matrix` and
`metaflux.memory-bandwidth.selection`. Missing/skipped tests, absent build
artifacts and a successful exit carrying only PASS flags fail acceptance.
The native benchmark supplies the all-lane indexed oracle and CPU/GPU matrix.
The collector preserves every sample and builds the bounded client microbatch
sweep directly from fixed inputs. It rejects missing client timing probes.
It also reruns `check:w4a16-route` for client quality, throughput and routing.

Emit the existing `repo_artifacts` and `repo_measurements` stdout records.
The required input roles are `benchmark` and `kernel`, bound to this preset's
`metaflux_amdgpu_rdna3_kfd_direct_mem_bw_benchmark` and
`mem_bw_direct_stream.hsaco` under `benchmark/amdgpu_rdna3_kfd_direct/`. Raw-result documents use the existing run, HEAD, environment
and policy digest bindings. The observations are:

- `configuration-inputs`: artifact IDs for the exact selection driver, current
  backend, frozen client package, model shards, token sequence and W4 baseline
  manifest. Client/model/token digests must match the inherited baseline;
  every configuration uses the same driver/backend/inputs and W4 mode.

- `read-oracle`: rows with `repo_case`, `repo_reference` and `repo_actual` integer
  fingerprint arrays. The legal control matches; injected nonzero-lane, tail,
  paired-bit-flip, swapped-element, missed-read and stale-output cases differ.
  Use the case IDs and coverage in `repo-risk-profiles.json`. A fingerprint is
  a bounded fault detector; do not claim detection of arbitrary corruption.
- `memory-matrix`: rows with `repo_device`, `repo_pool`, `repo_actual_pool`,
  `repo_operation`, `repo_buffer_bytes`, `repo_repeat_count`,
  `repo_resident_bytes`, `repo_transferred_bytes`, `repo_metric`,
  `repo_actual`, `repo_reference` and `repo_samples`. GPU rows also record
  `repo_workgroups` and `repo_workgroup_size`. Compare the same geometry/repeats
  across pools. Read/write count one buffer, copy two and triad three.
  Preserve the CPU read controls and all GPU pool/operation/size combinations
  required by policy. This runner computes `logical-bandwidth` (bytes/ns = GB/s);
  hardware-counter-based physical-byte/cache claims need their separate raw
  counter evidence and are not supplied by these logical calculations.
- `configuration-selection`: a row for each required `repo_workload_id`
  (`client-prefill`, `client-decode`) with
  `repo_selected_id`, `repo_search` and `repo_confirmation`. The latter two map
  the same valid configuration IDs to fresh sample-log artifact IDs. Select the
  discovery winner and independently confirm every valid configuration; the
  selected confirmed median must be within 1% of the confirmed best. The
  estimated 95% confidence interval lower bound must also reach 0.99. Search
  uses ten complete rounds; confirmation uses twenty independent complete rounds.
  Use `repo_configuration_order(configuration_ids, round_id)` from the shared
  measurement module for reproducible per-round order. Every configuration
  participates in every round; the bootstrap recomputes the best each time.

Every matrix `repo_samples` array contains at least ten `sample-log` artifact IDs.
Search entries contain exactly ten and confirmation entries exactly twenty.
Each digest-bound JSON log has `repo_sample_id`, `repo_command`,
`repo_elapsed_ns`, `repo_exit_code`, `repo_timeout`, `repo_gpu_reset`, and the
same `repo_run_id`, `repo_head_revision`, `repo_environment_digest` and
`repo_policy_digest` as its raw-result document. Matrix logs have `repo_case_id`
formatted as `device:pool:operation:buffer_bytes`. Selection logs have
`repo_workload_id`, `repo_configuration_id`, `repo_transfer_ns` and
`repo_submit_to_fence_ns`, `repo_phase` (`search` or `confirmation`),
`repo_round_id` (zero based) and `repo_order` (position in the round); total
elapsed time includes transfer and completion costs.
Selection compares inverse end-to-end latency for the same workload; it does
not invent a transferred-byte count for a whole client invocation.

The selection CTest builds and invokes `metaflux_serving_selection` against the
manifest-pinned llama API and inherited client libraries. It compares microbatch
64 and 128 using the same 512-token prefill or 256-token fixed-token decode replay
after a 128-token prompt. This is graph replay for configuration comparison;
the separate W4/Serving checks measure actual autoregressive generation.
Every command emits one `MF_REPO_SELECTION` record with actual monotonic phase
latency and opt-in backend buffer-copy / synchronous submit-to-fence counters.
These counters do not claim physical DRAM bytes. The collector runs ten search
rounds and twenty independent confirmation rounds; no external command manifest
is required. Missing fixed inputs, probe symbols or timings fail the check.

Every sample binds `repo_execution_artifact_id` and `repo_output_index` to its
original output. The validator independently replays all original execution logs,
checks each output against the reference, and rejects contradictions, omitted
failed/slow outputs and aliases of the same source file under different IDs.

GPU command records also contain `repo_gpu_health`: the render device and DRM
context identity, QUERY_STATE2 flags before/after execution, observed process
IDs, and remaining process/KFD context IDs after bounded cleanup. A device
error, unavailable observation, lingering child or KFD context fails acceptance.
The file-lock probe separately tests exclusion and release after abnormal owner
exit. It is not evidence of GPU resource release.
Preserve every attempt, including failed runs and slow samples. A nonzero exit,
timeout, GPU reset, nonfinite/nonpositive latency, reused sample or digest
mismatch blocks acceptance. Every sample-log artifact must participate in the
recorded samples: omitting a retry or slow/failing log blocks acceptance. Retry
is diagnostic, not permission to hide faults.

Long executions keep their lease renewed through scheduler/adapter updates.
After interruption or expiry, use the lifecycle recovery and reclaim the task
before further edits. Contract changes require handoff/replan; old attempts and
worktrees remain available for diagnosis, with affected evidence invalidated.

## Serving measurement and baseline contract

Serving policies require twenty measured pairs after one warmup per backend.
Every warmup and measured run generates exactly `repo_decode_tokens` (currently
256) with `--ignore-eos`. Shortened, unequal or extra token samples fail even
when their apparent rate exceeds the throughput threshold.
`repo_pairs` records `repo_round_id`, `repo_execution_order`,
`repo_baseline_log` and `repo_candidate_log`. Even rounds run baseline first;
odd rounds run candidate first. All `performance-log` artifacts participate.

The frozen baseline binds the complete workload command, including prompt,
token limit, threads and context. Only client/model paths vary by worktree;
their content digests stay fixed. Matching both backends with a changed workload
does not satisfy the baseline contract.

The fixed client's raw log contains one `MF_REPO_TIMING` JSON line with
`repo_generated_tokens` and `repo_decode_elapsed_ms`. The shared checker derives
tokens/s from those values; rounded display rates and process elapsed time are
diagnostic. The sampler appends one `MF_REPO_EXECUTION` line binding the actual
command, run/HEAD/environment/policy, round/order, backend digest, W4 mode,
elapsed time, exit code, timeout and reset diagnostics. Failed commands stop
acceptance immediately; logs are created exclusively and never overwritten.

The shared validator uses 10,000 standard-library bootstrap resamples, seed 1729,
and the 2.5/97.5 percentiles. Serving resamples whole pairs; configuration selection
resamples whole confirmation rounds. Report the estimated interval alongside
the point ratio. A crossing interval creates a blocking evidence finding;
repeat the entire check with a new run ID and retain the previous results.
These are finite-sample estimates, not guarantees against measurement bias.

`serving-baseline/<run-id>/` freezes the W4 backend, client/server package, tokens,
CPU quality reference and replayable raw results. Only a successful shared check
writes `repo-baseline-acceptance.json`. Performance observations bind
`repo_baseline_manifest` and, for downstream checks, `repo_baseline_acceptance`
artifact IDs. The manifest records the exact source commit, input/package digests
and `repo_weights_mode: w4`. The same W4 mode is used on both comparison sides.
Historical W8 results are retained as diagnostics, without new-contract credit.

Downstream checks inherit a current-policy accepted baseline whose commit is
already integrated. They replay its raw evidence through the same validator.
Final delivery preserves this capsule in the project root before worktree cleanup.
New worktrees resolve that preserved copy against accepted scheduler history.
Missing model shards and evaluation inputs are copied within the repository,
using independent reflinks where supported. Existing inputs and copied content
must match the frozen digests; inheritance never overwrites a mismatched input.
New acceptance contracts reopen baseline/W4 verification through the existing
replan operation; a prepared patch stays under `agent/agent_tmp/` until the
current self-check receives explicit human review. Stored old task states do
not constitute acceptance under the tightened contract. Bandwidth remains the
first optimization after KFD/AQL, baseline/W4 and executable performance
contracts, followed by compute kernels, SwiGLU, compute-parent integration and
final qualification. Every final
candidate sample must exceed 50 tokens/s.
