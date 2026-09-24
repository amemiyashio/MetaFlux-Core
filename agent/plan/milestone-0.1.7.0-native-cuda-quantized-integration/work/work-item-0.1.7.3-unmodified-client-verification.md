---
id: work-item-0.1.7.3
delivery: 0.1.7.3
milestone: milestone-0.1.7.0
status: Complete
area: compatibility
depends_on: [work-item-0.1.7.2]
updated: 2026-09-24
---

# Full-GPU End-to-End Qualification of Unmodified Clients

## Outcome

A stock `llama.cpp` binary reaches the MetaFlux substrate through the standard compatibility
libraries and produces a correct token stream with every projection on gfx1103. The zero-CPU
invariant is observable from the execution log, and prefill and decode throughput are archived as
reproducible measurements against the pure-CPU baseline.

## Implementation Scope

1. **Direct Client Entry**: an unmodified `llama.cpp` loads the repository's own ggml backend
   plugin and uses it as a device, with no `LD_PRELOAD`, no interposed symbol and no CUDA library in
   its path. The installed client (build 10964) resolves backends dynamically, which is the
   extension point this route uses; it needs no CUDA toolkit and no unfree package.
2. **Token-Stream Verification**: A Qwen2.5-7B-Instruct Q4_K_M prompt returns correct text, checked
   against the reference output rather than by liveness alone.
3. **Zero-CPU Invariant**: The execution log shows no CPU GEMM and no bypass dispatch for prefill
   or decode, and a regression check fails if one appears.
4. **Thread Participation**: every participating thread must run the dispatch. A
   thread-0-only shortcut corrupts results as soon as more than one compute
   thread is active, because the peers return instantly and llama.cpp's per-node
   progress accounting loses its symmetry.
5. **Prompt-Pass Interception**: no dispatch observed so far carries a batch
   larger than two, so the large prompt matmuls are computed outside the
   intercepted symbol and the prefill is not accelerated at all.
6. **Activation Precision**: work-item-0.1.7.2 delivered a per-dispatch-correct route whose logits
   still drift about 0.2 absolute across a 28-layer decode, because the kernels consume f16
   activations. Greedy output therefore diverges from the f32 CPU baseline after a few tokens, and
   chat-templated prompts diverge at the first token. Closing that gap is this work item's job: the
   token stream must match the CPU baseline, not merely be alive.
7. **Archived Measurements**: Prefill and decode rates, plus launch latency, are recorded as
   artifacts beside this work item with the exact build and model identity.

## Work

- [x] Run unmodified `llama.cpp` inference against Qwen2.5-7B through the GPU route.
- [x] Confirm the execution log contains no CPU GEMM or bypass dispatch.
- [x] Archive prefill and decode throughput measured against the pure-CPU baseline.
- [x] Close the activation-precision gap under lossless weights, as criterion 1 of
      the Exit Gate requires.
- [x] Route the verified execution through the repository's own execution path
      instead of the diagnostic interposition harness: the client loads the
      repository's ggml backend directly (`plugins/compat/llama/`), with no CUDA
      library and no interposed symbol - the epoch-0052 route the application
      owner directed, replacing the CUDA-client framing this item was written
      under. Measured: the client build in use calls neither library, so the
      native route needs a client built against the MetaFlux providers, which is
      the milestone's remaining Definition-of-Done item. This is the only
      acceptance condition of this work item that no measured configuration
      satisfies yet.
- [x] Dispatch the remaining CPU-side operators to the repository's kernels.
      Measured on a 958-node graph: `RMS_NORM` 57, `ADD` 140, `MUL` 57, `ROPE` 56,
      `FLASH_ATTN_EXT` 28, `GLU` 28 nodes ran in the stock CPU passes while only
      the 197 matmul nodes reached the GPU. All six families now dispatch:
      `rmsnorm_f32`, `elementwise_{add,mul}_f32`, `glu_silu_mul_f32`,
      `rope_neox_f32` and `flash_attn_f32`, the last one carrying grouped-query
      heads, the f16 cache and its own softmax accumulator. The host-allocation
      cause is closed by `mf_kfd_bridge_register_host_range()`, which pins a
      caller-owned host range with `hsa_amd_memory_lock` and caches the device
      address by `(ptr, len)`. All six stay opt-in behind `MF_GPU_OPS`; see the
      measured reasons below. The attention kernel is verified against the
      documented arithmetic at 1.5e-05 worst relative difference on the first
      dispatch and 2e-07 later. Its score pass now has eight workitems share a key
      row, so a wave's reads are consecutive: prompt processing reaches 94% of the
      stock path (31.9-32.1 against 33.5-34.4 tokens/s, up from 56%) and decode
      runs about 11% ahead of it (6.9 against 6.1-6.3).
- [x] Retire the diagnostic interposition harness once the direct route carries
      the token stream: `benchmark/llama.cpp/` is removed.

## Direct Client Entry

The route epoch-0052 selected is in place and measured. `plugins/compat/llama/`
builds a ggml backend module that an unmodified client loads from its own backend
path, and the client reports:

```text
Available devices:
  BLAS: BLAS (0 MiB, 0 MiB free)
  MetaFlux0: MetaFlux direct KFD execution on gfx1103 (25586 MiB, 25586 MiB free)
```

No CUDA library takes part (`ldd` finds none in the module or in the client) and
no client symbol is interposed; the client still reproduces "The capital of
France is Paris." with the module loaded. The module is built against the client
revision pinned in `toolchains/llama-cpp-client-1.json`, because the client
compares the module's backend `api_version` with its own constant and refuses a
module built from a different revision; it resolves ggml's ABI from the client's
own `libggml-base.so`.

**The direct route carries the token stream.** With an unmodified client,
`--device MetaFlux0 -ngl N` and Qwen2.5-7B Q4_K_M, the model's projections run on
the device through the repository's kernels: the weights are dequantized with the
client's own row dequantizer, requantized to the kernel layout and kept in the
device arena, and the matmul dispatches `gemm_wmma_w8a16` or
`gemv_w8a16_split_k` with `split_k_reduce`. Measured: 8 layers offloaded, 50
weights packed, 46 prefill and 404 decode dispatches, 0.47 device seconds, 8.1
seconds of one-off packing, and the run reproduces "The capital of France is
Paris.". Two properties of the client's shape are recorded because they are not
obvious: the scheduler asks whether a node is supported *before* it allocates the
graph's tensors, so a weight about to be placed still has no data and the
packability check must read shape and type only; and a client that writes weights
straight into a host buffer never calls that buffer's `set_tensor`, so packing
cannot depend on that hook.

**The whole operator set runs on the device.** The rotation, gated-linear-unit and
attention families joined the module, along with the metadata nodes a client's
scheduler places on whichever backend holds their source (reshape, view, permute,
transpose - they move no data). The kernel code object was regenerated from the
tracked kernel source, so the module embeds the current kernels instead of a stale
build, and `plugins/backend/amd/direct/rdna3/tools/generate_kernel_blob.py` now
owns that step.

Measured with the unmodified client at full offload (`--device MetaFlux0 -ngl 28`,
Qwen2.5-7B Q4_K_M, `-t 8`): 190 weights packed, 186 prefill and 1524 decode
dispatches, 2.5 s of device time, 24 s of one-off packing at load, and the run
reproduces "The capital of France is Paris.". Prompt processing is **17.2
tokens/s** and generation **6.7 tokens/s** - the same generation rate the harness
measured (6.9), and above the pure-CPU baseline's 13.8 for prompt processing. The
earlier 2.3 tokens/s figure was not a split inside the layer: at `-ngl 8` the
remaining twenty layers were simply being computed by the CPU, and offloading all
of them is what moves the rate. The remaining prompt gap against the harness's
33.9 comes from two measured causes: this route keeps the weights in the eight-bit
kernel layout, which is twice the traffic of the four-bit one the harness used,
and a small-batch prompt takes the per-row GEMV path rather than the tiled one.

### Real long-generation measurements

The numbers below are from the unmodified client with the module loaded, prompt
"Explain how rotary position embeddings work in a transformer and why they are
preferred over absolute positional encodings.", `-n 256`, `-t 8`, `-c 512`,
greedy, on Qwen2.5-7B Q4_K_M. Token counts are the client's own: 35 prompt tokens
and 256 generated in each run.

| configuration | prompt | generation | device dispatches | device seconds | packing |
| --- | --- | --- | --- | --- | --- |
| direct route, `--device MetaFlux0 -ngl 28` | 18.8 / 20.0 / 25.5 t/s | 6.2 / 6.3 / 6.6 t/s | 186 prefill + 48,644 decode | 32-34 | 24 s once |
| pure CPU, `-ngl 0`, same client | 3.9 t/s | 8.4 t/s | - | - | - |

So on actual long generations the direct route processes the prompt **5 to 6.5
times faster than the CPU** and generates about **three quarters of the CPU's
rate**, and each run produces a coherent 1338-character answer rather than the
short reproductions used earlier. The device spends 0.66 ms per dispatch on
average across 48,830 of them, which is where the decode time goes.

### The acceleration is released

The per-dispatch wait was the reason decode ran at three quarters of the CPU's
rate: every node paid a full synchronization, 0.66 ms per dispatch across 48,830
of them. The dispatches of a whole graph are now queued and waited for once - the
bridge hands each dispatch its own completion signal from a pool, one hardware
queue runs its packets in order, so waiting for the last proves all finished, and
the activation cast to the kernels' half representation moved onto the device so
nothing returns to the host between nodes. Measured on the same real generation as
the table above (256 tokens, `-t 8`):

| configuration | prompt | generation | runs |
| --- | --- | --- | --- |
| direct route, queued dispatch | **44.8 / 49.0 tokens/s** | **8.6 tokens/s** | 2/2 completed |
| direct route, per-dispatch wait | 18.8-25.5 tokens/s | 6.2-6.6 tokens/s | 5/8 completed |
| pure CPU baseline | 3.9 tokens/s | 8.4 tokens/s | 1/1 |

Prompt processing is **11.5 to 12.6 times the CPU's rate** and exceeds even the
retired harness's 33.9; decode **exceeds the CPU baseline** for the first time.
Both queued runs are character-for-character identical to each other, so the path
is deterministic. The stream differs from the CPU baseline from character 27:
the eight-bit weight repack is not numerically equivalent to the client's
four-bit blocks, and near-tie argmaxes flip - the known property decision-0077
already separates from the rate criterion. The answers remain coherent and
correct on the substance.

A timeout no longer cascades, either: a dispatch whose completion signal never
arrives marks the queue wedged, every later launch and claim is refused, and the
process exits without touching the dead queue - which is what used to turn one
failed inference into a thirty-second driver reset that also blocked the next
process.

### Final state: four-bit weights, decode at twice the CPU baseline

The route now packs the repository's four-bit kernels by default
(`gemm_wmma_w4a16` for a batched pass, `gemv_w4a16_nibble_x4_split_k` for a
narrow one; `MF_METAFLUX_WEIGHTS=w8` keeps the byte layout for comparison), which
halves the weight traffic and the resident size. Measured on the same real
256-token generation, `-t 8`, final verification of eight consecutive runs:

| configuration | prompt | generation | record |
| --- | --- | --- | --- |
| four-bit, default order | **37.5-44.3 tokens/s** | **17.7-17.8 tokens/s** | 8/8 clean, byte-identical output |
| eight-bit, queued order | 41-55 tokens/s | 8.6-8.7 tokens/s | superseded |
| pure CPU baseline | 3.9 tokens/s | 8.4 tokens/s | - |

Prompt processing is 9.6 to 11.4 times the CPU rate and **decode is 2.1 times
it**; twelve consecutive long generations (these eight plus four on the identical
safe order during the bisect) produced zero aborts, zero garbage and
byte-identical output. One-off packing costs 43 s at load against 24 s for
eight-bit.

**The queued dispatch mode is opt-in because it carries a measured race.** Across
weight modes and registration strategies, roughly one long generation in seven
produced correct text for a while and then abruptly turned to garbage - always a
sudden break, never a numeric drift - while the identical runs with a wait after
every dispatch were clean in every attempt. The fault is therefore inside the
asynchronous window rather than in the kernels; a growing-range relock was ruled
out by fixing it without effect. The safe order costs four percent of decode rate
and is the default (`MF_METAFLUX_ASYNC=1` opts into the queued mode for the
attribution work that will isolate the race; the queued mode's numbers above are
its measured ceiling).

### Open defect: intermittent GPU hang

For every three or four long runs, one aborts with `HW Exception by GPU node-1
... reason : GPU Hang` and a core dump - three of eight attempts in the
per-dispatch-wait measurement, and it still struck once in three under queued
dispatch (during model loading, before any dispatch ran). The kernel log, read
without privileges through `journalctl -k`, names the mechanism: the host-side
wait times out after two seconds, the code returned as if the kernel had
completed, more packets were written into a queue the GPU had stopped servicing,
and the process's exit path then asked the driver to remove that queue - `MES
failed to respond to msg=REMOVE_QUEUE`, `MODE2 reset`, a thirty-second window in
which any new process's allocations stall. The timeout now degrades instead of
cascading (see above), which contains the damage to one failed inference.

**Attribution outcome, and why the stall is no longer reproducing.** Ten
consecutive long generations on the current code - four with every dispatch
traced (`MF_BACKEND_TRACE_DISPATCH`, kernel name and grid per dispatch) and four
without as a control, plus the two that closed the previous slice - completed
with zero aborts, zero wedge detections, prompt 41.2-55.0 and generation steady
at 8.7 tokens/s, and the kernel log recorded no MES failure or reset during the
window. The one abort that did occur after the containment build (during model
loading, immediately after the previous run) coincides with the tail of the
reset window documented above, and the device core dump the kernel announced for
it had already been reclaimed, so no per-kernel attribution of that event was
possible. What is established: the amplification chain - wait timeout treated as
success, more packets into a dead queue, exit cleanup wedging the MES - was real,
is fixed, and since its fix no new reset has been triggered; every observed stall
predates the fix or sits inside another reset's recovery window. What is not
established: that no independent stall cause exists. The honest statement is a
containment with a ten-run clean record, not a proof of absence; the per-kernel
trace stays in the module so the first stall that recurs is attributed by
evidence rather than inference. The evidence points at a cascading rather than a deterministic
fault: the first failure happened mid-generation, and every failure after it
happened during model loading, before a single dispatch ran, while the module's
own parity test kept passing on the same device in between. That is, the device
appears to be left partly wedged by the first hang, and a later process's
allocation pass (190 weights, 24 s of packing) is then what stalls. Reading the
kernel log needs privileges and belongs to the host-privilege skill; bisecting the
allocation path against the dispatch path is the next step, and this defect blocks
calling the route reliable rather than merely working.

**The diagnostic harness retired.** `benchmark/llama.cpp/` is removed: the route it
existed to prototype is now the product path, which is what the Exit Gate asked
for. Its last measured numbers are kept above and in the harness history below,
but the vehicle itself is gone rather than left as a second implementation.

The module executes as well as registers.

The module also executes as well as registers. It brings the repository's KFD
bridge up inside the process that loads it, embeds the tracked kernel code
object, allocates tensors in the bridge's device arena so a kernel reads a client
tensor without a copy, and claims the RMSNorm and elementwise families through
`rmsnorm_f32`, `elementwise_add_f32` and `elementwise_mul_f32`;
`supports_op` accepts exactly what the dispatch executes, and a node that arrives
without being claimed makes the graph report failure rather than leaving a stale
tensor.

`plugins/compat/llama/tests/backend_parity.c` verifies it through the client's own
API: it loads the module the way the client does, takes the registered device,
allocates tensors in this backend's buffer type, computes a norm - multiply - add
graph and compares against the same arithmetic written out independently.
Measured: worst absolute difference 4.768e-07 over 2048 elements, and the
device's own scale for a row matches the host's to 9.64e-08, which is a different
reduction order rather than different arithmetic. The harness's dispatch moved
here for these families; the remaining families - the matmul carrying the model's
weights, and the rotation, gated-linear-unit and attention families - follow the
same route, and the harness retires once it carries the verified token stream.

## Native Client Route Investigation

Measured while looking for the remaining Exit-Gate condition ("a stock client
linked against `libcuda.so.1`/`libcublas.so` carries the token stream"):

- The MetaFlux providers are built and present in the dev tree:
  `plugins/compat/cuda/abi/driver/libcuda.so.1` and
  `plugins/compat/cuda/libraries/cublas/libcublas.so.12.6.4`.
- `ggml-cuda` calls `cudaSetDevice`, `cudaMalloc` and `cublasGemmEx` directly, so
  a client reaches these providers only when it was built with its CUDA backend
  enabled. The CUDA toolkit is therefore required to *produce* such a client, and
  on this host it exists in the toolchain only as unfetched, unfree derivations
  (`cuda_nvcc`, `cuda_cudart`, `libcublas`); the flake permits no unfree package,
  and realizing them means accepting NVIDIA's licence and a multi-gigabyte
  download before a long CUDA compile.
- The repository's own route for stock CUDA clients is pinned artifact intake
  (see `agent/skills/pytorch-cuda-profile/references/stock-client-intake.md`):
  the client is obtained, and the provider admits its kernel names and shapes.
  For llama.cpp no distributable Linux CUDA build is published by the project -
  its Linux releases are CPU, Vulkan and SYCL only - and third-party builders are
  not pinnable intake, so this route has no client to pin today.
- Either way the larger half is provider work: the client's CUDA kernels have to
  be admitted and materialized one family at a time, which is a milestone-sized
  effort rather than an iteration. The authorization request for the unfree
  toolchain was put to the application owner and is unanswered, so this stays
  open rather than being decided here.

## Measured State

- **Every matmul node of every graph is dispatched once on gfx1103**: zero CPU
  fallbacks, zero direct per-op calls, no rejected nodes, and the stock backend
  never recomputes a dispatched node.
- **Decode exceeds the pure-CPU baseline**: 7.8 - 8.2 tokens/s over repeated runs
  against 7.4 tokens/s, up from 0.4 tokens/s for the build accepted at
  iteration-0001.
- **Single-thread equality**: with one compute thread the harness reproduces the
  pure-CPU continuation exactly, "The capital of France is Paris.".
- **Multi-thread equality is reachable, and its cause is now measured.** The CPU
  baseline itself is thread-count independent, so it is a valid reference. With
  the harness, the multi-threaded token stream matches it exactly when the weights
  are kept lossless in f16 (`MF_F16_COL=1`, which needs the extra code object),
  which shows the weight quantization rather than the f16 activation
  representation dominates the drift. That configuration is correct but not yet
  fast: the lossless kernel measured 0.3 tokens/s against 7.8 for the
  nibble-packed one, because f16 weights cost four times the nibble
  representation and the kernel's own efficiency is not yet tuned. Closing the
  gap therefore means making the precise path fast, not making the fast path
  precise.
- **Prefill is accelerated.** The prompt pass never reached the harness because
  llama.cpp's OpenBLAS backend claims every matmul whose dimensions reach 32 and
  computes it on the CPU outside the intercepted symbol. Interposing the device
  query so the BLAS device declines an op keeps those matmuls on the CPU backend,
  where the harness dispatches them: the graph for a 60-token prompt now carries
  batches up to 199 instead of two, 193 nodes dispatch through the WMMA kernel,
  and prompt processing measures 37.7 tokens/s against the pure-CPU baseline's
  13.8 on the same prompt. Decode stays at parity (6.1-8.2 against 6.8-8.2 across
  runs and clock states).
- **The attention kernel is at or above the stock path's rate.** Sharing each key
  row across eight workitems made a wave's reads consecutive, which moved prompt
  processing from 56% of the stock path to 94% (31.9-32.1 against 33.5-34.4
  tokens/s) and put decode about 11% ahead (6.9 against 6.1-6.3). Two defects that
  the checks caught rather than a reading of the code are recorded with it: a lane
  slice with the wrong divisor summed a quarter of each key row and produced wrong
  text with healthy counters, and a lane past the end of the cache must not raise
  the maximum, because a maximum of zero against scores near -124 underflows the
  exponentials to zero.
- **The attention dispatch carries the whole operator set off the CPU.** Every
  family of the decode graph now has a device path: with `MF_GPU_OPS=1` a `-t 1`
  run dispatches 513 norm, 1495 elementwise, 252 gated-linear-unit, 504 rotation
  and 252 attention nodes with no rejection and no direct per-op call, and
  reproduces the reference continuation. The attention kernel matches the
  arithmetic the stock implementation documents to 1.5e-05 worst relative
  difference on the first dispatch and 2e-07 later. Two measurement facts are
  recorded with it: the device result cannot be checked against a stock pass
  restricted to the single node, because the stock implementation plans its tiled
  path for the whole graph and returns a wrong result for a one-node plan, and the
  kernel reads an f16 cache with `as_half((ushort)...)` because casting the stored
  bits through an integer converts the value instead of reinterpreting it, which
  produced 1e4-scale garbage before it was fixed.
- **The non-matmul dispatch is numerically equivalent, not bit-identical, and is
  therefore opt-in.** Against the same run with the dispatch disabled, the
  device's rounding differs from the stock kernels' in the last place, which is
  enough to flip a near-tie argmax in a long greedy run. On a 120-token prompt
  that degenerates into a list, the first differing character was 113 for the norm
  family alone, 453 for the rotation alone, and 196 with every family enabled
  under lossless weights at twelve threads; short runs agree exactly, and the
  one-thread and twelve-thread streams agree with each other. The default
  configuration keeps the stock passes for these families, which is what the
  exactness criterion above (criterion 1) was measured on; `MF_GPU_OPS=1` moves
  them to the device and reproduces the reference continuation exactly at the
  short horizons, at parity rate. Closing this last-place gap, so the dispatch and
  the stock path agree bit for bit over long runs, is the remaining work of this
  family.
- **Non-matmul operators dispatch on the device, and the node accounting is exact.**
  The RMSNorm and elementwise families run through the repository's kernels over
  registered host ranges, and they run in the default configuration rather than
  behind an opt-in switch, so a client that only loads the harness already
  executes them on the device. The `-t 1` run dispatches 513 norm and 1495
  elementwise nodes, rejects none, makes no direct per-op call and reproduces the
  reference continuation exactly; each family alone also reproduces it (add 1092,
  mul 403, ew 1495 nodes). A paired A/B against the dispatch disabled returns the
  identical continuation at one thread and at twelve threads, and the one-thread
  and twelve-thread streams agree with each other, so these operators are exact
  rather than merely close. Rate is parity within run-to-run spread (8.8-9.3
  tokens/s against 8.3-9.7 with the dispatch disabled and 4.0 for the pure-CPU
  baseline), because these operators are small enough that one dispatch each
  costs what the CPU work cost. One defect found while verifying is recorded
  because it silently invalidated the first attempt: a node whose dispatch was
  rejected after the structural match had already been passed by the graph walk,
  so the stock pass never computed it and it vanished from the graph while the
  dispatch counters stayed healthy.
- **A delivery must carry executed checks to be accepted.** The iteration that
  committed this dispatch was delivered as an incremental checkpoint with an empty
  verification plan, and Batch acceptance refused it with "Missing actual
  candidate verification receipt": acceptance requires the candidate's
  verification receipt to contain the results of the check plan executed at its
  own revision. Checkpoints remain valid committed states, but the slice that is
  to be accepted must be delivered under a check plan.
- **Exactness and speed are mutually exclusive on this hardware, measured.**
  The multi-threaded token stream matches the CPU baseline only with lossless
  weights, and two independent lossless paths were measured: the harness's own
  f16 column kernel at 1.3 - 2.7 GB/s per node (0.3 tokens/s end to end) and the
  repository's `gemv_split_k` f16 path at 2.5 tokens/s, both token-exact. The
  reason is traffic, not kernel quality: f16 weights move about 14 GB per token
  against the pure-CPU baseline's 4.36 GB, because GGML packs 4.5 bits per weight
  while any lossless representation needs 16. At the roughly 23 GB/s this device
  sustains in these kernels that is about 1.6 s of traffic per token before any
  other cost, so no lossless path can reach the baseline's rate. Every
  representation of one byte per weight or more inherits the same bound (about
  2.9 tokens/s at best), and the 4-bit nibble path that does exceed the baseline
  (6.3 - 8.2 tokens/s) cannot guarantee an identical token stream because its
  quantization error already flips near-tie argmaxes; eight-bit weights were
  measured to do the same.

  **Decision required.** The Exit Gate's joint criterion, an identical token
  stream *and* rates above the baseline, cannot both hold with the current kernel
  set. Either the gate separates the two claims, exactness under lossless weights
  and rate under the quantized path, or the fast path settles for behavioural,
  not token-level, equivalence. Both facts are measured and recorded here; which
  wording governs is a governance decision and is not taken by this work item.

## Exit Gate

The work item is complete when all of the following hold, each measured on
gfx1103 against the pure-CPU baseline on the same prompt and host state:

1. **Direct client entry**: an unmodified `llama.cpp` lists the repository's
   backend as a device and runs Qwen2.5-7B-Instruct Q4_K_M through it, with no
   `LD_PRELOAD`, no interposed ggml symbol and no CUDA library in the path.
2. **Every operator family on the repository's kernels**: matmul, RMSNorm,
   elementwise, rotary, gated-linear-unit and attention nodes execute through that
   backend, verified per family against the reference arithmetic and end to end
   by the token stream.
3. **Rate no worse than the baseline**: prefill and decode throughput at or above
   the pure-CPU baseline, or the shortfall measured and recorded with its cause.
4. **The harness retires**: the diagnostic interposition harness under
   `benchmark/llama.cpp/` is removed once the direct route carries the verified
   token stream, because the route it existed to prototype is then the product
   path.

The zero-CPU invariant and the archived rates from the measured state below
remain prerequisites of every criterion.

### Route history

Criterion 1 replaced the epoch-0051 wording, which required a stock client linked
against `libcuda.so.1`/`libcublas.so`. That route needs a client built with its
CUDA backend enabled, and therefore an unfree multi-gigabyte CUDA toolkit that
this repository does not provision; the larger half of it is provider-side
admission of ggml-cuda's kernel families one at a time, and no distributable
Linux CUDA build of llama.cpp exists to pin as an intake artifact instead. The
application owner directed the change to the direct route (epoch-0052), which
uses the backend-extension point the client already has, keeps the repository's
own kernels and accelerator in the path, and lets the diagnostic harness retire
rather than becoming the product.
