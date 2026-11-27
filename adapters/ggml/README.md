# MetaFlux ggml Backend

This adapter is the temporary full-model validation harness for the AMD native
driver path. It connects the manifest-pinned llama.cpp/ggml ABI to the AMD C17
runtime and owns tensor/operation mapping, supported-input predicates and
source quantization decoding. Mathematical packing and kernel dispatch belong
to compute. Device memory, queues and completion belong to execution.

```text
llama.cpp -> adapters/ggml -> runtime/targets/amd
          -> compute/core/dispatch -> compute/targets/amd/rdna3
          -> runtime/execution -> platform/gpu/amd-kfd/bridge
```

The harness bypasses metafluxd and the C++ Provider registry. It measures how
native KFD/HSA execution behaves under real inference and supplies a reference
for integrating that execution capability into the upper MetaFlux stack. Its
model results describe the tested direct configuration. Measuring the added
overhead of the integrated stack requires a paired run with equivalent kernels,
resource placement, work and completion semantics.
See the [AMD integration target](../../docs/architecture/module-layout.md#amd-直连与上层接入) and
[capability scan](../../docs/architecture/module-capabilities.md).

## Supported route

Capability predicates qualify each shape, dtype, stride and operation.
The bounded GPU path includes matmul, RMSNorm, add/mul with supported broadcast,
GLU SiLU multiplication, RoPE, masked attention and KV SET_ROWS. Metadata-only
nodes do not imply GPU arithmetic. Unsupported graph operations may remain on
the client CPU; the measured model's CPU operator trace contains GET_ROWS.

W4 mode uses compute-owned packing and shape dispatch. Single-row decode uses
the split-K scalar path; 2–31 rows use shared-row GEMV; M>=32 selects WMMA
for supported inputs. W8 retains its M16 transition. Sensitive affine Q4_K/Q6_K
weights use the existing integer/F32 route rather than lossy W4 repacking.
These dispatch rules do not establish support for every ggml quantization type
or arbitrary model graph.

GPU-addressable host buffers avoid some transfer stages, but synchronous
completion and output copying still exist. GLU fusion does not establish a
complete fused FFN. The current attention kernel uses separate LDS regions
for maximum and exponential-sum reductions.

## Build the pinned client and backend

[Client manifest](../../toolchains/llama-cpp-client-1.json) pins revision
`b29c606e28a01b1bc8c1351026a0fa6e616bf6c4` and the expected client package.
[build.sh](build.sh) materializes the client under `tmp/build/`, disables
UI downloads, and builds the backend with declared ROCm tools:

```sh
python3 -B .agent/repo_entry/repo_write_hook.py -- \
  nix develop .#rocm --ignore-environment --keep HOME --keep USER \
  --command bash adapters/ggml/build.sh
```

The client binaries/libraries are in `tmp/build/llama.cpp-client/bin/`.
The backend is `tmp/build/release/adapters/ggml/libggml-metaflux.so`.
For enumeration, point `GGML_BACKEND_PATH` at that module and
`LD_LIBRARY_PATH` at the client library directory:

```sh
python3 -B .agent/repo_entry/repo_write_hook.py -- \
  nix develop .#rocm --ignore-environment --keep HOME --keep USER --command \
  env GGML_BACKEND_PATH="$PWD/tmp/build/release/adapters/ggml/libggml-metaflux.so" \
  LD_LIBRARY_PATH="$PWD/tmp/build/llama.cpp-client/bin" \
  tmp/build/llama.cpp-client/bin/llama-cli --list-devices
```

A successful build or enumeration is not model qualification.
The [W4 concurrency report](../../docs/performance/2026-11-10-gpu-midsize.md)
uses `MF_METAFLUX_GPU_COMPUTE=1`, `MF_METAFLUX_WEIGHTS=w4`,
`MF_METAFLUX_ASYNC=0` and `MF_ATTN_AUDIT=0`, with
`-t 1 -tb 1 --poll 0 --poll-batch 0 -ngl 99 --kv-unified`.
These settings describe that tested recipe, not a universal default.
The report binds the model, client, module hashes, prompts and output checks.

### Enable wave-lane attention on Radeon 780M

Set `MF_METAFLUX_ATTN_WAVE8=1` in the server environment. The gfx1103 kernel
sums eight partial scores per key within a wave. Dispatch selects it for
attention operations with up to 2,048 KV positions. Longer operations use the
standard kernel. Leave the variable unset or set it to `0` to use the standard
kernel throughout.

From the repository root, this starts the native Qwen server with sixteen
slots sharing a 4,096-token context. Pass the first shard of the model to the
launcher and keep both GGUF shards in the same directory.

```sh
python3 -B .agent/repo_entry/repo_write_hook.py -- \
  nix develop .#rocm --ignore-environment --keep HOME --keep USER --command \
  env MF_METAFLUX_ATTN_WAVE8=1 bash adapters/ggml/serve-qwen-history.sh \
  benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  -np 16 -c 4096
```

## Validation and remaining work

Tests and evidence have distinct purposes:

- [W4 route](tests/test_w4a16_route.c): independent CPU reference and exact
  shared-row/serial GPU comparison, including M16/17/31/32 and split-K cases.
- [Affine route](tests/test_affine_route.c): supported affine operators,
  repeated RMSNorm and attention correctness.
- [GPU residency](tests/gpu_residency.cpp): model quality and routing observations.
- To check split I8 projections through ggml, run
  `python3 -B benchmark/gpu_weight_cache/verify_rows8_widths.py --i8-split-rows`
  from the repository root in the ROCm development environment with the Qwen
  fixtures. It checks the first block's affine FFN route and compares the full
  final-position logits for 2–8 active sequences on both model sizes against
  the frozen eight-row output and its prefixes. [Split I8 validation and serving results](../../docs/performance/2026-11-19-i8-decode-study.md)
- [Midsize evidence checker](tests/gpu_midsize_check.py): source/artifact binding,
  logits, output text, measured throughput, CPU/GPU telemetry and retained failures.
- [CTest registration](CMakeLists.txt): owning build and regression entrypoints.

Run formal checks through Harness `run --repo-execute` or parent `settle`;
these bind the live task, pinned environment and evidence. Development checks
do not replace those acceptance records.

The November 10 W4 study measured 15.29 token/s single-stream and 50.33
token/s aggregate at sixteen requests on Radeon 780M. The November 18
wave-lane attention test reached 55.26 aggregate output tokens/s at sixteen
requests. All 144 scored responses across the eight- and sixteen-request runs
matched the reference tokens and text. Long contexts, broader models,
asynchronous scheduling and the single-stream target above 50 token/s each
require their own measurements. See the [W4 study](../../docs/performance/2026-11-10-gpu-midsize.md)
and the [attention results](../../docs/performance/2026-11-18-qwen-history-width.md#gfx1103-注意力的-wave-内归约).

The native W4 serving profile enables eight-row weight reuse when a matrix
call contains 8 or 16 activation rows. Qualified shapes include the FFN and
attention projections exercised by Qwen2.5-1.5B and 7B. Dispatch uses matrix
dimensions, so an incoming request can take different kernels as its batch
size changes. See the [qualified shapes and matched serving results](../../docs/performance/2026-11-18-gpu-rows8.md#两种解码宽度上的投影复用).
