# MetaFlux llama.cpp / ggml backend

## Current route and scope

The route is ggml adapter -> runtime/targets/amd -> compute dispatch ->
runtime/execution -> execution/amd/kfd. The adapter translates tensors/shapes;
compute owns packing, math and native kernels. supports_op gates matmul, RMSNorm,
add/mul, GLU, RoPE, attention and metadata nodes by their actual type/shape rules.
W4/W8 packing and dispatch are selected by compute; current support is broader
than the historical eight-bit checkpoint below.

This is a pinned-client, bounded graph path, not arbitrary model/operator coverage.
Historical measurements below describe their revisions and configurations, not
current-head performance acceptance. Deferred serving/bandwidth goals and failed
evidence remain retained. See the [capability scan](../../docs/architecture/module-capabilities.md).

## Historical direct-route bring-up measurements

The module in this directory gives an unmodified `llama.cpp` a direct entry to
the repository's GPU execution. The client resolves its ggml backends from shared
objects at startup, so this module is loaded from the client's own backend path:
no CUDA library takes part and no client symbol is interposed, which is what
makes the path direct rather than a compatibility shim.

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command bash \
  -c "bash adapters/ggml/build.sh"
GGML_BACKEND_PATH=$PWD/tmp/build/llama_cpp-backend/adapters/ggml/libggml-metaflux.so \
  llama-cli --list-devices
```

Measured on this host with the installed client (llama.cpp build 10964):

```text
Available devices:
  BLAS: BLAS (0 MiB, 0 MiB free)
  MetaFlux0: MetaFlux direct KFD execution on gfx1103 (25586 MiB, 25586 MiB free)
```

Neither the module nor the client links a CUDA library (`ldd` finds none in
either), and the client still reproduces "The capital of France is Paris." with
the module loaded, so registering it does not disturb a normal run.

## The client revision is pinned

The client compares a module's backend `api_version` with its own compile-time
constant and refuses a module built from a different revision, so the module is
compiled against the headers of the exact client it loads into. That revision,
its licence and the archive hash are named in
[`toolchains/llama-cpp-client-1.json`](../../toolchains/llama-cpp-client-1.json),
and `materialize_client_headers.py` fetches and verifies it. The module resolves
ggml's ABI from the client's own `libggml-base.so` rather than carrying a second
copy of it.

## What it executes

The module brings the repository's KFD bridge up inside the process that loads
it (nothing here is CUDA; the bridge talks to `/dev/kfd` directly), embeds the
tracked kernel code object, and claims exactly the operators it can dispatch:

- **RMSNorm** over contiguous F32 rows, through the repository's `rmsnorm_f32`.
- **Elementwise add and multiply** over three identically shaped contiguous F32
  tensors, through `elementwise_add_f32` and `elementwise_mul_f32`. A node whose
  operands overlap with an offset is refused rather than dispatched.

Tensors live in the bridge's arena, which the device can address, so a kernel
reads a client tensor without a copy. `supports_op` accepts what the dispatch
executes and nothing else, so the client only routes nodes this backend can
actually run; a node that arrives anyway makes the graph report failure instead
of leaving the tensor stale.

`tests/backend_parity.c` is the verification vehicle: `build.sh` compiles it and
runs it after the module, and it loads the module the way the client does
(dlopen, then `ggml_backend_init`), takes the registered device, allocates
tensors in this backend's buffer type and computes a norm → multiply → add graph
through the client's own ggml API. It compares against the same arithmetic
written out independently, and reports both bounds, because a value that lands
near zero through cancellation says nothing about the reduction:

```text
backend_parity: 2048 elements, worst absolute 4.768e-07 (want 2.63429 got 2.63429)
backend_parity: row 0 scale device 2.4739325 host 2.47393274 (relative 9.64e-08)
backend_parity: PASS
```

## The model's weights

A client hands this backend the model's weights by allocating them in its buffer
type and writing them there, so the packing happens where the data arrives: a
weight is dequantized with the client's own row dequantizer
(`dequantize_row_q4_K` and friends, resolved from the client this module is
loaded into), requantized to the layout the repository's kernels read (one scale
per 128-value group followed by one byte per value) and kept in the device arena.
The matmul then runs against those buffers: `gemm_wmma_w8a16` for a batched
graph and `gemv_w8a16_split_k` with `split_k_reduce` for a narrow one.

Two things the client's shape forces, and both are measured rather than assumed:

- The scheduler asks a backend whether it supports a node **before** it allocates
  the graph's tensors, so a weight it is about to place still has no data. The
  packability check therefore reads shape and type only, and the packing happens
  on first dispatch.
- A client that writes weights straight into a host buffer never calls that
  buffer's `set_tensor`, so packing cannot depend on that hook.

`adapters/ggml/` therefore carries the token stream of an unmodified
client with the model's projections on the device. Measured with Qwen2.5-7B
Q4_K_M and the client's `--device MetaFlux0 -ngl N`:

| layers | weights packed | prefill | decode | device seconds | pack seconds | prompt | generation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 8 | 4 | 68 | 0.13 | 3.2 | 1.6 | 6.6 |
| 4 | 22 | 18 | 180 | 0.23 | 5.0 | 1.7 | 6.7 |
| 8 | 50 | 46 | 404 | 0.47 | 8.1 | 2.3 | 5.8 |

Every configuration reproduces "The capital of France is Paris." through the
direct route, and the packing is a one-off cost of about one second per layer at
load time. **The prompt rate is the honest problem here**: it is far below what
the diagnostic harness measures (33.9 tokens/s), and the counts say the device is
not the reason - 46 prefill dispatches cost 0.47 s in total. The cost is the split
itself: the attention, rotation and gated-linear-unit nodes of an offloaded layer
still ran on the CPU at that checkpoint, so llama.cpp copied state across the
backend boundary several times per layer. The subsequent checkpoint below
added those families; these numbers describe the earlier partial-offload run.

## The whole layer, not part of it

The rotation, gated-linear-unit and attention families dispatch here too, along
with the metadata nodes a client's scheduler places on whichever backend holds
their source (reshape, view, permute, transpose - they move no data). With those,
an offloaded layer has no node left on the CPU, so the client stops copying state
across a backend boundary inside every layer.

Measured with the unmodified client at full offload, `--device MetaFlux0 -ngl 28`
on Qwen2.5-7B Q4_K_M with `-t 8`: 190 weights packed, 186 prefill and 1524 decode
dispatches, 2.5 s of device time, 24 s of one-off packing at load, "The capital of
France is Paris." reproduced, **17.2 tokens/s prompt processing and 6.7 tokens/s
generation**. Generation matches what the diagnostic harness measured (6.9) and
prompt processing is above the pure-CPU baseline (13.8). What is left against the
harness's 33.9 is weight traffic and kernel selection, not the graph: this route
keeps weights in the eight-bit kernel layout, twice the four-bit traffic the
harness packed, and a small-batch prompt takes the per-row GEMV path rather than
the tiled one.

The diagnostic interposition harness that prototyped this route is gone:
`benchmark/llama.cpp/` is removed, because the route it existed to prototype is
now the product path.

The current adapter delegates math through the C17 runtime host to compute.
The interposition prototype is retired. Host-range registration and allocation
ownership belong to the execution bridge. Additional operations and performance
claims require their own numerical and application acceptance beyond these
historical measurements.
