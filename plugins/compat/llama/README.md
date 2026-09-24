# MetaFlux ggml backend

The module in this directory gives an unmodified `llama.cpp` a direct entry to
the repository's GPU execution. The client resolves its ggml backends from shared
objects at startup, so this module is loaded from the client's own backend path:
no CUDA library takes part and no client symbol is interposed, which is what
makes the path direct rather than a compatibility shim.

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command bash \
  -c "bash plugins/compat/llama/build.sh"
GGML_BACKEND_PATH=$PWD/tmp/build/llama-backend/plugins/compat/llama/libggml-metaflux.so \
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
[`toolchains/llama-cpp-client-1.json`](../../../toolchains/llama-cpp-client-1.json),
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

## Scope

The remaining operator families — the matmul that carries the model's weights,
and the rotation, gated-linear-unit and attention families — arrive along this
same route, each verified before it is claimed; the dispatch the diagnostic
interposition harness prototypes under `benchmark/llama.cpp/` moves here, and
that harness retires once this route carries the verified token stream.

Operator execution arrives along this route family by family, each verified
against the reference arithmetic before it is claimed: the dispatch the
diagnostic interposition harness prototypes under `benchmark/llama.cpp/` moves
here, and the harness retires once the direct route carries the verified token
stream. The device reaches a buffer through the bridge's host-range registration
(`mf_kfd_bridge_register_host_range`), which is what lets a kernel read a client
tensor without copying it; binding that to this buffer type is the next step.
