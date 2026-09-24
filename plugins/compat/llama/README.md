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

## Scope

Today the module registers the device, reports its properties and provides a
buffer type whose allocations are page-aligned host ranges. It claims no
operator, so the client keeps every node where it is and the run above is the
client's own CPU path.

Operator execution arrives along this route family by family, each verified
against the reference arithmetic before it is claimed: the dispatch the
diagnostic interposition harness prototypes under `benchmark/llama.cpp/` moves
here, and the harness retires once the direct route carries the verified token
stream. The device reaches a buffer through the bridge's host-range registration
(`mf_kfd_bridge_register_host_range`), which is what lets a kernel read a client
tensor without copying it; binding that to this buffer type is the next step.
