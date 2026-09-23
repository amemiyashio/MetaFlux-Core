# llama.cpp Diagnostic Interposition Harness

Status: **diagnostic test vehicle, not a product surface.** The supported product
path is the CUDA compatibility layer (`plugins/compat/cuda/`) driving the native
AMDGPU RDNA3 KFD substrate; this directory exists only to exercise stock
`llama.cpp` binaries against that substrate while the native route is completed.

## Contents

| File | Purpose |
| --- | --- |
| `metaflux_accel.c` | Interposition of `ggml_compute_forward_mul_mat`: dequantizes GGML weights once into an FP16 cache and dispatches 2D linear projections to the MetaFlux KFD engine. |
| `build_accel.sh` | Builds `libmetaflux_accel.so` against the host llama.cpp ABI. |
| `start_server.sh` | Starts stock `llama-server` with `LD_PRELOAD` of the built library. |
| `run_cli.sh` | One-shot `llama-cli` prompt runner with the same preload. |

## Current routing

- Prefill (`M >= 16`): dispatched to `gemm_wmma_pingpong.hsaco` on the Radeon 780M
  through the KFD-MMIO engine at `tmp/libmetaflux_qwen_engine.so`.
- Decode (`M < 16`): currently bypassed to the Zen4 CPU backend and is the
  primary unsolved performance gap. The target mainline replaces this with a
  GPU decode GEMV path so no CPU compute remains in the execution chain.

## Invocation

```sh
benchmark/llama.cpp/build_accel.sh
PORT=8080 benchmark/llama.cpp/start_server.sh [model.gguf]
```

The build writes `libmetaflux_accel.so` beside the sources; it is intentionally
untracked (see `.gitignore`).
