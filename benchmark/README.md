# MetaFlux Performance Benchmarks

This directory contains standalone micro-benchmarks measuring latency, throughput,
and dispatch overhead across MetaFlux boundary layers.

## Boundaries and Ownership

- `tests/` owns correctness qualification and pass/fail assertions.
- `tests/performance/` owns milestone-specific integration evidence harnesses.
- `benchmark/` owns reproducible performance micro-benchmarks. Benchmarks assert
  functional correctness for verification, but make **no timing-threshold assertions**
  that could cause false test failures on varying host hardware.

Outputs are written exclusively under `tmp/bench/` (gitignored).

## Directory Structure

- `common/`: `bench.h` measurement header (extending `tests/performance/benchmark_common.h`),
  `bench_runner.py` result aggregator.
- `fastpath/`: Client ring submit latency and argument block encode throughput.
- `compiler/`: PTX parser throughput, Kernel IR emission latency, JIT compilation latency.
- `cpu_backend/`: Elementwise kernel throughput, LayerNorm/RMSNorm throughput, and executor
  dispatch latency across all four execution modes (interpreter, cold-jit, warm-jit, aot).
- `cuda/`: Pure CUDA Driver API benchmarks: PTX FMA compute throughput, kernel launch
  latency, and H2D/D2H memory bandwidth through the CUDA provider.
- `vulkan/`: Physical-device FMA compute throughput, reusing the component-owned Vulkan
  backend probe harness (`metaflux_vulkan_fma_profile`, CTest
  `metaflux.benchmark.vulkan.fma-throughput`).
- `compatibility/`: End-to-end PyTorch client benchmarks, startup cost, and full LLM operator
  suite (GEMM prefill/decode, SDPA attention, RMSNorm, SwiGLU, RoPE, Softmax) reporting GFLOPS/TFLOPS.

## Running Benchmarks

Configure and build using the dedicated `bench` preset:

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command cmake --preset bench
nix develop . --ignore-environment --keep HOME --keep USER --command cmake --build --preset bench
nix develop . --ignore-environment --keep HOME --keep USER --command ctest --test-dir tmp/build/bench -L benchmark --output-on-failure
```

CTest labels:
- `benchmark`: All benchmark executables.
- `benchmark-fast`: Benchmarks completing in under 30 seconds.
- `benchmark-slow`: Larger matrix or high-iteration benchmarks.

## Physical AMD GPU (Vulkan) Benchmarks

`benchmark/vulkan/` registers the component-owned `metaflux_vulkan_fma_profile` probe
(decision-0041). Configure the bench build inside the pinned Vulkan shell so the SPIR-V
fixture and the probe executable are produced:

```sh
nix develop .#vulkan --ignore-environment --keep HOME --keep USER --command bash -c \
  'cmake -B tmp/build/bench -S . -G Ninja -DMETAFLUX_BUILD_BENCHMARKS=ON \
     -DMETAFLUX_BUILD_VULKAN_BACKEND=ON -DMETAFLUX_VULKAN_SDK_DIR="$VULKAN_SDK" && \
   ninja -C tmp/build/bench metaflux_vulkan_fma_profile'
```

Reach the physical adapter only through the pinned RADV ICD, then run the unified
executor as usual; the Vulkan entry runs without the daemon and is skipped when the
build lacks the probe:

```sh
radv_icd="$(nix build .#vulkan-runtime --no-link --print-out-paths)/share/vulkan/icd.d/radeon_icd.x86_64.json"
VK_DRIVER_FILES="$radv_icd" python3 benchmark/run_all.py --build-dir tmp/build/bench --output-dir tmp/bench_reports
```

Probe FMA numbers are raw device-kernel throughput: they are not PyTorch operator
throughput and assert no performance threshold. The suite default uses the
work-item-0.1.3.6 saturating shape (8M elements x 8192 FMA rounds, 16 chains);
small shapes such as 1M x 64 reach only a fraction of the device peak because
launch overhead and the iGPU clock ramp dominate short bursts. On the reference
AMD Radeon 780M (RADV PHOENIX) the saturating shape measures p50 ~7.58 TFLOP/s
(max 7.65, theoretical peak 8.9), bit-exact against the scalar `fmaf` reference.
