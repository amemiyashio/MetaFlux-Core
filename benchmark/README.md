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

### LLM-Shape Operator TFLOPS (`metaflux_vulkan_operator_tflops`)

`benchmark/vulkan/operator_tflops.cpp` is one harness over four GLSL compute
kernels in `benchmark/vulkan/shaders/` (`gemm`, `sdpa`, `rmsnorm`, `rope`),
compiled to SPIR-V by the glslangValidator rules in
`benchmark/vulkan/CMakeLists.txt`. Per operator it stages deterministic
pseudo-random inputs, executes ten device dispatches (the first two are
warmup), reports the device timestamp window p50/p95 over the remaining eight,
and verifies the output against a double-precision host reference (relative
tolerance 1e-4) before the measurement is reported. A failed verification or
launch exits non-zero.

- GEMM (`gemm_2048`, `gemm_4096`): classic 16x16 workgroup tiling with
  shared-memory A/B staging, C = A x B, M = N = K, FLOPs = 2*M*N*K.
- SDPA (`sdpa_512`, `sdpa_1024`): single head, head_dim 64, flash-style
  online softmax over streamed key/value tiles, FLOPs = 4*S*S*D.
- RMSNorm (`rmsnorm_2048x4096`): rows 2048, hidden 4096, no affine weight;
  memory-bound, byte traffic rows*hidden*4*2.
- RoPE (`rope_1024x4096`): seq 1024, dim 4096, host-precomputed cos/sin
  tables in device buffers; byte traffic seq*dim*4*3.

Run after configuring the bench build as above:

```sh
radv_icd="$(nix build .#vulkan-runtime --no-link --print-out-paths)/share/vulkan/icd.d/radeon_icd.x86_64.json"
nix develop .#vulkan --ignore-environment --keep HOME --keep USER --command bash -c \
  'VK_DRIVER_FILES="'"$radv_icd"'" ctest --test-dir tmp/build/bench \
     -R metaflux.benchmark.vulkan.operator-tflops --output-on-failure'
```

The same executable runs directly:
`tmp/build/bench/benchmark/vulkan/metaflux_vulkan_operator_tflops
tmp/build/bench/benchmark/vulkan` inside the `.#vulkan` shell with
`VK_DRIVER_FILES` set to the pinned RADV ICD.

These are hardware operator numbers for native Vulkan compute kernels on the
same execution substrate as the MetaFlux Vulkan backend, not PyTorch operator
throughput; the Kernel IR route needs loop-emission support for LLM shapes,
which is separate engineering. On the reference AMD Radeon 780M (RADV PHOENIX)
the classic 16x16-tile SGEMM measures ~0.53-0.55 TFLOP/s (scalar loads make it
fabric/L2-bandwidth bound, well below the 7.6 TFLOP/s FMA-probe peak), the
single-head flash SDPA ~0.035 TFLOP/s at seq 512 and ~0.041 at seq 1024,
RMSNorm ~30 GB/s, and RoPE ~90 GB/s.
