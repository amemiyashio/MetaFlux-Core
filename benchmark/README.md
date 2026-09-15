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

- GEMM (`gemm_2048`, `gemm_4096`): register-blocked tiled SGEMM, C = A x B,
  M = N = K, FLOPs = 2*M*N*K. One 128x128 workgroup tile; each of the 256
  threads accumulates an 8x8 register block over 16-wide shared-memory k-tiles
  (`kGemmTile` in `operator_tflops.cpp` must equal the shader's BM/BN).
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
the register-blocked SGEMM measures ~1.7-1.8 TFLOP/s at 2048 and ~2.5-2.6
TFLOP/s at 4096, the single-head flash SDPA ~0.035 TFLOP/s at seq 512 and
~0.041 at seq 1024, RMSNorm ~30 GB/s, and RoPE ~90 GB/s.

### GEMM kernel tuning record (AMD Radeon 780M, RADV PHOENIX)

`shaders/gemm.comp` was retuned from the original naive kernel; every step
below was recompiled and re-measured on the physical device with the same
harness and shapes (p50 over eight device windows).

| Kernel variant | 2048 TFLOP/s | 4096 TFLOP/s |
| --- | --- | --- |
| Original 16x16 tile, scalar loads, 1 output/thread | 0.53-0.59 | 0.55-0.58 |
| 64x64 tile, 4x4/thread, vec4 staging | 1.50 | 1.81 |
| Final: 128x128 tile, 8x8/thread, transposed-B LDS, swizzle | 1.77 | 2.51-2.60 |

Measured contributions and rejections behind the final configuration:

- Register blocking (4x4 -> 8x8 per thread) plus the 128x128 workgroup tile is
  the dominant win: it cuts global traffic per FMA and lifts LDS arithmetic
  intensity (64 accumulator registers per thread, no spills, 112 VGPRs).
- 128-bit `vec4` global loads for A/B staging (the original scalar loads made
  the kernel ~7x slower).
- Staging B transposed with odd LDS row stride (BK+1) plus strided fragment
  columns (tx + j*16) keeps staging stores and fragment reads free of bank
  conflicts; a per-thread-contiguous B mapping measured ~10% slower.
- Workgroup super-tile swizzle (8x8) measured neutral-to-slightly-positive and
  is kept; LDS padding of 1 dword measured the same as 4.
- Rejected by measurement: LDS double buffering (1.97 at 4096; the prefetch
  stores contend with compute reads and the roofline at this tile size is
  DRAM bandwidth, not latency), BK=32 (1.94; 33 KB LDS drops residency to one
  workgroup per CU), 512-thread workgroups (2.18; fewer FMA reuse per LDS
  byte), forced full unroll of the k loop (2.44), and vec4 fragment gathers
  from transposed LDS (1.85).
- Sharing one staged B tile across two sequential 128-row halves (256x128
  effective tile) is not implementable within the register budget: it needs
  both halves' accumulators live (128 registers/thread), so 128x128 with 64
  accumulators stands as the practical tile ceiling.
- At 4096 the kernel sustains ~81 GB/s of A/B traffic, so the remaining gap to
  the 7.6 TFLOP/s FMA-probe peak is dominated by LPDDR bandwidth at this tile
  size; the 2048 p50 additionally absorbs iGPU clock ramp during the ten
  dispatches (window samples fall monotonically across the run).
