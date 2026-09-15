# MetaFlux-Core Benchmark Suite Architecture & Execution Plan

## 1. Context & Motivation

`tests/performance/` historically contained milestone-era performance smoke tests
(e.g., ring submit-latency, CUDA managed-copy throughput, FMA kernel throughput).
These harnesses were designed primarily as coarse pass/fail gates during milestone
qualification.

The first-class `benchmark/` directory establishes dedicated, reproducible micro-benchmarks
that:
1. Are decoupled from functional pass/fail regression gates (`tests/`).
2. Measure **latency, throughput, and memory overhead** across all primary architectural layers:
   - **Fastpath**: ring submission latency and argument block encoding throughput.
   - **Compiler**: PTX parsing throughput, Kernel IR emission latency, and MLIR/LLVM JIT compilation latency.
   - **CPU Backend**: dispatch latency, elementwise throughput, and LayerNorm/RMSNorm throughput across all four execution modes (`interpreter`, `cold-jit`, `warm-jit`, `aot`).
   - **Compatibility**: end-to-end PyTorch CUDA client latency and provider startup overhead.
3. Emit structured, machine-readable metrics (`METAFLUX_SAMPLE`, `METAFLUX_METRIC_SUMMARY`, JSON/CSV)
   for automated regression detection and cross-epoch performance tracking.

---

## 2. Directory Layout & Layer Ownership

```
benchmark/
├── CMakeLists.txt              # add_subdirectory entry; gated by METAFLUX_BUILD_BENCHMARKS=ON
├── README.md                   # Usage guide, methodology, and result schemas
├── common/
│   ├── bench.h                 # C/C++ measurement header (CLOCK_MONOTONIC_RAW, quantiles, formatters)
│   └── bench_runner.py         # Per-harness execution, JSON/CSV export, and baseline comparison
├── fastpath/
│   ├── CMakeLists.txt
│   ├── ring_submit_latency.c   # Ring submit latency without host-daemon round-trip overhead
│   └── argument_encode_throughput.c # Argument block encode and validation throughput
├── compiler/
│   ├── CMakeLists.txt
│   ├── ptx_parse_throughput.cpp     # PTX text parsing throughput (MB/s and instructions/sec)
│   ├── kernel_ir_emit_latency.cpp   # Kernel IR construction and lowering latency
│   └── jit_compile_latency.cpp      # Cold vs warm JIT compilation latency
├── cpu_backend/
│   ├── CMakeLists.txt
│   ├── executor_dispatch_latency.cpp # CTA launch overhead with no-op kernel
│   ├── elementwise_throughput.cpp    # Vectorized add/mul/copy throughput (F32/F64/F16/BF16)
│   └── layernorm_throughput.cpp      # Reduction & normalization throughput (F32/F16/BF16)
├── cuda/
│   ├── CMakeLists.txt
│   ├── cuda_fma_throughput.cpp       # Pure CUDA/PTX FMA compute throughput across 4 modes
│   ├── cuda_memory_benchmark.c       # Direct H2D, D2H, and D2D/Managed copy bandwidth
│   └── cuda_launch_benchmark.c       # cuLaunchKernel submit & complete latency
├── vulkan/
│   └── CMakeLists.txt              # CTest entry for the component-owned physical-device FMA probe (metaflux_vulkan_fma_profile)
├── compatibility/
│   ├── pytorch_operator_latency.py   # E2E PyTorch CUDA client operator latency
│   ├── pytorch_startup_cost.py       # Provider load, driver init, and first-kernel launch cost
│   └── pytorch_llm_operator_benchmark.py # LLM operators (GEMM, SDPA, RMSNorm, SwiGLU, RoPE, Softmax) with TFLOPS/GFLOPS
└── reports/                    # Gitignored output directory for benchmark runs
```

---

## 3. Measurement Contract

Every benchmark harness adheres to the following repository invariants:

| Invariant | Requirement |
| --- | --- |
| **Clock Source** | `CLOCK_MONOTONIC_RAW` via `clock_gettime()`; no wall-clock or `gettimeofday()`. |
| **Warmup Phase** | Configurable warmup iterations (default: 5–20) executed prior to recording samples. |
| **Raw Sample Stream** | Every timed sample is emitted as `METAFLUX_SAMPLE\t<metric>\t<idx>\t<val_ns>\t<unit>`. |
| **Summary Quantiles** | Minimum, p50, p95, p99, Maximum, and Mean computed directly by the harness. |
| **Correctness Gate** | Functional correctness is asserted; timing without correct output is rejected. |
| **Zero Pass/Fail Noise** | Harnesses never fail on timing jitter; regression detection is owned by the analyzer. |

---

## 4. Execution Dimensions

### 4.1 Execution Modes
Benchmarks in `cpu_backend/` independently evaluate all four supported runtime modes:
1. `interpreter`: Direct interpretation of Kernel IR instructions.
2. `cold-jit`: Fresh MLIR compilation on first request (includes compilation cost).
3. `warm-jit`: Execution with pre-compiled in-memory machine code (excludes compilation).
4. `aot`: Execution of pre-compiled disk-persisted shared object artifacts.

### 4.2 Data Types
- Standard single/double precision: `F32`, `F64`
- Half-precision LLM formats: `F16` (IEEE 754), `BF16` (bfloat16)

### 4.3 Physical Device (AMD RADV Vulkan)

`benchmark/vulkan/` reuses the component-owned `metaflux_vulkan_fma_profile` probe and
its glslang-compiled `metaflux-fma.spv` fixture (decision-0041); it adds no new harness
binary. Configure the bench build inside `nix develop .#vulkan` with
`-DMETAFLUX_BUILD_VULKAN_BACKEND=ON -DMETAFLUX_VULKAN_SDK_DIR="$VULKAN_SDK"`, and reach
the physical adapter only through the pinned `vulkan-runtime` RADV ICD
(`VK_DRIVER_FILES`). The suite default is the work-item-0.1.3.6 saturating shape
(8M elements x 8192 FMA rounds, 16 chains): smaller shapes such as 1M x 64 reach only
~2.2 TFLOP/s on the reference AMD Radeon 780M because launch overhead and the iGPU
clock ramp dominate short bursts, while the saturating shape measures p50 ~7.58
TFLOP/s (peak 8.9). Probe rows carry the device name and timestamp period; raw FMA
fixture throughput is not PyTorch operator throughput, and probe results never promote
performance budgets (decision-0040).

---

## 5. Automation & Reporting

- **Local Build**:
  ```bash
  nix develop . --ignore-environment --keep HOME --keep USER --command bash -c \
    'cmake -B tmp/build/bench -S . -G Ninja -DMETAFLUX_BUILD_BENCHMARKS=ON && ninja -C tmp/build/bench'
  ```
- **Unified Benchmark Execution**:
  ```bash
  python3 benchmark/run_all.py --build-dir tmp/build/bench --output-dir tmp/bench_reports
  ```
- **Result Output**:
  - `raw-samples.csv`: Raw sample series for distribution analysis.
  - `summary.json`: Aggregated metrics (min, p50, p95, p99, mean, throughput).
  - Terminal human-readable markdown table.
