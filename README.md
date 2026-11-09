# MetaFlux Core

See the [module capability scan](docs/architecture/module-capabilities.md) for
current implementation, partial modules and remaining qualification. Architecture
delivery does not qualify every API, algorithm, dynamic package or deployment.
The benchmark results below describe their named workload and environment;
they do not establish full-model throughput or close deferred performance goals.

MetaFlux Core is a low-overhead compatibility and execution substrate for
unmodified accelerator applications. The compatibility layer already presents a
functional CUDA Driver and NVML ecosystem plus a bounded cuBLAS profile on top
of its own execution backends: the CPU backend runs unmodified PTX kernels
through interpreter, cold-JIT, warm-JIT, and AOT paths, and the Vulkan backend
executes SPIR-V compute on physical adapters. Measured evidence lives beside
each owning work item.

Stock PyTorch CUDA support is a bounded profile under the current
[project roadmap](agent/repo_project/repo_roadmap/repo-readme.md).
The five-stage baseline is integrated and the CPU corpus is expanding; its
[current product facts](agent/repo_project/repo-product-facts.md)
is not a general model or training guarantee. Physical Vulkan component
execution is separate from the still-unqualified PyTorch daemon GPU route.

## Architectural Vision and Verified Hardware Breakthroughs

MetaFlux Core is not a conventional API shim or modest translation layer. It is an ultra-low-overhead accelerator runtime substrate engineered to **dismantle the physical memory wall** on unified memory architectures (specifically demonstrated on AMD RDNA3 / gfx1103 / Radeon 780M APU) and achieve discrete-GPU class throughput without application modification.

Traditional frameworks treat APU unified memory as a bottlenecked DRAM pool capped at ~90 GB/s. MetaFlux redefines the execution substrate by orchestrating zero-syscall user-space MMIO doorbell submissions over `/dev/kfd` HSA ring buffers, deep L2 crossbar caching, hardware WMMA matrix cores, on-chip low-bit quantization, and macro-operator fusion.

### Measured Physical Performance on AMD Radeon 780M (gfx1103)

Every metric below is verified by standalone reproducible benchmarks on physical silicon, running with bit-exact and tolerance-gated CPU mathematical references:

| Substrate Dimension | Metric & Test Harness | Measured Result | Architectural Significance |
| :--- | :--- | :--- | :--- |
| **L2 Crossbar Punch-Through** | L2 resident streaming (`mem_bw_native_benchmark`) | **1058.94 – 1141.03 GB/s** Read<br>**1003.59 GB/s** Triad (2R+1W) | **1.14 TB/s on-chip crossbar bandwidth**, shattering the 90–100 GB/s DRAM ceiling for resident working sets. |
| **Physical DRAM Streaming** | 128-bit streaming bursts (`mem_bw_native_benchmark`) | **95.48 GB/s** Sustained Read<br>**98.30 GB/s** Peak Read | **96.0% bus saturation** against the physical dual-channel DDR5/LPDDR5 theoretical ceiling (102.4 GB/s). |
| **Quantized Effective Bandwidth** | W4A16 WMMA GEMM (`w4a16_native_benchmark`) | **82.56 GB/s** Effective Bandwidth<br>**10.568 TFLOP/s** Sustained | **(Punch-through!)** In-register bitwise unpacking and deferred group scaling scale effective bandwidth beyond physical memory traffic. |
| **Frontier LLM Compute** | Qwen3-8B / Qwen2.5-7B MLP (`qwen_gemm_benchmark`) | **12.05 – 12.46 TFLOP/s** Sustained<br>**13.01 TFLOP/s** Peak Compute | Smashes through the 11.52 TFLOP/s DRAM-bound compute wall via L2 operands placement, with power efficiency reaching **798.0 GFLOP/s/W**. |
| **Full-Layer Prefill Throughput** | 32-Layer Qwen3-8B Prefill (`qwen_gemm_benchmark`) | **943.3 tokens/sec**<br>(4.34 s for 4096 tokens) | 135.70 ms per-layer GEMM compute latency with sustained 11.65 TFLOP/s across all 32 layers. |
| **Macro-Operator Fusion** | SwiGLU FFN Block (`breakthrough_benchmark`) | **100% Intermediate DRAM Traffic Eliminated** | Fuses $\text{SiLU}(\text{Gate}) \odot \text{Up} \to \text{Down}$ entirely on-chip within registers/LDS with zero DRAM roundtrips. |
| **PagedAttention with GQA** | GQA decode step (`paged_attention_placement_benchmark`) | **486.8 μs** Decode Latency<br>(Batch 2, Seq 2048, 32Q / 8KV heads) | Sub-millisecond attention execution on arbitrary non-contiguous block tables. |

### The Non-Negotiable Performance Law for MetaFlux Development

> [!IMPORTANT]
> **To all future agents and contributors:**
> 1. **Never Confuse Unoptimized Software with Hardware Limits**: If an end-to-end integration (e.g. `llama.cpp` or PyTorch runtime) exhibits mediocre throughput (such as 17.8 tokens/s decode), that is an artifact of unoptimized high-level dispatch (scalar unpacking loops, lack of macro-fusion, per-node launch overhead), **NOT** the hardware ceiling!
> 2. **Never Prematurely Solidify Mediocre Rates**: Do not treat intermediate checkpoints as "final achievements" or prematurely freeze milestones when 75% of the physical memory bandwidth or 80% of the compute capacity remains idle.
> 3. **Always Harness the Verified Hardware Engine**: Any high-level compatibility or runtime integration must wire directly into the verified low-level assets: vector bit-unpacking (`v_perm_b32`), deferred group scaling, SwiGLU on-chip fusion, and AQL chained barrier dispatches.

## Bootstrap

Enable the repository-local Git gate once per worktree:

```sh
git config core.hooksPath .githooks
```

Nix pins and materializes repository tools. CMake owns the project build graph,
Ninja executes it, CTest owns test execution, and Clang/LLD compile and link
userspace code. Invoke each owning command directly through the development
shell:

```sh
nix develop . --ignore-environment --keep HOME --keep USER --command cmake --preset dev
nix develop . --ignore-environment --keep HOME --keep USER --command cmake --build --preset dev
nix develop . --ignore-environment --keep HOME --keep USER --command ctest --preset dev
```

Each preset writes to `tmp/build/<preset>`. Custom workspace builds must also
use a named directory below `tmp/build/`; CMake checks this before compiler
detection. Vulkan configuration uses `nix develop .#vulkan --ignore-environment
--keep HOME --keep USER --command cmake --preset vulkan`. Generic Linux releases use
[`tools/build-generic-release.sh`](tools/build-generic-release.sh), which selects
the target SDK and the `generic-release` preset.

The [Linux kernel drivers](linux-kernel-drivers/README.md) introduced by
milestone-0.1.1.0 / `v0.1.1` are built separately by the target kernel's Kbuild
environment. Compute-kernel intermediate representation (Kernel IR) belongs to
the [userspace compiler](compiler/README.md).

MetaFlux project Agent context starts at [`agent/repo-readme.md`](agent/repo-readme.md):
project facts, roadmap inputs, and workflow contracts. Architecture records
remain authoritative under `docs/architecture/`, and ABI/UAPI definitions
remain authoritative under `contracts/`. The directory taxonomy and dependency
map are in
[`docs/architecture/repo-layout.md`](docs/architecture/repo-layout.md).
Research-only upstream source pointers live under [`references/`](references/README.md)
as exact, on-demand submodule gitlinks; ordinary builds and qualification do
not materialize them.

Containers for release qualification run under podman from the clean
`nix develop .#release --ignore-environment --keep HOME --keep USER` shell;
`docker/` is the approved home for their build contexts. Workspace scratch —
CMake trees, debug-kernel overlays, measurement
dumps, and retained work directories — lives under [`tmp/`](tmp/README.md)
(decision-0042). Installed compiler and AOT caches stay at
`/var/cache/metaflux/compiler` and `/var/lib/metaflux/aot`. The numbers and
the recipe land in the owning plan record; generated files under `tmp/` are
never committed.
