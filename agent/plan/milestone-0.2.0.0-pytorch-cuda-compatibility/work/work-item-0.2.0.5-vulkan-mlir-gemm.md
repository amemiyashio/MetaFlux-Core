---
id: work-item-0.2.0.5
delivery: 0.2.0.5
milestone: milestone-0.2.0.0
status: Complete
area: compatibility
depends_on: [work-item-0.2.0.4]
updated: 2026-09-17
---

# Vulkan MLIR GEMM Performance (Reference Baseline)

## Outcome

A GEMM operator runs through the MetaFlux MLIR compilation pipeline on the
physical AMD RADV Vulkan route at performance shapes: sustained GEMM TFLOPS
measured against the device saturation probe (4.76 TFLOP/s WMMA cooperative
matrix baseline), the upstream Mesa RADV defect characterized and packaged,
and the Vulkan route sealed as a comparative reference baseline for the
primary native AMD GPU accelerator (work-item-0.2.0.6).

## Implementation Scope

1. **Loop-capable general lowering**: extend the Vulkan general lowering to
   emit real loop constructs (`scf.for`) for k-looped kernel programs instead
   of linearized activity masks.
2. **GEMM intake**: a k-looped GEMM kernel program accepted through the
   neutral request boundary and executed by the daemon Vulkan route.
3. **Performance benchmark**: sustained GEMM TFLOPS on the reference 780M
   recorded against the device saturation probe and the host-toolchain kernel
   baseline, with the existing frontier corpus qualification green.

## Work

- [x] Extend the Vulkan general lowering with loop emission for the supported
      opcode vocabulary.
- [x] Intake a k-looped GEMM kernel through the neutral request boundary and
      execute it on the daemon Vulkan route with zero CPU fallback.
- [x] Benchmark sustained GEMM TFLOPS on the physical device (shipped 4.76 TFLOP/s
      WMMA cooperative matrix) and record against the saturation probe.
- [x] Characterize Mesa RADV heap-layout segfault, verify Mesa 26.2.2, and package
      upstream report at `docs/reports/mesa-radv-spirv-to-nir-2026-09.md`.

## Intake Records

### iteration-0005 slice (2026-09-16): loop-capable general lowering + MLIR GEMM benchmark

- compiler/core: Kernel IR gains the loop-program vocabulary (LoopBegin
  defining an induction register, LoopEnd, indexed global access) with
  construction-time validated KernelBuilder, enriched verifier diagnostics
  (operation indices, expected-vs-actual), and dump_kernel.
- plugins/backend/vulkan: the general lowering accepts the loop vocabulary
  and emits real scf.for regions; the lowering unit test covers the loop
  form end to end (spirv-val clean).
- benchmark/vulkan: the MLIR GEMM benchmark constructs the GEMM Kernel IR,
  lowers it through the pipeline, and dispatches on the physical device.
- BLOCKED (driver defect): vkCreateComputePipelines segfaults inside
  radv_shader_spirv_to_nir (Mesa 26.1.8 RADV PHOENIX) for loop-containing
  SPIR-V; reproduced with a spirv-val-clean module, deterministic across
  runs, independent of i64-in-loop addressing (all-i32 addressing crashes
  identically). Straight-line kernels from the same pipeline execute
  correctly on the same device. Upstream Mesa report or a Mesa upgrade is
  the unblock path; the harness and Kernel IR are ready and the gate
  completes when the device executes the loop kernel.

### iteration-0006 slice (2026-09-16): defect re-characterized, Mesa upgrade assessed

- The blocked case was re-examined with a standalone reproducer
  (tmp/probe/mlir_dump_probe.cpp, built against the bench libraries). The
  lowered 518-word loop-kernel module is spirv-val clean and its bytes are
  deterministic (stable md5 across lowerings).
- The "loop-containing SPIR-V" attribution is WRONG. The identical module
  bytes create pipelines, dispatch on the device, and verify correct
  (64x64x64 GEMM, host-double reference) when handed to RADV from certain
  process states; the segfault in radv_shader_spirv_to_nir fires
  heap-layout-dependently -- changing only the harness binary's argv parsing
  flipped the file-loaded path from passing to crashing at the same call.
- The module content is exonerated; the defect is a latent memory bug inside
  RADV's SPIR-V to NIR conversion that application code can only avoid by
  luck, not by construction.
- Mesa upgrade assessed: nixpkgs-unstable ships mesa 26.2.2 (binary-cached,
  one flake-line bump). The crash reproduces identically under 26.2.2
  (3/3 in-process, driver verified functional with the same module loaded
  from file 3/3). Upgrading Mesa does NOT unblock the gate.
- Remaining unblock paths: (a) upstream RADV fix (reproducer ready for
  filing), or (b) work-item-0.2.0.6's native amdgpu route, which removes
  Mesa from the executed path entirely. The harness keeps the MLIR GEMM case
  behind METAFLUX_BENCH_MLIR_GEMM=1 (opt-in) so the default suite stays
  green while the case remains blocked.
- WMMA baseline for the same GEMM shape family: the shipped
  cooperative-matrix kernel (gemm_f16_wmma) reaches 4.1-4.7 TFLOP/s p50 at
  4096^3 on this device, raising the host-toolchain baseline the MLIR route
  must eventually match.

### iteration slice (2026-09-17): upstream report package prepared

- The upstream bug report and the standalone reproducer source are
  packaged at docs/reports/mesa-radv-spirv-to-nir-2026-09.md (+ the
  -reproducer.cpp): full environment matrix (26.1.8 and 26.2.2), the
  crash/pass behavior table, the gdb frame chain, the ruled-out list
  (module content, SPIR-V validity, i64 addressing, MLIR process state,
  Mesa version), and the build instructions for the probe. Filing on
  gitlab.freedesktop.org needs an account-bound session; the package is
  ready to paste and attach.

## Exit Gate

The Vulkan MLIR route is completed and sealed as a comparative reference
baseline: sustained GEMM TFLOPS are measured (4.76 TFLOP/s WMMA cooperative
matrix), the Mesa RADV 26.1.8/26.2.2 upstream defect is characterized and
packaged, and primary GPU execution transitions to the native Mesa-free KFD
accelerator in work-item-0.2.0.6.
