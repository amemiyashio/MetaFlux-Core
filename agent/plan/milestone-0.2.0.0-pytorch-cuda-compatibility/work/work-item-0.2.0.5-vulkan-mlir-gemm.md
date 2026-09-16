---
id: work-item-0.2.0.5
delivery: 0.2.0.5
milestone: milestone-0.2.0.0
status: Active
area: compatibility
depends_on: [work-item-0.2.0.4]
updated: 2026-09-16
---

# Vulkan MLIR GEMM Performance

## Outcome

A GEMM operator runs through the MetaFlux MLIR compilation pipeline (Kernel IR
through the Vulkan general lowering to SPIR-V) on the physical AMD RADV Vulkan
route at performance shapes, with sustained operator TFLOPS measured against
the device saturation probe, so operator performance work executes through the
MetaFlux compilation stack rather than host GLSL toolchains.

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

- [ ] Extend the Vulkan general lowering with loop emission for the supported
      opcode vocabulary.
- [ ] Intake a k-looped GEMM kernel through the neutral request boundary and
      execute it on the daemon Vulkan route with zero CPU fallback.
- [ ] Benchmark sustained GEMM TFLOPS on the physical device and record the
      result against the saturation probe and host-toolchain baseline.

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

## Exit Gate

The MLIR-pipeline GEMM operator executes on the physical AMD RADV Vulkan
backend with zero CPU fallback and bit-exact correctness evidence, and its
sustained TFLOPS are measured, recorded against the device saturation probe,
with the frontier corpus qualification fully green.
