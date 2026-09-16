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

## Exit Gate

The MLIR-pipeline GEMM operator executes on the physical AMD RADV Vulkan
backend with zero CPU fallback and bit-exact correctness evidence, and its
sustained TFLOPS are measured, recorded against the device saturation probe,
with the frontier corpus qualification fully green.
