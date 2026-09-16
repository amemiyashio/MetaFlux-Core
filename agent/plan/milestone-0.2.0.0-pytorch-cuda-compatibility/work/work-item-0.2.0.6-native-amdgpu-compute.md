---
id: work-item-0.2.0.6
delivery: 0.2.0.6
milestone: milestone-0.2.0.0
status: Active
area: compatibility
depends_on: [work-item-0.2.0.5]
updated: 2026-09-16
---

# Native AMD GPU Compute Route (No Mesa)

## Outcome

GEMM compute on the reference AMD 780M executes without Mesa in the executed
path: near-term through AMD ROCm/HIP user-mode submission over the amdgpu
kernel driver, measured in sustained TFLOPS against the device saturation
probe; the deep track is hand-rolled PM4 command construction and RDNA3 ISA
assembly inside MetaFlux's own backend, removing every third-party
userspace GPU dependency.

## Implementation Scope

1. **ROCm/HIP submission track**: a HIP GEMM benchmark targeting gfx1103,
   built with the nix-pinned ROCm toolchain, executed through ROCr over the
   amdgpu kernel driver, with host-side verification and device-timestamp
   or event-based sustained TFLOPS measurement.
2. **Hand-rolled submission track (deep)**: direct amdgpu DRM CS ioctls,
   PM4 command construction, and a minimal RDNA3 ISA assembler for bounded
   kernels, removing the ROCm userspace as well.
3. **Route documentation**: the Mesa-free boundary (which components touch
   the GPU and which do not) documented in the work item.

## Work

- [ ] HIP GEMM benchmark (naive and tiled) on gfx1103 with host verification.
- [ ] Sustained TFLOPS measured across shapes (2048/4096/8192) and recorded
      against the saturation probe and the host-toolchain baselines.
- [ ] Prototype the hand-rolled amdgpu CS submission (DRM ioctls, PM4
      dispatch, EOP fence) for one bounded kernel.
- [ ] Document the Mesa-free boundary and the route limitations.

## Exit Gate

GEMM compute on the reference 780M runs through a Mesa-free submission path
with host-verified results, sustained TFLOPS recorded against the device
saturation probe, the Mesa-free boundary documented, and the frontier corpus
qualification fully green.

## Intake Records
