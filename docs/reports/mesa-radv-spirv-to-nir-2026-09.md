# Mesa upstream report package: RADV radv_shader_spirv_to_nir heap-state
# dependent segfault (work-item-0.2.0.5 unblock evidence)
#
# This file is the ready-to-file upstream bug report. File it at
# https://gitlab.freedesktop.org/mesa/mesa/-/issues (needs a GitLab account;
# attach the reproducer source below and the precompiled module if the
# form allows it).

## Title

RADV: vkCreateComputePipelines segfaults in radv_shader_spirv_to_nir for a
valid spirv-val-clean compute module, dependent on process heap state rather
than module content

## Environment

- Mesa 26.1.8 (nixos-26.05 pin) and Mesa 26.2.2 (nixpkgs-unstable):
  both reproduce identically
- Kernel 6.18.42 (CachyOS), amdgpu
- GPU: AMD Radeon 780M (RADV PHOENIX, gfx1103), Vulkan 1.4.354

## Summary

A 518-word GLSL450/SPIR-V 1.0 compute module (loops, Int64 capability,
produced by the LLVM MLIR SPIR-V serializer 22) segfaults inside
radv_shader_spirv_to_nir during vkCreateComputePipelines with the following
deterministic-by-binary behavior:

1. Handing RADV the byte-identical module from a different heap buffer or
   process state creates the pipeline, dispatches, and verifies correct
   results on device (64x64x64 GEMM against a host-double reference).
2. Changing only the calling binary's argument parsing (a few stack/heap
   slots) flips the file-loaded path from passing to crashing at the same
   call.
3. The module passes spirv-val and its bytes are stable across lowerings
   (md5 identical); the crash therefore tracks process memory state, not
   SPIR-V content.

The "loop-containing SPIR-V" attribution in our earlier internal notes is
wrong: hand-written GLSL kernels with the same loop structures and OpLoopMerge
compile and run fine on the same driver (a cooperative-matrix GEMM with
k-loops measures 4.5+ TFLOP/s).

## Reproducer

Source: the probe program below (tmp/probe/mlir_dump_probe.cpp in our
repository). Build it against libmetaflux_compiler_vulkan/libmetaflux_execution_vulkan
plus the MLIR/LLVM 22 archives, or against any MLIR build; the essential
part is `loop_gemm_ir()` (a k-looped GEMM Kernel IR) fed to the general
lowering. `--pipeline` lowers in-process and creates the pipeline (crashes);
`--spv /tmp/crash_module.spv --pipeline` loads the identical bytes from
disk (passes or crashes depending on binary layout); `--run` adds dispatch
and host verification.

Observed matrix on Mesa 26.1.8, single process, repeated runs:

| path | result |
| --- | --- |
| lower in-process, create pipeline | SIGSEGV in radv_shader_spirv_to_nir (5/5) |
| same bytes from file, fresh process | pipeline created, dispatch verified (3/3) |
| lower in-process, copy words to a fresh vector, create | passed (was layout-luck; a later harness build regressed) |
| file-loaded path after a binary rebuild | SIGSEGV at the same call |

gdb: `#0 radv_shader_spirv_to_nir` <- radv_compile_cs <-
radv_compute_pipeline_compile <- radv_compute_pipeline_create <-
radv_CreateComputePipelines.

## What we ruled out

- Module content: md5-identical words both crash and pass.
- SPIR-V validity: spirv-val clean; independent of i64 addressing (all-i32
  addressing crashes identically).
- MLIR process state alone: running the full MLIR lowering and then creating
  a pipeline from a file-loaded module passes (3/3).
- Mesa version: 26.2.2 reproduces the in-process crash identically while
  the driver remains otherwise functional.

The crash is a heap-state-dependent memory bug inside
radv_shader_spirv_to_nir (or its NIR cache interaction). It breaks any
embedding that lowers SPIR-V with an in-process compiler before creating
Vulkan pipelines (our Kernel IR -> MLIR -> SPIR-V Vulkan backend).

## Request

Debug guidance or a fix for the state-dependence; happy to test patches.
The reproducer source and the exact crashing module (518 words) are
available; the dump step is one flag.
