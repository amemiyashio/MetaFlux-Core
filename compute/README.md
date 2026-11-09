# MetaFlux Compute

Compute owns mathematical operations, weight packing, tiling, fusion and native
kernel assets. It receives math requests or compiler-proven semantics; execution
owns device resources, opaque code, queues and completion.

## Architectural Position

Applications reach compute through a service Session or the C17 direct host.
Compiler processing is not mandatory for every mathematical call. Runtime
orchestrates capabilities; compute chooses mathematical implementation; execution
submits work and reports completion. General whole-graph compilation is not an
implemented prerequisite for this architecture.

## Directory Structure

- `core/`: Device-agnostic operator registry, tiling planner, and pipeline state machines.
- `hal/`: Hardware micro-primitives traits (MMA, Vectorized Copy, Wave-Shuffle/Reduce).
- `targets/`: Hardware-specialized target implementations (e.g., `amd/rdna3/` for gfx1103 WMMA).

The real native RDNA3 source, code object and generator live under
`targets/amd/rdna3/`. Their C-compatible data target is independent of the C++
operator registry. Some registry executors still validate and plan without
submitting work; directory ownership does not imply those routes execute math.

## Capability boundaries

| Area | Current scope | Remaining boundary |
| --- | --- | --- |
| core / hal | Registry, descriptors, tiling/pipeline and micro-primitive models | Registration or traits do not prove algorithm execution |
| [CPU](targets/cpu/README.md) | Validation and descriptor/context dispatch seams | Context-free executors may return Unsupported |
| [AMD RDNA3](targets/amd/rdna3/README.md) | Native assets, direct/worker routes, bounded W4 descriptor GEMM | Each parameter format has its own supported set |

Some C++ source-string helpers contain algorithm sketches with empty bodies,
distinct from the native bundle. Extend the appropriate dispatch with numerical
and lifecycle coverage before claiming a new operation. See the
[detailed scan](../docs/architecture/module-capabilities.md).
