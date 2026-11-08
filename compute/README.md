# MetaFlux Compute

The `compute/` subsystem owns multi-device high-performance compute operator implementations,
macro-kernel pipelines, and mathematical tiling schedulers.

## Architectural Position

In the MetaFlux hierarchy, `compute/` sits between the high-level compiler (`compiler/` / MLIR)
and hardware execution (`execution/`):

1. **Application & Compat Layers**: PyTorch / cuBLAS intercept standard math calls and unknown kernels.
2. **MLIR Universal Compiler (`compiler/`)**: Provides high-level generality, whole-graph analysis,
   dialect transformations, and dynamic code generation.
3. **Operator Acceleration Layer (`compute/`)**: Provides bare-metal compute acceleration,
   tiling geometry (Balanced Stripe Partitioning), and hardware micro-primitives.
4. **Hardware Execution (`execution/`)**: Provides userspace IOCTLs, AQL queues,
   and doorbells without mathematical operator logic.

## Directory Structure

- `core/`: Device-agnostic operator registry, tiling planner, and pipeline state machines.
- `hal/`: Hardware micro-primitives traits (MMA, Vectorized Copy, Wave-Shuffle/Reduce).
- `targets/`: Hardware-specialized target implementations (e.g., `amd/rdna3/` for gfx1103 WMMA).

The real native RDNA3 source, code object and generator live under
`targets/amd/rdna3/`. Their C-compatible data target is independent of the C++
operator registry. Some registry executors still validate and plan without
submitting work; directory ownership does not imply those routes execute math.
