# MetaFlux Operator Acceleration Subsystem

The `operators/` subsystem owns multi-device high-performance compute operator implementations,
macro-kernel pipelines, and mathematical tiling schedulers.

## Architectural Position

In the MetaFlux hierarchy, `operators/` sits between the high-level compiler (`compiler/` / MLIR)
and the bare-metal hardware drivers (`plugins/backend/`):

1. **Application & Compat Layers**: PyTorch / cuBLAS intercept standard math calls and unknown kernels.
2. **MLIR Universal Compiler (`compiler/`)**: Provides high-level generality, whole-graph analysis,
   dialect transformations, and dynamic code generation.
3. **Operator Acceleration Layer (`operators/`)**: Provides bare-metal compute acceleration,
   tiling geometry (Balanced Stripe Partitioning), and hardware micro-primitives.
4. **Hardware Driver Substrate (`plugins/backend/`)**: Provides pure userspace IOCTLs, AQL queues,
   and doorbells without mathematical operator logic.

## Directory Structure

- `core/`: Device-agnostic operator registry, tiling planner, and pipeline state machines.
- `hal/`: Hardware micro-primitives traits (MMA, Vectorized Copy, Wave-Shuffle/Reduce).
- `targets/`: Hardware-specialized target implementations (e.g., `amd_rdna3/` for gfx1103 WMMA).
