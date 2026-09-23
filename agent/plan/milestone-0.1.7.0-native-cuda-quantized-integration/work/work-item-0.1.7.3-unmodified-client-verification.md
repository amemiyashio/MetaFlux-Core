---
id: work-item-0.1.7.3
delivery: 0.1.7.3
milestone: milestone-0.1.7.0
status: Queued
area: compatibility
depends_on: [work-item-0.1.7.2]
updated: 2026-09-23
---

# Unmodified PyTorch & llama.cpp End-to-End Execution on Physical 780M

## Outcome

Qualify unmodified PyTorch CUDA and llama.cpp (with standard CUDA backend) end-to-end execution
on the physical AMD Radeon 780M APU with zero application modification.

## Implementation Scope

1. **llama.cpp CUDA Qualification**: Run llama.cpp with `GGML_CUDA=ON` linked against MetaFlux `libcuda.so` / `libcublas.so`.
2. **PyTorch Stock Qualification**: Run PyTorch `torch.cuda` operations through the native AMDGPU accelerated path.
3. **Long-Sequence Stress**: Verify continuous token generation without GPU hang or memory leaks.

## Work

- [ ] Verify unmodified llama.cpp inference against Qwen2.5-7B.
- [ ] Verify PyTorch CUDA tensor operations and multi-layer decode.
- [ ] 100% green regression across all compatibility suites.

## Exit Gate

Unmodified applications execute inference through MetaFlux native CUDA compatibility provider with 100% stability.
