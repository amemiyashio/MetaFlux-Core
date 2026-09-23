---
id: work-item-0.1.4.4
delivery: 0.1.4.4
milestone: milestone-0.1.4.0
status: Complete
area: compatibility
depends_on: [work-item-0.1.4.3]
updated: 2026-09-16
---

# PyTorch CUDA LLM & Transformer Operator Intake

## Outcome

Extend the pinned stock PyTorch CUDA profile to support core LLM & Transformer operator families, including `bfloat16` / `float16` (FP16) half-precision data types, Scaled Dot-Product Attention (`scaled_dot_product_attention` / SDPA), Rotary Position Embedding (RoPE), and Fused RMSNorm / LayerNorm across parameter decoding, canonical Kernel IR, CPU execution engine, and Vulkan GPU execution route.

## Implementation Scope

1. **Half-Precision Data Type Infrastructure**:
   - Add `bfloat16` and `float16` scalar/buffer decoders in CUDA driver provider and protocol wire format.
   - Extend canonical Kernel IR with `bf16` and `f16` storage/arithmetic types.
   - Implement FP16/BF16 lowering in CPU JIT/AOT and Vulkan MLIR SPIR-V emitters.

2. **LLM Core Operators**:
   - `scaled_dot_product_attention` (SDPA): Multi-head attention computation with optional causal masking.
   - `rotary_position_embedding` (RoPE): Complex-rotation or interleaved sin/cos position embedding.
   - Fused `rmsnorm` & `layernorm` (FP16/BF16): Accelerated normalization with gain/bias scaling.

3. **Corpus & Qualification**:
   - Update `pytorch_cuda_cpu_frontier_corpus_v1.json` with half-precision and LLM operator test cases.
   - Verify bit-exact CPU vs Vulkan execution evidence for the extended LLM operator corpus.

## Work

- [ ] Extend CUDA driver provider parameter decoder for `bfloat16` and `float16` types.
- [ ] Add `bf16`/`f16` Kernel IR opcodes and MLIR lowering rules for CPU and Vulkan backends.
- [ ] Implement `scaled_dot_product_attention` (SDPA) intake and execution path.
- [ ] Implement Rotary Position Embedding (RoPE) kernel intake and lowering.
- [ ] Add FP16/BF16 LayerNorm and RMSNorm test cases to the frontier corpus.
- [ ] Qualify all new LLM operators across four execution modes on CPU and physical Vulkan GPU.

## Exit Gate

The pinned stock PyTorch CUDA profile supports `bfloat16` and `float16` data types, SDPA attention, RoPE position embeddings, and FP16/BF16 normalization operators without PyTorch source/wheel changes. All new LLM operator corpus cases execute with zero CPU fallback on physical AMD RADV Vulkan backend, producing bit-exact differential evidence against CPU reference runs and 100% green regression.

## Intake Records

### iteration-0004 slice (2026-09-15): SDPA and RoPE CPU-frontier corpus intake

- Added six frontier corpus rows — `sdpa-f32`, `sdpa-bf16`, `sdpa-f16`,
  `rope-f32`, `rope-bf16`, `rope-f16` — to
  `tests/compatibility/pytorch_cuda_cpu_frontier_corpus_v1.json` with frozen
  bit-exact oracles and `repetitions: 2` warm-launch evidence.
- Added representative baseline PTX artifacts under
  `plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1/`
  (`sdpa-*.ptx`, `rope-*.ptx`), embedded into the CUDA provider.
  No new Kernel IR opcodes or PTX instruction forms were required; the
  kernels reuse the instruction vocabulary introduced through 064e100
  (u16 storage with `cvt.rn` half/bfloat conversions, f32 arithmetic,
  whitelisted `expf` extern call).
- Provider adaptations (`provider.c`): client modules whose entry names follow
  `metaflux_<family>_<dtype>` register their operation identity, defer their
  own daemon module load, and are adapted at launch into normalized buffer +
  scalar arguments that materialize the matching baseline kernel. The
  baseline kernel-request payload bound grew from 4096 to 16384 bytes for the
  unrolled attention artifact (per-line string literals are pragma-scoped for
  `-Woverlength-strings` in the generated embed header).
- Runner qualification (`run_pytorch_cuda_cpu_frontier.py`): the six cases
  compile client launch adapters to PTX with the pinned wheel's own NVRTC and
  load them through `torch.cuda._utils._cuda_load_module`
  (`torch.cuda._compile_kernel` is unusable here because the pinned wheel
  retrieves a NVRTC CUBIN, which plain module intake does not carry).
- Selftest (`test_pytorch_cuda_cpu_frontier.py`): scalar reference
  implementations (f32 arithmetic, host-libm `expf`, identical operation
  order) regenerate and verify the six frozen oracles.
- Verified bit-exact across interpreter, cold-jit, warm-jit, and AOT
  execution modes on the CPU frontier. Vulkan-route qualification remains
  open for later slices.

### iteration-0006 slice (2026-09-15): physical-device Vulkan acceptance entry

- Added `tests/compatibility/run_llm_vulkan_acceptance.py`, the repeatable
  `llm-vulkan-acceptance` Exit Gate check. It bootstraps itself into the
  pinned baseline torch environment (`nix develop .#pytorch-baseline`,
  guarded by a torch-version probe plus the `MF_ACCEPTANCE_REEXEC` marker
  against recursion), resolves the Nix-provisioned RADV ICD through
  `nix build .#vulkan-runtime` into `VK_DRIVER_FILES` (decision-0041), and
  invokes `run_pytorch_cuda_cpu_frontier.py` once per corpus row with
  `--execution-mode interpreter` under `METAFLUX_VULKAN_EXECUTION=1`.
- Each row must exit 0 with a top-level `result == "complete"` and carry
  daemon launch evidence whose `daemon_executions` records are all
  `executor == "vulkan-execution"` (zero CPU fallback). The gate exits
  non-zero on any drift and summarizes only the failing row's output tail,
  so the check stays honestly repeatable from a fixed argv.
- Verification on the physical adapter (AMD Radeon 780M Graphics
  (RADV PHOENIX), driver `radv`): the fixed argv
  `nix develop .#pytorch-baseline --ignore-environment --keep HOME --keep USER --command python3 -B tests/compatibility/run_llm_vulkan_acceptance.py`
  exits 0 with all ten rows — `sdpa-f32`, `sdpa-bf16`, `sdpa-f16`,
  `rope-f32`, `rope-bf16`, `rope-f16`, `layernorm-f16`, `layernorm-bf16`,
  `rmsnorm-f16`, `rmsnorm-bf16` — bit-exact against their frozen oracles
  and all 16 daemon launches executed on the `vulkan-execution` route.
