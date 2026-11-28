# MetaFlux Universal Vulkan Compute Operator Target (`compute/targets/vulkan-uni`)

Layer 4 high-performance SPIR-V operator library built from GLSL 460 compute
shaders compiled offline via `glslangValidator` + `spirv-opt -O` + `spirv-val`
into `MFSPV2` Buffer Device Address (BDA) + Push-Constant embedded artifacts.

## Included Kernels

- `gemm_coopmat_fp16`: Wave32 64x64 tiled `VK_KHR_cooperative_matrix` FP16->FP32 GEMM (4x 16x16 accumulators per subgroup).
- `gemm_tiled_f32`: Universal 64x64 tiled FP32 GEMM (4x4 register micro-tiling).
- `gemv_w4_i8`: Wave32 LDS-shared W4A32 group-32 quantized LLM decode GEMV.
- `flash_attention_v2`: Causal GQA online-softmax FlashAttention-2 (`head_dim <= 128`).
- `rmsnorm_f32`: Wave32 subgroup-reduced RMSNorm.
- `rope_f32`: NeoX half-split Rotary Positional Embedding.
- `silu_mul_f32`: Fused SwiGLU (`silu(gate) * up`).
- `elementwise_add_i32`: Elementwise integer addition.
- `stream_triad_f32` / `fma_ilp16_f32`: Memory bandwidth and FP32 compute micro-benchmarks.

## Regenerating the SPIR-V Bundle

```sh
nix develop .#vulkan --command python3 -B compute/targets/vulkan-uni/tools/generate_spirv_bundle.py
```
