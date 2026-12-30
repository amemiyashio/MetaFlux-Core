include(MetaFluxGeneratedFile)
set(cuda_symbol_manifest "${CMAKE_CURRENT_SOURCE_DIR}/symbols.def")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cuda_symbol_manifest}")
file(STRINGS "${cuda_symbol_manifest}" cuda_symbol_rows)
set(cuda_internal_exports "")
set(cuda_abi_exports "")
set(
  cuda_managed_renames
  "${CMAKE_CURRENT_BINARY_DIR}/managed-renames.h"
)
set(
  cuda_managed_renames_content
  "#ifndef METAFLUX_CUDA_MANAGED_RENAMES_H\n#define METAFLUX_CUDA_MANAGED_RENAMES_H\n"
)
foreach(symbol_row IN LISTS cuda_symbol_rows)
  if(symbol_row MATCHES "^MF_CUDA_INTERNAL\\(([A-Za-z0-9_]+)\\)")
    string(APPEND cuda_internal_exports "    ${CMAKE_MATCH_1};\n")
  elseif(symbol_row MATCHES "^MF_CUDA_SYMBOL\\(([A-Za-z0-9_]+),")
    string(APPEND cuda_abi_exports "    ${CMAKE_MATCH_1};\n")
    string(
      APPEND cuda_managed_renames_content
      "#define ${CMAKE_MATCH_1} mf_cuda_managed_${CMAKE_MATCH_1}\n"
    )
  endif()
endforeach()
string(APPEND cuda_managed_renames_content "#endif\n")
metaflux_write_if_different("${cuda_managed_renames}" "${cuda_managed_renames_content}")

set(cuda_exports_map "${CMAKE_CURRENT_BINARY_DIR}/exports.map")
string(
  CONCAT cuda_exports_content
  "METAFLUX_CUDA_PROVIDER_1 {\n  global:\n${cuda_internal_exports}};\n"
  "libcuda.so.1 {\n  global:\n${cuda_abi_exports}  local:\n    *;\n} METAFLUX_CUDA_PROVIDER_1;\n"
)
metaflux_write_if_different("${cuda_exports_map}" "${cuda_exports_content}")

find_package(Threads REQUIRED)

set(cuda_pytorch_cpu_kernels "${CMAKE_CURRENT_BINARY_DIR}/pytorch-cuda-cpu-kernels.h")
set(
  cuda_pytorch_cpu_kernels_content
  "#ifndef METAFLUX_PYTORCH_CUDA_CPU_KERNELS_H\n#define METAFLUX_PYTORCH_CUDA_CPU_KERNELS_H\n\n"
)
string(APPEND cuda_pytorch_cpu_kernels_content "/* Embedded baseline artifacts are concatenated per-line string literals;\n")
string(APPEND cuda_pytorch_cpu_kernels_content "   the unrolled attention kernel exceeds the C-minimum 4095-character\n")
string(APPEND cuda_pytorch_cpu_kernels_content "   literal bound, so the overlength diagnostic is scoped to this header. */\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#if defined(__clang__)\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#pragma clang diagnostic push\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#pragma clang diagnostic ignored \"-Woverlength-strings\"\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#elif defined(__GNUC__)\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#pragma GCC diagnostic push\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#pragma GCC diagnostic ignored \"-Woverlength-strings\"\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#endif\n\n")
function(metaflux_embed_pytorch_cpu_kernel symbol filename)
  set(source "${CMAKE_CURRENT_SOURCE_DIR}/profiles/pytorch-cuda-cpu-v1/${filename}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
  file(READ "${source}" ptx)
  string(REPLACE "\\" "\\\\" ptx "${ptx}")
  string(REPLACE "\"" "\\\"" ptx "${ptx}")
  string(REPLACE "\n" "\\n\"\n    \"" ptx "${ptx}")
  string(APPEND cuda_pytorch_cpu_kernels_content "static const char ${symbol}[] =\n    \"${ptx}\";\n\n")
  set(cuda_pytorch_cpu_kernels_content "${cuda_pytorch_cpu_kernels_content}" PARENT_SCOPE)
endfunction()

metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_add_ptx add-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_sub_ptx sub-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_mul_ptx mul-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_addf32_ptx add-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_subf32_ptx sub-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_mulf32_ptx mul-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_divf32_ptx div-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_neg_ptx neg-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_fill_i32_ptx fill-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_scadd_i32_ptx scalar-add-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_scmul_i32_ptx scalar-mul-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_alphaadd_i32_ptx alpha-add-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_absi32_ptx abs-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_absf32_ptx abs-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_sqrtf32_ptx sqrt-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_expf32_ptx exp-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_expf64_ptx exp-f64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_sigmoidf64_ptx sigmoid-f64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_eq_i32_ptx eq-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_gt_i32_ptx gt-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_lt_f32_ptx lt-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_reluf32_ptx relu-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_clamp_min_f32_ptx clamp-min-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_cast_i32_f32_ptx cast-i32-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_sigmoidf32_ptx sigmoid-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_siluf32_ptx silu-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_siluf64_ptx silu-f64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_reduce_stub_ptx native-stub.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_reduce_sumi32_ptx reduce-sum-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_reduce_sumf32_ptx reduce-sum-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_reduce_meanf32_ptx reduce-mean-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_clamp_mini32_ptx clamp-min-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_reduce_maxi32_ptx reduce-max-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_reduce_mini32_ptx reduce-min-i32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_reduce_sumi64_ptx reduce-sum-i64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_castcopyi64_ptx cast-copy-i64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_arangei64_ptx arange-i64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_strided_copy_u32_ptx strided-copy-u32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_softmaxf32_ptx softmax-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_softmaxdimf32_ptx softmax-dim-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_concat_u32_ptx concat-u32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_matmulf32_ptx matmul-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_matmulrectf32_ptx matmul-rect-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_linearf32_ptx linear-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_addmmf32_ptx addmm-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_linearbiasf32_ptx linear-bias-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_matmulf16_ptx matmul-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_matmulrectf16_ptx matmul-rect-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_linearf16_ptx linear-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_addmmf16_ptx addmm-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_linearbiasf16_ptx linear-bias-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_layernormf32_ptx layernorm-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_layernormf64_ptx layernorm-f64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_layernormf16_ptx layernorm-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_layernormbf16_ptx layernorm-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_rmsnormf32_ptx rmsnorm-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_rmsnormf64_ptx rmsnorm-f64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_rmsnormf16_ptx rmsnorm-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_rmsnormbf16_ptx rmsnorm-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_sdpaf32_ptx sdpa-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_sdpabf16_ptx sdpa-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_sdpaf16_ptx sdpa-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_ropef32_ptx rope-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_ropebf16_ptx rope-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_ropef16_ptx rope-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gemm_f32_ptx general-gemm-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gemm_bias_f32_ptx general-gemm-bias-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_layernorm_f32_ptx general-layernorm-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_rmsnorm_f32_ptx general-rmsnorm-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_softmax_f32_ptx general-softmax-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_scmul_f32_ptx scalar-mul-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_strided_copy_u32_ptx general-strided-copy-u32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_broadcast_add_f32_ptx general-broadcast-add-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_embedding_f32_ptx general-embedding-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gelu_f32_ptx general-gelu-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_argmax_f32_ptx general-argmax-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gemm_f16_ptx general-gemm-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gemm_bias_f16_ptx general-gemm-bias-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_batched_gemm_f32_ptx general-batched-gemm-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_batched_gemm_f16_ptx general-batched-gemm-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_layernorm_f16_ptx general-layernorm-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_rmsnorm_f16_ptx general-rmsnorm-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_softmax_f16_ptx general-softmax-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_strided_copy_u16_ptx general-strided-copy-u16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_broadcast_add_f16_ptx general-broadcast-add-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_embedding_f16_ptx general-embedding-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_act_f16_ptx general-act-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_elem_f16_ptx general-elem-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_argmax_f16_ptx general-argmax-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gemm_bf16_ptx general-gemm-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gemm_bias_bf16_ptx general-gemm-bias-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_batched_gemm_bf16_ptx general-batched-gemm-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_layernorm_bf16_ptx general-layernorm-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_rmsnorm_bf16_ptx general-rmsnorm-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_softmax_bf16_ptx general-softmax-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_broadcast_add_bf16_ptx general-broadcast-add-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_act_bf16_ptx general-act-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_elem_bf16_ptx general-elem-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_argmax_bf16_ptx general-argmax-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_cat2_u32_ptx general-cat2-u32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_cat2_u16_ptx general-cat2-u16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_bwd_elem_f32_ptx general-bwd-elem-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_softmax_bwd_f32_ptx general-softmax-bwd-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_nll_loss_f32_ptx general-nll-loss-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_norm_bwd_f32_ptx general-norm-bwd-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_embedding_bwd_f32_ptx general-embedding-bwd-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_cast_f32_to_16b_ptx general-cast-f32-to-16b.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_add_inplace_cast_f32_to_16b_ptx general-add-inplace-cast-f32-to-16b.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_add_cast_f32_to_16b_ptx general-add-cast-f32-to-16b.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_cast_16b_to_f32_ptx general-cast-16b-to-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_bwd_elem_f16_ptx general-bwd-elem-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_bwd_elem_bf16_ptx general-bwd-elem-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_softmax_bwd_f16_ptx general-softmax-bwd-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_softmax_bwd_bf16_ptx general-softmax-bwd-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_norm_bwd_bf16_ptx general-norm-bwd-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_norm_bwd_f16_ptx general-norm-bwd-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_layernorm_f32_d1024_ptx general-layernorm-f32-d1024.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_layernorm_f16_d1024_ptx general-layernorm-f16-d1024.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_layernorm_bf16_d1024_ptx general-layernorm-bf16-d1024.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_res_add_layernorm_f32_d1024_ptx general-res-add-layernorm-f32-d1024.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_norm_bwd_f32_d1024_ptx general-norm-bwd-f32-d1024.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_norm_bwd_f16_d1024_ptx general-norm-bwd-f16-d1024.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_norm_bwd_bf16_d1024_ptx general-norm-bwd-bf16-d1024.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_norm_bwd_f32_col_ptx general-norm-bwd-f32-col.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_norm_bwd_f16_col_ptx general-norm-bwd-f16-col.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_norm_bwd_bf16_col_ptx general-norm-bwd-bf16-col.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_nll_loss_bf16_ptx general-nll-loss-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_embedding_bwd_bf16_ptx general-embedding-bwd-bf16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_embedding_bwd_f16_ptx general-embedding-bwd-f16.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_mixed_bcast_bin_ptx general-mixed-bcast-bin.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_lpnorm_f32_ptx general-lpnorm-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_amp_gradscaler_f32_ptx general-amp-gradscaler-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_amp_gradscaler_bda_ptx general-amp-gradscaler-bda.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_sqrt_div_add_ptx general-sqrt-div-add.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_mask_cond_u8_ptx general-mask-cond-u8.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_reduce_strided_ptx general-reduce-strided.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_fwd_ptx general-fmha-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_fwd_coopmat_ptx general-fmha-fwd-coopmat.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_bwd_ptx general-fmha-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_bwd_coopmat_ptx general-fmha-bwd-coopmat.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_im2col_col2im_ptx general-im2col-col2im.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_batchnorm_ptx general-batchnorm.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_batchnorm_elem_ptx general-batchnorm-elem.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_pool2d_ptx general-pool2d.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_3x3s1_fwd_bwdin_ptx general-dwconv2d-3x3s1-fwd-bwdin.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_3x3s1_bwdwt_ptx general-dwconv2d-3x3s1-bwdwt.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_5x5s1_fwd_bwdin_ptx general-dwconv2d-5x5s1-fwd-bwdin.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_5x5s1_bwdwt_ptx general-dwconv2d-5x5s1-bwdwt.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_7x7s1_fwd_bwdin_ptx general-dwconv2d-7x7s1-fwd-bwdin.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_7x7s1_bwdwt_ptx general-dwconv2d-7x7s1-bwdwt.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_3x3s2_fwd_bwdin_ptx general-dwconv2d-3x3s2-fwd-bwdin.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_3x3s2_bwdwt_ptx general-dwconv2d-3x3s2-bwdwt.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_5x5s2_fwd_bwdin_ptx general-dwconv2d-5x5s2-fwd-bwdin.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_5x5s2_bwdwt_ptx general-dwconv2d-5x5s2-bwdwt.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_7x7s2_fwd_bwdin_ptx general-dwconv2d-7x7s2-fwd-bwdin.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_dwconv2d_7x7s2_bwdwt_ptx general-dwconv2d-7x7s2-bwdwt.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_maxpool2d_3x3s2_fwd_ptx general-maxpool2d-3x3s2-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_maxpool2d_3x3s2_bwd_ptx general-maxpool2d-3x3s2-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_avgpool2d_3x3s2_fwd_ptx general-avgpool2d-3x3s2-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_avgpool2d_3x3s2_bwd_ptx general-avgpool2d-3x3s2-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_maxpool2d_5x5s1_fwd_ptx general-maxpool2d-5x5s1-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_maxpool2d_5x5s1_bwd_ptx general-maxpool2d-5x5s1-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_avgpool2d_3x3s1_fwd_ptx general-avgpool2d-3x3s1-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_avgpool2d_3x3s1_bwd_ptx general-avgpool2d-3x3s1-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_maxpool2d_2x2s2_fwd_ptx general-maxpool2d-2x2s2-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_maxpool2d_2x2s2_bwd_ptx general-maxpool2d-2x2s2-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_avgpool2d_2x2s2_fwd_ptx general-avgpool2d-2x2s2-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_avgpool2d_2x2s2_bwd_ptx general-avgpool2d-2x2s2-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_adap_avgpool2d_fwd_ptx general-adap-avgpool2d-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_adap_avgpool2d_bwd_ptx general-adap-avgpool2d-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_adap_maxpool2d_fwd_ptx general-adap-maxpool2d-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_adap_maxpool2d_bwd_ptx general-adap-maxpool2d-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_upsample_nearest2d_fwd_ptx general-upsample-nearest2d-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_upsample_nearest2d_bwd_ptx general-upsample-nearest2d-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_upsample_bilinear2d_fwd_ptx general-upsample-bilinear2d-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_upsample_bilinear2d_bwd_ptx general-upsample-bilinear2d-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_upsample_bicubic2d_fwd_ptx general-upsample-bicubic2d-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_upsample_bicubic2d_bwd_ptx general-upsample-bicubic2d-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_upsample_trilinear3d_fwd_ptx general-upsample-trilinear3d-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_upsample_trilinear3d_bwd_ptx general-upsample-trilinear3d-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_pad2d_fwd_ptx general-pad2d-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_pad2d_bwd_ptx general-pad2d-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_grid_sample_2d_fwd_ptx general-grid-sample-2d-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_grid_sample_2d_bwd_ptx general-grid-sample-2d-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_grid_sample_3d_fwd_ptx general-grid-sample-3d-fwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_grid_sample_3d_bwd_ptx general-grid-sample-3d-bwd.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_rng_ptx general-rng.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_index_ptx general-index.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_topk_ptx general-topk.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_sort_kv_lds_ptx general-sort-kv-lds.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fused_adam_ptx general-fused-adam.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fused_adam_bda_ptx general-fused-adam-bda.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_rnn_cell_ptx general-rnn-cell.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_cdist_ptx general-cdist.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gemv_decode_ptx general-gemv-decode.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_fwd_coopmat_d64_ptx general-fmha-fwd-coopmat-d64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_batched_gemm_bf16_coopmat_ptx general-batched-gemm-bf16-coopmat.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_embed_bwd_sorted_ptx general-embed-bwd-sorted.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gemm_bf16_coopmat_ptx general-gemm-bf16-coopmat.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_gemm_bias_bf16_coopmat_ptx general-gemm-bias-bf16-coopmat.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_bwd_coopmat_d64_ptx general-fmha-bwd-coopmat-d64.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_bwd_coopmat_d64_kval_ptx general-fmha-bwd-coopmat-d64-kval.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_bwd_coopmat_d64_dq_ptx general-fmha-bwd-coopmat-d64-dq.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_bwd_coopmat_d64_dkv_ptx general-fmha-bwd-coopmat-d64-dkv.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_reduce_fused_ptx general-reduce-fused.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_general_fmha_bwd_dq_coopmat_ptx general-fmha-bwd-dq-coopmat.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_cusolver_dense_f32_ptx cusolver-dense-f32.ptx)
metaflux_embed_pytorch_cpu_kernel(mf_pytorch_baseline_cufft_f32_ptx cufft-f32.ptx)
string(APPEND cuda_pytorch_cpu_kernels_content "#if defined(__clang__)\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#pragma clang diagnostic pop\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#elif defined(__GNUC__)\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#pragma GCC diagnostic pop\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#endif\n\n")
string(APPEND cuda_pytorch_cpu_kernels_content "#endif\n")
metaflux_write_if_different("${cuda_pytorch_cpu_kernels}" "${cuda_pytorch_cpu_kernels_content}")

set(
  METAFLUX_CUDA_PROVIDER_SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_state.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_queue.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_device.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_context.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_module.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_memory_stream.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_graph.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_launch.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_stubs.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/provider_gap_stubs.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/dispatch.c"
)

add_library(
  metaflux_adapter_cuda_driver
  SHARED
    ${METAFLUX_CUDA_PROVIDER_SOURCES}
    "${cuda_symbol_manifest}"
    "${cuda_managed_renames}"
    "${cuda_pytorch_cpu_kernels}"
)
add_library(MetaFlux::AdapterCudaDriver ALIAS metaflux_adapter_cuda_driver)

set_target_properties(
  metaflux_adapter_cuda_driver
  PROPERTIES
    C_VISIBILITY_PRESET hidden
    OUTPUT_NAME cuda
    SOVERSION 1
    VERSION 1.0.0
    VISIBILITY_INLINES_HIDDEN YES
)

target_include_directories(
  metaflux_adapter_cuda_driver
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(
  metaflux_adapter_cuda_driver
  PRIVATE MetaFlux::ClientFastpath MetaFlux::AdapterCudaPassthrough Threads::Threads
)
if(CMAKE_SYSROOT)
  target_link_libraries(metaflux_adapter_cuda_driver PRIVATE ${CMAKE_DL_LIBS})
endif()
if(METAFLUX_BUILD_CDEV_TRANSPORT)
  target_link_libraries(metaflux_adapter_cuda_driver PRIVATE MetaFlux::TransportCdevClient)
  target_compile_definitions(metaflux_adapter_cuda_driver PRIVATE METAFLUX_PROVIDER_CDEV=1)
else()
  target_compile_definitions(metaflux_adapter_cuda_driver PRIVATE METAFLUX_PROVIDER_CDEV=0)
endif()
target_link_options(
  metaflux_adapter_cuda_driver
  PRIVATE
    "LINKER:--build-id=sha1"
    "LINKER:--version-script=${cuda_exports_map}"
    "LINKER:--no-undefined-version"
)
set_property(
  TARGET metaflux_adapter_cuda_driver
  APPEND
  PROPERTY LINK_DEPENDS "${cuda_exports_map};${cuda_symbol_manifest}"
)
metaflux_configure_target(metaflux_adapter_cuda_driver C)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

install(
  TARGETS metaflux_adapter_cuda_driver
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/metaflux/providers"
  COMPONENT Provider
)
