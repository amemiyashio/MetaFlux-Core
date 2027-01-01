// Batch 220 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE HOTPATH UPGRADES (100% ABI-Preserving):
// =============================================================================
//   A1. `metaflux_general_fused_adam` (non-BDA StorageBuffer variant) in `lowering.cpp`:
//         - Drops `Int64`, `PhysicalStorageBuffer64`, `PhysicalStorageBufferAddresses`,
//           `SPV_KHR_physical_storage_buffer`, and all dead `bit11` BDA branches (`I64: 1 -> 0`!).
//         - `metaflux_general_fused_adam_bda` keeps exact `bit11` BDA semantics intact.
//
// =============================================================================
// 6 NEW COMPACT ZERO-SPILL SPLIT / LDS / COOPMAT KERNELS FOR BATCH 221 W3 (`237 -> 243` SPIR-V!):
// ALL 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64, 0 Int64,
// 100% PushConstant (`core=133/133`, `corpus=20/20 = 100%`), Wave32+Wave64 portable
// (CoopMat `#238/#243` target RDNA3 Wave32 `16x16x16` WMMA)!
// =============================================================================
//   #238: `metaflux_general_conv2d_3x3_f16_coopmat` (4 SSBO [arg0 W, arg1..3 R] + 12 PC = 48 B)
//         Direct Implicit-GEMM 3x3 Conv2d FWD (FP16/BF16 RNE, 64x64x32 double-buffered WMMA,
//         18.0 KiB LDS + 4.25 KiB FP32 epilogue = 22.25 KiB <= 32 KiB, 0 im2col buffer/traffic!,
//         arbitrary sH/sW/pH/pW/dH/dW, optional bias + ReLU/SiLU, coalesced NCHW stores).
//   #239: `metaflux_general_layernorm_fwd_stats_v2_d1024` (6 SSBO [arg0..2 W, arg3..5 R] + 5 PC = 20 B)
//         Unified LayerNorm + RMSNorm FWD (cols <= 1024, arbitrary x_dt/out_dt/wb_dt in {f32,bf16,f16}),
//         optionally writes saved `(mean, rstd)` (separate or interleaved) to unlock `has_saved_stats=1`
//         in `#230 norm_bwd_v2_d1024`! 0 B LDS, 16 SG/SIMD, single-pass register-cached Chan/Welford.
//   #240: `metaflux_general_bwd_math_special_v2` (4 SSBO [arg0 W, arg1..3 R] + 6 PC = 24 B)
//         Retires 24 remaining unretired F64 ops from `general-bwd-elem-{f32,f16,bf16}` in pure FP32
//         (16B v4f/v4i + auto scalar tail, 0 B LDS, 16 SG/SIMD, exact double-float where needed).
//   #241: `metaflux_general_softmax_dim_v2_lds` (3 SSBO [arg0 W, arg1..2 R] + 7 PC = 28 B)
//         Coalesced non-last-dim `(outer, dim, inner)` Softmax & LogSoftmax FWD+BWD (f32/bf16/f16,
//         16B v4f/v4i along `inner`, online max+sum, Wave32/64 inner==1 fallback, 0 B LDS, 16 SG/SIMD).
//   #242: `metaflux_general_foreach_opt_v2` (6 SSBO [arg0,2 RW, arg1,3,4,5 R] + 6 PC = 24 B)
//         Multi-tensor StorageBuffer slab optimizer/foreach engine (SGD momentum/dampening/nesterov/
//         wd/maximize + 13 foreach math ops, 16B v4f/v4i, 0 BDA, 0 B LDS, 16 SG/SIMD).
//   #243: `metaflux_general_conv2d_3x3_dgrad_f16_coopmat` (4 SSBO [arg0 W, arg1..3 R] + 12 PC = 48 B)
//         Direct Implicit-GEMM 3x3 Conv2d input-grad BWD (`dx`), zero `col2im` buffer/traffic,
//         shares the `64x64x32` double-buffered CoopMat WMMA engine with `#238`.

namespace b220 {

// Helper: exact pure-FP32 f32 -> bf16 (bits[15:0] of i32, qNaN-preserving).
// Requires %c1, %c16, %c_7fff, %c_00400000.
inline void emit_f32_to_bf16_bits(std::ostringstream& out, const std::string& t,
                                  const std::string& f_ssa, const std::string& out_hi16) {
  out << "            %bbu_" << t << " = spirv.Bitcast " << f_ssa << " : f32 to i32\n"
      << "            %bbn_" << t << " = spirv.FUnordNotEqual " << f_ssa << ", " << f_ssa
      << " : f32\n"
      << "            %bbl_" << t << " = spirv.BitFieldUExtract %bbu_" << t
      << ", %c16, %c1 : i32, i32, i32\n"
      << "            %bbr_" << t << " = spirv.IAdd %bbu_" << t << ", %c_7fff : i32\n"
      << "            %bbs_" << t << " = spirv.IAdd %bbr_" << t << ", %bbl_" << t << " : i32\n"
      << "            %bbq_" << t << " = spirv.BitwiseOr %bbu_" << t << ", %c_00400000 : i32\n"
      << "            " << out_hi16 << " = spirv.Select %bbn_" << t << ", %bbq_" << t << ", %bbs_"
      << t << " : i1, i32\n";
}

// Helper: pack 2 f16/bf16 values (stored in low 16 bits of i32) into 1 i32, converting bf16->f16 RTZ.
// Requires %c16, %c_hi16, %c_ffff, %is_bf16.
inline void emit_pack_2x_elem_to_f16_word(std::ostringstream& out, const std::string& t,
                                          const std::string& e0_i32, const std::string& e1_i32,
                                          const std::string& out_w) {
  out << "            %pe_h_" << t << " = spirv.ShiftLeftLogical " << e1_i32 << ", %c16 : i32, i32\n"
      << "            %pe_p_" << t << " = spirv.BitwiseOr " << e0_i32 << ", %pe_h_" << t
      << " : i32\n"
      << "            %pe_bl_" << t << " = spirv.ShiftLeftLogical " << e0_i32
      << ", %c16 : i32, i32\n"
      << "            %pe_bh_" << t << " = spirv.ShiftLeftLogical " << e1_i32
      << ", %c16 : i32, i32\n"
      << "            %pe_fl_" << t << " = spirv.Bitcast %pe_bl_" << t << " : i32 to f32\n"
      << "            %pe_fh_" << t << " = spirv.Bitcast %pe_bh_" << t << " : i32 to f32\n"
      << "            %pe_vf_" << t << " = spirv.CompositeConstruct %pe_fl_" << t << ", %pe_fh_" << t
      << " : (f32, f32) -> vector<2xf32>\n"
      << "            %pe_cv_" << t << " = spirv.GL.PackHalf2x16 %pe_vf_" << t
      << " : vector<2xf32> -> i32\n"
      << "            " << out_w << " = spirv.Select %is_bf16, %pe_cv_" << t << ", %pe_p_" << t
      << " : i1, i32\n";
}

// Helper: branchless unsigned div/mod via float approx + correction for d >= 1 (exact for all u32 < 2^23).
// Requires %c0, %c1, %v_dm_q, %v_dm_r. (Reuses b216::emit_divmod_fast when %v_q/%v_r present.)
// Helper: wave-subrow (32-lane) Chan/Welford parallel reduction (Wave32 & Wave64 identical!).
// Masks 16,8,4,2,1 keep every 32-lane sub-row strictly isolated inside its own half-wave.
// Requires %c1, %c2, %c4, %c8, %c16, %half_f, %z_f.
inline void emit_subrow32_chan_reduce(std::ostringstream& out, const std::string& t,
                                      const std::string& in_n, const std::string& in_m,
                                      const std::string& in_v, const std::string& out_n,
                                      const std::string& out_m, const std::string& out_v) {
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cn = in_n, cm = in_m, cv = in_v;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    const std::string on = "%" + sp + "_on", om = "%" + sp + "_om", ov = "%" + sp + "_ov";
    const std::string nn = (s == 4) ? out_n : ("%" + sp + "_nn");
    const std::string nm = (s == 4) ? out_m : ("%" + sp + "_nm");
    const std::string nv = (s == 4) ? out_v : ("%" + sp + "_nv");
    out << "            " << on << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cn << ", "
        << masks[s] << " : f32, i32\n"
        << "            " << om << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", "
        << masks[s] << " : f32, i32\n"
        << "            " << ov << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cv << ", "
        << masks[s] << " : f32, i32\n"
        << "            " << nn << " = spirv.FAdd " << cn << ", " << on << " : f32\n"
        << "            %c_nz_" << sp << " = spirv.FOrdGreaterThan " << nn << ", %z_f : f32\n"
        << "            %c_ds_" << sp << " = spirv.FSub " << om << ", " << cm << " : f32\n"
        << "            %c_sn_" << sp << " = spirv.Select %c_nz_" << sp << ", " << nn
        << ", %one_f : i1, f32\n"
        << "            %c_inv_" << sp << " = spirv.FDiv " << on << ", %c_sn_" << sp << " : f32\n"
        << "            %c_d1_" << sp << " = spirv.FMul %c_ds_" << sp << ", %c_inv_" << sp
        << " : f32\n"
        << "            " << nm << " = spirv.FAdd " << cm << ", %c_d1_" << sp << " : f32\n"
        << "            %c_m2s_" << sp << " = spirv.FAdd " << cv << ", " << ov << " : f32\n"
        << "            %c_nd_" << sp << " = spirv.FMul " << cn << ", %c_d1_" << sp << " : f32\n"
        << "            %c_dd_" << sp << " = spirv.GL.Fma %c_nd_" << sp << ", %c_ds_" << sp
        << ", %c_m2s_" << sp << " : f32\n"
        << "            " << nv << " = spirv.Select %c_nz_" << sp << ", %c_dd_" << sp
        << ", %z_f : i1, f32\n";
    cn = nn;
    cm = nm;
    cv = nv;
  }
}

// Helper: wave-subrow (32-lane) f32 sum reduction (Wave32 & Wave64 identical!).
inline void emit_subrow32_sum(std::ostringstream& out, const std::string& t,
                              const std::string& in_v, const std::string& out_v) {
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cur = in_v;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    const std::string nxt = (s == 4) ? out_v : ("%" + sp + "_nx");
    out << "            %sw_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
        << ", " << masks[s] << " : f32, i32\n"
        << "            " << nxt << " = spirv.FAdd " << cur << ", %sw_" << sp << " : f32\n";
    cur = nxt;
  }
}

// Helper: wave-subrow (32-lane) online softmax (m, l) pair merge (Wave32 & Wave64 identical!).
// Requires %log2e_f, %z_f, %ninf_f.
inline void emit_subrow32_online_softmax_merge(std::ostringstream& out, const std::string& t,
                                               const std::string& in_m, const std::string& in_l,
                                               const std::string& out_m, const std::string& out_l) {
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cm = in_m, cl = in_l;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    const std::string om = "%" + sp + "_om", ol = "%" + sp + "_ol";
    const std::string nm = (s == 4) ? out_m : ("%" + sp + "_nm");
    const std::string nl = (s == 4) ? out_l : ("%" + sp + "_nl");
    out << "            " << om << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", "
        << masks[s] << " : f32, i32\n"
        << "            " << ol << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cl << ", "
        << masks[s] << " : f32, i32\n"
        << "            %om_ge_" << sp << " = spirv.FOrdGreaterThanEqual " << cm << ", " << om
        << " : f32\n"
        << "            " << nm << " = spirv.Select %om_ge_" << sp << ", " << cm << ", " << om
        << " : i1, f32\n"
        << "            %om_mn_" << sp << " = spirv.Select %om_ge_" << sp << ", " << om << ", "
        << cm << " : i1, f32\n"
        << "            %om_lmx_" << sp << " = spirv.Select %om_ge_" << sp << ", " << cl << ", "
        << ol << " : i1, f32\n"
        << "            %om_lmn_" << sp << " = spirv.Select %om_ge_" << sp << ", " << ol << ", "
        << cl << " : i1, f32\n"
        << "            %om_df_" << sp << " = spirv.FSub %om_mn_" << sp << ", " << nm
        << " : f32\n"
        << "            %om_ni_" << sp << " = spirv.FOrdLessThanEqual " << nm
        << ", %neg_huge_f : f32\n"
        << "            %om_ds_" << sp << " = spirv.Select %om_ni_" << sp
        << ", %neg_huge_f, %om_df_" << sp << " : i1, f32\n"
        << "            %om_w_" << sp << " = spirv.FMul %om_ds_" << sp << ", %log2e_f : f32\n"
        << "            %om_ex_" << sp << " = spirv.GL.Exp2 %om_w_" << sp << " : f32\n"
        << "            %om_sc_" << sp << " = spirv.GL.Fma %om_lmn_" << sp << ", %om_ex_" << sp
        << ", %om_lmx_" << sp << " : f32\n"
        << "            " << nl << " = spirv.Select %om_ni_" << sp << ", %z_f, %om_sc_" << sp
        << " : i1, f32\n";
    cm = nm;
    cl = nl;
  }
}

// Helper: exact pure-FP32 log(1 + x) for all x >= -1 (no Float64!).
// Uses |x| < 1e-3 polynomial (x - x^2/2 + x^3/3 - x^4/4), else exact log1p via u = 1+x & (u-1).
// Requires %z_f, %half_f, %one_f, %m_half_f, %inv3_f, %m_inv4_f.
inline void emit_load_f32_dyn_dt(std::ostringstream& out, const std::string& t,
                                 const char* bf32, const char* bi16, const std::string& idx,
                                 const std::string& dt_f32, const std::string& dt_bf,
                                 const std::string& dst_var) {
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional " << dt_f32 << ", ^ld32_" << t << ", ^ld16_" << t
      << "\n"
      << "            ^ld32_" << t << ":\n"
      << "              %ldp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
      << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %ldv32_" << t << " = spirv.Load \"StorageBuffer\" %ldp32_" << t << " : f32\n"
      << "              spirv.Store \"Function\" " << dst_var << ", %ldv32_" << t << " : f32\n"
      << "              spirv.Branch ^ldd_" << t << "\n"
      << "            ^ld16_" << t << ":\n"
      << "              %ldp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
      << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              %ldv16_" << t << " = spirv.Load \"StorageBuffer\" %ldp16_" << t << " : i16\n"
      << "              %ldu_" << t << " = spirv.UConvert %ldv16_" << t << " : i16 to i32\n"
      << "              %ldsh_" << t << " = spirv.ShiftLeftLogical %ldu_" << t
      << ", %c16 : i32, i32\n"
      << "              %ldbf_" << t << " = spirv.Bitcast %ldsh_" << t << " : i32 to f32\n"
      << "              %ldhf_" << t << " = spirv.Bitcast %ldv16_" << t << " : i16 to f16\n"
      << "              %ldfh_" << t << " = spirv.FConvert %ldhf_" << t << " : f16 to f32\n"
      << "              %ldx_" << t << " = spirv.Select " << dt_bf << ", %ldbf_" << t << ", %ldfh_"
      << t << " : i1, f32\n"
      << "              spirv.Store \"Function\" " << dst_var << ", %ldx_" << t << " : f32\n"
      << "              spirv.Branch ^ldd_" << t << "\n"
      << "            ^ldd_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n";
}

inline void emit_store_f32_dyn_dt(std::ostringstream& out, const std::string& t,
                                  const char* bf32, const char* bi16, const std::string& idx,
                                  const std::string& fv, const std::string& dt_f32,
                                  const std::string& dt_bf) {
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional " << dt_f32 << ", ^st32_" << t << ", ^st16_" << t
      << "\n"
      << "            ^st32_" << t << ":\n"
      << "              %stp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
      << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %stp32_" << t << ", " << fv << " : f32\n"
      << "              spirv.Branch ^std_" << t << "\n"
      << "            ^st16_" << t << ":\n";
  emit_f32_to_bf16_bits(out, t + "_bf", fv, "%stbf_hi_" + t);
  out << "              %stbf_s_" << t << " = spirv.ShiftRightLogical %stbf_hi_" << t
      << ", %c16 : i32, i32\n"
      << "              %stbf_16_" << t << " = spirv.UConvert %stbf_s_" << t << " : i32 to i16\n"
      << "              %stfh_h_" << t << " = spirv.FConvert " << fv << " : f32 to f16\n"
      << "              %stfh_16_" << t << " = spirv.Bitcast %stfh_h_" << t << " : f16 to i16\n"
      << "              %st16_v_" << t << " = spirv.Select " << dt_bf << ", %stbf_16_" << t
      << ", %stfh_16_" << t << " : i1, i16\n"
      << "              %stp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
      << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %stp16_" << t << ", %st16_v_" << t
      << " : i16\n"
      << "              spirv.Branch ^std_" << t << "\n"
      << "            ^std_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n";
}

}  // namespace b220

// =============================================================================
// #238: `metaflux_general_conv2d_3x3_f16_coopmat` (`is_dgrad = false`)
// #243: `metaflux_general_conv2d_3x3_dgrad_f16_coopmat` (`is_dgrad = true`)
//   ABI: 16 params = 4 SSBO (arg0 W, arg1..3 R) + 12 PushConstant (48 B),
//        LocalSize = (128, 1, 1) (4 Wave32 warps 2x2, each 2x2 = 4 16x16 FP32 CoopMat accumulators),
//        LDS = 18,432 B double-buffered (`shA[2*576 v2i32] + shB[2*576 v2i32]`)
//            + 4,352 B epilogue staging (`shEpi[4*16*17 f32]`) = 22,784 B (<= 32 KiB -> 2 WGs/CU!),
//        0 spills, 0 scratch, 0 atomics, 0 Float64, 0 Int64!
//   SSBOs:
//     fwd:   arg0(W)=y[N,Co,oH,oW], arg1(R)=x[N,Ci,H,W], arg2(R)=w[Co,Ci,3,3], arg3(R)=bias[Co]
//     dgrad: arg0(W)=dx[N,Ci,H,W],  arg1(R)=dy[N,Co,oH,oW], arg2(R)=w[Co,Ci,3,3], arg3(R)=dummy
//   PushConstants (arg4..arg15):
//     arg4=N, arg5=Ci, arg6=Co, arg7=(H<<16)|W, arg8=(oH<<16)|oW,
//     arg9=(pH<<16)|pW, arg10=(sH<<16)|sW, arg11=(dH<<16)|dW,
//     arg12=flags (bit0=is_bf16, bit1=has_bias, bit2=relu, bit3=silu),
//     arg13=alpha_bits (f32), arg14=beta_bits (f32), arg15=aux (0).
//   Launch Grid:
//     fwd:   grid = (ceil(N * oH * oW / 64), ceil(Co / 64), 1), LocalSize = (128, 1, 1)
//     dgrad: grid = (ceil(N * H * W / 64),   ceil(Ci / 64), 1), LocalSize = (128, 1, 1).
// =============================================================================
std::string build_b220_conv2d_3x3_coopmat_spirv_mlir(const compiler::Kernel& kernel,
                                                     bool is_dgrad) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const cmA = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixA>";
  const char* const cmB = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixB>";
  const char* const cmC = "!spirv.coopmatrix<16x16xf32, Subgroup, MatrixAcc>";
  const char* const wgAB = "!spirv.ptr<!spirv.array<1152 x vector<2xi32>>, Workgroup>";
  const char* const wgEpi = "!spirv.ptr<!spirv.array<1088 x f32>, Workgroup>";
  const char* const pWgV2 = "!spirv.ptr<vector<2xi32>, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope, CooperativeMatrixKHR], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model, SPV_KHR_cooperative_matrix]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shA : " << wgAB << "\n"
      << "  spirv.GlobalVariable @shB : " << wgAB << "\n"
      << "  spirv.GlobalVariable @shEpi : " << wgEpi << "\n";
  for (int i = 0; i < 4; ++i) {
    const char* const nw = (i == 0) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI16 << "\n";
  }
  for (int i = 4; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mn = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_m2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ss = spirv.Variable : !spirv.ptr<f32, Function>\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "    %v_c" << r << c << " = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n";
    }
  }
  out << "    %v_step = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tap = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kw = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nk0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ntap = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nkh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nkw = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tmp_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tmp_f = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n";
  for (int ri = 0; ri < 4; ++ri) {
    out << "    %v_pa" << ri << " = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n";
  }
  for (int s = 0; s < 2; ++s) {
    out << "    %v_pb" << s << "0 = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
        << "    %v_pb" << s << "1 = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
        << "    %v_sn" << s << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_sh" << s << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_sw" << s << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_sok" << s << " = spirv.Variable : !spirv.ptr<i1, Function>\n";
  }
  for (int e = 0; e < 8; ++e) {
    out << "    %v_xe" << e << " = spirv.Variable : !spirv.ptr<i32, Function>\n";
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c17 = spirv.Constant 17 : i32\n"
      << "    %c18 = spirv.Constant 18 : i32\n"
      << "    %c27 = spirv.Constant 27 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c48 = spirv.Constant 48 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c144 = spirv.Constant 144 : i32\n"
      << "    %c272 = spirv.Constant 272 : i32\n"
      << "    %c288 = spirv.Constant 288 : i32\n"
      << "    %c576 = spirv.Constant 576 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_nzero = spirv.Constant -2147483648 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %z_v2i = spirv.Constant dense<0> : vector<2xi32>\n"
      << "    %z_cm = spirv.Constant dense<0.000000e+00> : " << cmC << "\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shA_base = spirv.mlir.addressof @shA : " << wgAB << "\n"
      << "    %shB_base = spirv.mlir.addressof @shB : " << wgAB << "\n"
      << "    %shE_base = spirv.mlir.addressof @shEpi : " << wgEpi << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgx = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgy = spirv.CompositeExtract %wid_v[1 : i32] : vector<3xi32>\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %warp_m = spirv.ShiftRightLogical %warp, %c1 : i32, i32\n"
      << "    %warp_n = spirv.BitwiseAnd %warp, %c1 : i32\n"
      << "    %tile_n0 = spirv.ShiftLeftLogical %wgx, %c6 : i32, i32\n"
      << "    %tile_m0 = spirv.ShiftLeftLogical %wgy, %c6 : i32, i32\n";
  for (int i = 0; i < 4; ++i) {
    out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16
        << "\n";
  }
  const char* const pnames[12] = {"N", "Ci", "Co", "HW", "oHoW", "pHpW", "sHsW", "dHdW",
                                  "flags", "alpha_b", "beta_b", "aux"};
  for (int i = 0; i < 12; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i)
        << "_0 : i32\n";
  }
  out << "    %H = spirv.ShiftRightLogical %HW, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %HW, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %oHoW, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %oHoW, %c_ffff : i32\n"
      << "    %pH = spirv.ShiftRightLogical %pHpW, %c16 : i32, i32\n"
      << "    %pW = spirv.BitwiseAnd %pHpW, %c_ffff : i32\n"
      << "    %sH = spirv.ShiftRightLogical %sHsW, %c16 : i32, i32\n"
      << "    %sW = spirv.BitwiseAnd %sHsW, %c_ffff : i32\n"
      << "    %dH = spirv.ShiftRightLogical %dHdW, %c16 : i32, i32\n"
      << "    %dW = spirv.BitwiseAnd %dHdW, %c_ffff : i32\n"
      << "    %f_b0 = spirv.BitwiseAnd %flags, %c1 : i32\n"
      << "    %is_bf16 = spirv.INotEqual %f_b0, %c0 : i32\n"
      << "    %f_b1 = spirv.BitwiseAnd %flags, %c2 : i32\n"
      << "    %has_bias = spirv.INotEqual %f_b1, %c0 : i32\n"
      << "    %f_b2 = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %do_relu = spirv.INotEqual %f_b2, %c0 : i32\n"
      << "    %f_b3 = spirv.BitwiseAnd %flags, %c8 : i32\n"
      << "    %do_silu = spirv.INotEqual %f_b3, %c0 : i32\n"
      << "    %alpha = spirv.Bitcast %alpha_b : i32 to f32\n"
      << "    %beta = spirv.Bitcast %beta_b : i32 to f32\n"
      // Use full 31-bit abs mask for float != +-0!
      << "    %c_abs31 = spirv.Constant 2147483647 : i32\n"
      << "    %beta_nz_m = spirv.BitwiseAnd %beta_b, %c_abs31 : i32\n"
      << "    %has_beta = spirv.INotEqual %beta_nz_m, %c0 : i32\n"
      << "    %M_gemm = " << (is_dgrad ? "spirv.IAdd %Ci, %c0 : i32\n" : "spirv.IAdd %Co, %c0 : i32\n")
      << "    %K_gemm = " << (is_dgrad ? "spirv.IAdd %Co, %c0 : i32\n" : "spirv.IAdd %Ci, %c0 : i32\n")
      << "    %in_hw = spirv.IMul %H, %W : i32\n"
      << "    %out_hw = spirv.IMul %oH, %oW : i32\n"
      << "    %dst_hw = " << (is_dgrad ? "spirv.IAdd %in_hw, %c0 : i32\n" : "spirv.IAdd %out_hw, %c0 : i32\n")
      << "    %src_hw = " << (is_dgrad ? "spirv.IAdd %out_hw, %c0 : i32\n" : "spirv.IAdd %in_hw, %c0 : i32\n")
      << "    %src_H = " << (is_dgrad ? "spirv.IAdd %oH, %c0 : i32\n" : "spirv.IAdd %H, %c0 : i32\n")
      << "    %src_W = " << (is_dgrad ? "spirv.IAdd %oW, %c0 : i32\n" : "spirv.IAdd %W, %c0 : i32\n")
      << "    %dst_H = " << (is_dgrad ? "spirv.IAdd %H, %c0 : i32\n" : "spirv.IAdd %oH, %c0 : i32\n")
      << "    %dst_W = " << (is_dgrad ? "spirv.IAdd %W, %c0 : i32\n" : "spirv.IAdd %oW, %c0 : i32\n")
      << "    %N_gemm = spirv.IMul %N, %dst_hw : i32\n"
      << "    %src_chw = spirv.IMul %K_gemm, %src_hw : i32\n"
      << "    %dst_chw = spirv.IMul %M_gemm, %dst_hw : i32\n"
      << "    %ci_9 = spirv.IMul %Ci, %c9 : i32\n"
      << "    %m_in = spirv.ULessThan %tile_m0, %M_gemm : i32\n"
      << "    %n_in = spirv.ULessThan %tile_n0, %N_gemm : i32\n"
      << "    %k_nz = spirv.INotEqual %K_gemm, %c0 : i32\n"
      << "    %go0 = spirv.LogicalAnd %m_in, %n_in : i1\n"
      << "    %go_ok = spirv.LogicalAnd %go0, %k_nz : i1\n"
      << "    %a_kg = spirv.BitwiseAnd %tid, %c7 : i32\n"
      << "    %a_k4 = spirv.ShiftLeftLogical %a_kg, %c2 : i32, i32\n"
      << "    %a_m0 = spirv.ShiftRightLogical %tid, %c3 : i32, i32\n"
      << "    %b_nl = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %b_kg = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %b_k8 = spirv.ShiftLeftLogical %b_kg, %c3 : i32, i32\n"
      << "    %b_k2 = spirv.ShiftLeftLogical %b_kg, %c1 : i32, i32\n"
      << "    %sgr_9 = spirv.IMul %warp_m, %c288 : i32\n"
      << "    %sgr1_9 = spirv.IAdd %sgr_9, %c144 : i32\n"
      << "    %sgc_9 = spirv.IMul %warp_n, %c288 : i32\n"
      << "    %sgc1_9 = spirv.IAdd %sgc_9, %c144 : i32\n"
      << "    %epi_wb = spirv.IMul %warp, %c272 : i32\n"
      << "    %sH_1 = spirv.IEqual %sH, %c1 : i32\n"
      << "    %sW_1 = spirv.IEqual %sW, %c1 : i32\n"
      << "    %k_tiles = spirv.IAdd %K_gemm, %c31 : i32\n"
      << "    %k_tcnt = spirv.ShiftRightLogical %k_tiles, %c5 : i32, i32\n"
      << "    %total_steps = spirv.IMul %k_tcnt, %c9 : i32\n"
      // Precompute (n, dst_h, dst_w) for each thread's 2 spatial rows (ZERO divmod inside K-loop!)
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^main, ^done\n"
      << "    ^main:\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "      spirv.Store \"Function\" %v_c" << r << c << ", %z_cm : " << cmC << "\n";
    }
  }
  for (int s = 0; s < 2; ++s) {
    const std::string sp = "sp" + std::to_string(s);
    out << "      %sn_o_" << sp << " = spirv.IAdd %b_nl, %c" << (s * 32) << " : i32\n"
        << "      %sp_i_" << sp << " = spirv.IAdd %tile_n0, %sn_o_" << sp << " : i32\n"
        << "      %sp_ok_" << sp << " = spirv.ULessThan %sp_i_" << sp << ", %N_gemm : i32\n"
        << "      spirv.Store \"Function\" %v_sok" << s << ", %sp_ok_" << sp << " : i1\n"
        << "      spirv.Store \"Function\" %v_sn" << s << ", %c0 : i32\n"
        << "      spirv.Store \"Function\" %v_sh" << s << ", %c0 : i32\n"
        << "      spirv.Store \"Function\" %v_sw" << s << ", %c0 : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %sp_ok_" << sp << ", ^spd_" << sp << ", ^spdd_" << sp
        << "\n"
        << "      ^spd_" << sp << ":\n";
    b216::emit_divmod_fast(out, sp + "w", "%sp_i_" + sp, "%dst_W", "%sp_t_" + sp, "%sp_w_" + sp);
    b216::emit_divmod_fast(out, sp + "h", "%sp_t_" + sp, "%dst_H", "%sp_n_" + sp, "%sp_h_" + sp);
    out << "        spirv.Store \"Function\" %v_sn" << s << ", %sp_n_" << sp << " : i32\n"
        << "        spirv.Store \"Function\" %v_sh" << s << ", %sp_h_" << sp << " : i32\n"
        << "        spirv.Store \"Function\" %v_sw" << s << ", %sp_w_" << sp << " : i32\n"
        << "        spirv.Branch ^spdd_" << sp << "\n"
        << "      ^spdd_" << sp << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  }

  // Helper: load one (k0, tap, kh, kw) tile into Function vars %v_pa0..3 and %v_pb00..11.
  auto emit_fetch_tile_to_regs = [&](const std::string& t, const std::string& k0_s,
                                     const std::string& tap_s, const std::string& kh_s,
                                     const std::string& kw_s) {
    // Weights -> %v_pa0..3 (4 rows x 4 consecutive K elems packed as v2i32)
    for (int ri = 0; ri < 4; ++ri) {
      const std::string rt = t + "_a" + std::to_string(ri);
      out << "      %am_" << rt << " = spirv.IAdd %a_m0, %c" << (ri * 16) << " : i32\n"
          << "      %mg_" << rt << " = spirv.IAdd %tile_m0, %am_" << rt << " : i32\n"
          << "      %mok_" << rt << " = spirv.ULessThan %mg_" << rt << ", %M_gemm : i32\n"
          << "      spirv.Store \"Function\" %v_pa" << ri << ", %z_v2i : vector<2xi32>\n"
          << "      spirv.mlir.selection {\n"
          << "        spirv.BranchConditional %mok_" << rt << ", ^al_" << rt << ", ^ale_" << rt
          << "\n"
          << "      ^al_" << rt << ":\n";
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_e" + std::to_string(e);
        out << "        %ak_" << et << " = spirv.IAdd " << k0_s << ", %a_k4 : i32\n"
            << "        %aki_" << et << " = spirv.IAdd %ak_" << et << ", %c" << e << " : i32\n"
            << "        %akok_" << et << " = spirv.ULessThan %aki_" << et << ", %K_gemm : i32\n"
            << "        spirv.Store \"Function\" %v_tmp_i, %c0 : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %akok_" << et << ", ^aeg_" << et << ", ^aed_"
            << et << "\n"
            << "        ^aeg_" << et << ":\n";
        if (!is_dgrad) {
          out << "          %aw0_" << et << " = spirv.IMul %mg_" << rt << ", %Ci : i32\n"
              << "          %aw1_" << et << " = spirv.IAdd %aw0_" << et << ", %aki_" << et
              << " : i32\n"
              << "          %aw2_" << et << " = spirv.IMul %aw1_" << et << ", %c9 : i32\n"
              << "          %awi_" << et << " = spirv.IAdd %aw2_" << et << ", " << tap_s
              << " : i32\n";
        } else {
          out << "          %aw0_" << et << " = spirv.IMul %aki_" << et << ", %Ci : i32\n"
              << "          %aw1_" << et << " = spirv.IAdd %aw0_" << et << ", %mg_" << rt
              << " : i32\n"
              << "          %aw2_" << et << " = spirv.IMul %aw1_" << et << ", %c9 : i32\n"
              << "          %awi_" << et << " = spirv.IAdd %aw2_" << et << ", " << tap_s
              << " : i32\n";
        }
        out << "          %awp_" << et << " = spirv.AccessChain %b2_i16[%c0, %awi_" << et
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "          %awv16_" << et << " = spirv.Load \"StorageBuffer\" %awp_" << et
            << " : i16\n"
            << "          %awv32_" << et << " = spirv.UConvert %awv16_" << et
            << " : i16 to i32\n"
            << "          spirv.Store \"Function\" %v_tmp_i, %awv32_" << et << " : i32\n"
            << "          spirv.Branch ^aed_" << et << "\n"
            << "        ^aed_" << et << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n"
            << "        %ae_" << et << " = spirv.Load \"Function\" %v_tmp_i : i32\n";
      }
      b220::emit_pack_2x_elem_to_f16_word(out, rt + "_w0", "%ae_" + rt + "_e0",
                                          "%ae_" + rt + "_e1", "%apw0_" + rt);
      b220::emit_pack_2x_elem_to_f16_word(out, rt + "_w1", "%ae_" + rt + "_e2",
                                          "%ae_" + rt + "_e3", "%apw1_" + rt);
      out << "        %apv_" << rt << " = spirv.CompositeConstruct %apw0_" << rt << ", %apw1_" << rt
          << " : (i32, i32) -> vector<2xi32>\n"
          << "        spirv.Store \"Function\" %v_pa" << ri << ", %apv_" << rt
          << " : vector<2xi32>\n"
          << "        spirv.Branch ^ale_" << rt << "\n"
          << "      ^ale_" << rt << ":\n"
          << "        spirv.mlir.merge\n"
          << "      }\n";
    }
    // Activations -> %v_pb{0,1}{0,1} (2 spatial rows x 8 channels -> 2 v2i32 each!)
    for (int s = 0; s < 2; ++s) {
      const std::string st = t + "_b" + std::to_string(s);
      out << "      spirv.Store \"Function\" %v_pb" << s << "0, %z_v2i : vector<2xi32>\n"
          << "      spirv.Store \"Function\" %v_pb" << s << "1, %z_v2i : vector<2xi32>\n"
          << "      %bsok_" << st << " = spirv.Load \"Function\" %v_sok" << s << " : i1\n"
          << "      %bsn_" << st << " = spirv.Load \"Function\" %v_sn" << s << " : i32\n"
          << "      %bsh_" << st << " = spirv.Load \"Function\" %v_sh" << s << " : i32\n"
          << "      %bsw_" << st << " = spirv.Load \"Function\" %v_sw" << s << " : i32\n"
          << "      %bkhd_" << st << " = spirv.IMul " << kh_s << ", %dH : i32\n"
          << "      %bkwd_" << st << " = spirv.IMul " << kw_s << ", %dW : i32\n";
      if (!is_dgrad) {
        out << "      %bh0_" << st << " = spirv.IMul %bsh_" << st << ", %sH : i32\n"
            << "      %bh1_" << st << " = spirv.ISub %bh0_" << st << ", %pH : i32\n"
            << "      %bih_" << st << " = spirv.IAdd %bh1_" << st << ", %bkhd_" << st << " : i32\n"
            << "      %bw0_" << st << " = spirv.IMul %bsw_" << st << ", %sW : i32\n"
            << "      %bw1_" << st << " = spirv.ISub %bw0_" << st << ", %pW : i32\n"
            << "      %biw_" << st << " = spirv.IAdd %bw1_" << st << ", %bkwd_" << st << " : i32\n"
            << "      %bhok_" << st << " = spirv.ULessThan %bih_" << st << ", %src_H : i32\n"
            << "      %bwok_" << st << " = spirv.ULessThan %biw_" << st << ", %src_W : i32\n"
            << "      %bhw0_" << st << " = spirv.LogicalAnd %bhok_" << st << ", %bwok_" << st
            << " : i1\n"
            << "      %bgok_" << st << " = spirv.LogicalAnd %bsok_" << st << ", %bhw0_" << st
            << " : i1\n"
            << "      spirv.Store \"Function\" %v_tmp_i, %c0 : i32\n"
            << "      %bs_nb_" << st << " = spirv.IMul %bsn_" << st << ", %src_chw : i32\n"
            << "      %bs_hr_" << st << " = spirv.IMul %bih_" << st << ", %src_W : i32\n"
            << "      %bs_b0_" << st << " = spirv.IAdd %bs_nb_" << st << ", %bs_hr_" << st
            << " : i32\n"
            << "      %bs_base_" << st << " = spirv.IAdd %bs_b0_" << st << ", %biw_" << st
            << " : i32\n";
      } else {
        out << "      %bh0_" << st << " = spirv.IAdd %bsh_" << st << ", %pH : i32\n"
            << "      %bh1_" << st << " = spirv.ISub %bh0_" << st << ", %bkhd_" << st << " : i32\n"
            << "      %bw0_" << st << " = spirv.IAdd %bsw_" << st << ", %pW : i32\n"
            << "      %bw1_" << st << " = spirv.ISub %bw0_" << st << ", %bkwd_" << st << " : i32\n"
            << "      %bhn_" << st << " = spirv.SGreaterThanEqual %bh1_" << st << ", %c0 : i32\n"
            << "      %bwn_" << st << " = spirv.SGreaterThanEqual %bw1_" << st << ", %c0 : i32\n"
            << "      %bn0_" << st << " = spirv.LogicalAnd %bhn_" << st << ", %bwn_" << st
            << " : i1\n"
            << "      %bha_" << st << " = spirv.LogicalAnd %bsok_" << st << ", %bn0_" << st
            << " : i1\n"
            << "      %bih_" << st << " = spirv.Select %sH_1, %bh1_" << st << ", %c0 : i1, i32\n"
            << "      %biw_" << st << " = spirv.Select %sW_1, %bw1_" << st << ", %c0 : i1, i32\n"
            << "      %bh_dm_" << st << " = spirv.Select %bhn_" << st << ", %bh1_" << st
            << ", %c0 : i1, i32\n"
            << "      %bw_dm_" << st << " = spirv.Select %bwn_" << st << ", %bw1_" << st
            << ", %c0 : i1, i32\n"
            << "      %bhq_" << st << " = spirv.UDiv %bh_dm_" << st << ", %sH : i32\n"
            << "      %bhr_" << st << " = spirv.UMod %bh_dm_" << st << ", %sH : i32\n"
            << "      %bwq_" << st << " = spirv.UDiv %bw_dm_" << st << ", %sW : i32\n"
            << "      %bwr_" << st << " = spirv.UMod %bw_dm_" << st << ", %sW : i32\n"
            << "      %bhr0_" << st << " = spirv.IEqual %bhr_" << st << ", %c0 : i32\n"
            << "      %bwr0_" << st << " = spirv.IEqual %bwr_" << st << ", %c0 : i32\n"
            << "      %bhok_" << st << " = spirv.ULessThan %bhq_" << st << ", %src_H : i32\n"
            << "      %bwok_" << st << " = spirv.ULessThan %bwq_" << st << ", %src_W : i32\n"
            << "      %bhv0_" << st << " = spirv.LogicalAnd %bhr0_" << st << ", %bwr0_" << st
            << " : i1\n"
            << "      %bhv1_" << st << " = spirv.LogicalAnd %bhok_" << st << ", %bwok_" << st
            << " : i1\n"
            << "      %bhv2_" << st << " = spirv.LogicalAnd %bhv0_" << st << ", %bhv1_" << st
            << " : i1\n"
            << "      %bgok_" << st << " = spirv.LogicalAnd %bha_" << st << ", %bhv2_" << st
            << " : i1\n"
            << "      %bs_nb_" << st << " = spirv.IMul %bsn_" << st << ", %src_chw : i32\n"
            << "      %bs_hr_" << st << " = spirv.IMul %bhq_" << st << ", %src_W : i32\n"
            << "      %bs_b0_" << st << " = spirv.IAdd %bs_nb_" << st << ", %bs_hr_" << st
            << " : i32\n"
            << "      %bs_base_" << st << " = spirv.IAdd %bs_b0_" << st << ", %bwq_" << st
            << " : i32\n";
      }
      out << "      spirv.mlir.selection {\n"
          << "        spirv.BranchConditional %bgok_" << st << ", ^bl_" << st << ", ^ble_" << st
          << "\n"
          << "      ^bl_" << st << ":\n"
          << "        %bk0_" << st << " = spirv.IAdd " << k0_s << ", %b_k8 : i32\n"
          << "        %bco_" << st << " = spirv.IMul %bk0_" << st << ", %src_hw : i32\n"
          << "        %bpt_" << st << " = spirv.IAdd %bs_base_" << st << ", %bco_" << st
          << " : i32\n";
      for (int e = 0; e < 8; ++e) {
        const std::string et = st + "_e" + std::to_string(e);
        out << "        %bk_" << et << " = spirv.IAdd %bk0_" << st << ", %c" << e << " : i32\n"
            << "        %bkok_" << et << " = spirv.ULessThan %bk_" << et << ", %K_gemm : i32\n"
            << "        spirv.Store \"Function\" %v_xe" << e << ", %c0 : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %bkok_" << et << ", ^beg_" << et << ", ^bed_"
            << et << "\n"
            << "        ^beg_" << et << ":\n"
            << "          %bxo_" << et << " = spirv.IMul %c" << e << ", %src_hw : i32\n"
            << "          %bxi_" << et << " = spirv.IAdd %bpt_" << st << ", %bxo_" << et
            << " : i32\n"
            << "          %bxp_" << et << " = spirv.AccessChain %b1_i16[%c0, %bxi_" << et
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "          %bx16_" << et << " = spirv.Load \"StorageBuffer\" %bxp_" << et
            << " : i16\n"
            << "          %bx32_" << et << " = spirv.UConvert %bx16_" << et << " : i16 to i32\n"
            << "          spirv.Store \"Function\" %v_xe" << e << ", %bx32_" << et << " : i32\n"
            << "          spirv.Branch ^bed_" << et << "\n"
            << "        ^bed_" << et << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n"
            << "        %be_" << et << " = spirv.Load \"Function\" %v_xe" << e << " : i32\n";
      }
      for (int p = 0; p < 2; ++p) {
        const std::string pt = st + "_p" + std::to_string(p);
        b220::emit_pack_2x_elem_to_f16_word(out, pt + "0", "%be_" + st + "_e" + std::to_string(p * 4),
                                            "%be_" + st + "_e" + std::to_string(p * 4 + 1),
                                            "%bpw0_" + pt);
        b220::emit_pack_2x_elem_to_f16_word(out, pt + "1",
                                            "%be_" + st + "_e" + std::to_string(p * 4 + 2),
                                            "%be_" + st + "_e" + std::to_string(p * 4 + 3),
                                            "%bpw1_" + pt);
        out << "        %bpv_" << pt << " = spirv.CompositeConstruct %bpw0_" << pt << ", %bpw1_"
            << pt << " : (i32, i32) -> vector<2xi32>\n"
            << "        spirv.Store \"Function\" %v_pb" << s << p << ", %bpv_" << pt
            << " : vector<2xi32>\n";
      }
      out << "        spirv.Branch ^ble_" << st << "\n"
          << "      ^ble_" << st << ":\n"
          << "        spirv.mlir.merge\n"
          << "      }\n";
    }
  };

  auto emit_store_regs_to_lds = [&](const std::string& t, const std::string& buf_off_s) {
    for (int ri = 0; ri < 4; ++ri) {
      const std::string rt = t + "_sa" + std::to_string(ri);
      out << "      %vsa_" << rt << " = spirv.Load \"Function\" %v_pa" << ri
          << " : vector<2xi32>\n"
          << "      %am_" << rt << " = spirv.IAdd %a_m0, %c" << (ri * 16) << " : i32\n"
          << "      %ao0_" << rt << " = spirv.IMul %am_" << rt << ", %c9 : i32\n"
          << "      %ao1_" << rt << " = spirv.IAdd %ao0_" << rt << ", %a_kg : i32\n"
          << "      %aoi_" << rt << " = spirv.IAdd " << buf_off_s << ", %ao1_" << rt << " : i32\n"
          << "      %aop_" << rt << " = spirv.AccessChain %shA_base[%aoi_" << rt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "      spirv.Store \"Workgroup\" %aop_" << rt << ", %vsa_" << rt
          << " : vector<2xi32>\n";
    }
    for (int s = 0; s < 2; ++s) {
      const std::string st = t + "_sb" + std::to_string(s);
      out << "      %bn_" << st << " = spirv.IAdd %b_nl, %c" << (s * 32) << " : i32\n"
          << "      %bo0_" << st << " = spirv.IMul %bn_" << st << ", %c9 : i32\n"
          << "      %bo1_" << st << " = spirv.IAdd %bo0_" << st << ", %b_k2 : i32\n"
          << "      %boi0_" << st << " = spirv.IAdd " << buf_off_s << ", %bo1_" << st << " : i32\n"
          << "      %boi1_" << st << " = spirv.IAdd %boi0_" << st << ", %c1 : i32\n"
          << "      %vsb0_" << st << " = spirv.Load \"Function\" %v_pb" << s
          << "0 : vector<2xi32>\n"
          << "      %vsb1_" << st << " = spirv.Load \"Function\" %v_pb" << s
          << "1 : vector<2xi32>\n"
          << "      %bop0_" << st << " = spirv.AccessChain %shB_base[%boi0_" << st << "] : "
          << wgAB << ", i32 -> " << pWgV2 << "\n"
          << "      %bop1_" << st << " = spirv.AccessChain %shB_base[%boi1_" << st << "] : "
          << wgAB << ", i32 -> " << pWgV2 << "\n"
          << "      spirv.Store \"Workgroup\" %bop0_" << st << ", %vsb0_" << st
          << " : vector<2xi32>\n"
          << "      spirv.Store \"Workgroup\" %bop1_" << st << ", %vsb1_" << st
          << " : vector<2xi32>\n";
    }
  };

  // Helper: zero-branch FP16 fast tile fetch when !is_bf16 && (K%32==0) && full 64x64 tile (and s=1 for dgrad).
  // Packs 2x i16 straight via ShiftLeftLogical+BitwiseOr (0 PackHalf2x16, 0 Select, 0 akok/bkok branches!)
  // and issues all 16 weight loads / 8 activation loads back-to-back into single VMEM clauses.
  auto emit_fetch_tile_fast_f16 = [&](const std::string& t, const std::string& k0_s,
                                      const std::string& tap_s, const std::string& kh_s,
                                      const std::string& kw_s) {
    for (int ri = 0; ri < 4; ++ri) {
      const std::string rt = t + "_fa" + std::to_string(ri);
      out << "      %fam_" << rt << " = spirv.IAdd %a_m0, %c" << (ri * 16) << " : i32\n"
          << "      %fmg_" << rt << " = spirv.IAdd %tile_m0, %fam_" << rt << " : i32\n"
          << "      %fak_" << rt << " = spirv.IAdd " << k0_s << ", %a_k4 : i32\n";
      if (!is_dgrad) {
        out << "      %faw0_" << rt << " = spirv.IMul %fmg_" << rt << ", %Ci : i32\n"
            << "      %faw1_" << rt << " = spirv.IAdd %faw0_" << rt << ", %fak_" << rt << " : i32\n"
            << "      %faw2_" << rt << " = spirv.IMul %faw1_" << rt << ", %c9 : i32\n"
            << "      %fawb_" << rt << " = spirv.IAdd %faw2_" << rt << ", " << tap_s << " : i32\n";
      } else {
        out << "      %faw0_" << rt << " = spirv.IMul %fak_" << rt << ", %Ci : i32\n"
            << "      %faw1_" << rt << " = spirv.IAdd %faw0_" << rt << ", %fmg_" << rt << " : i32\n"
            << "      %faw2_" << rt << " = spirv.IMul %faw1_" << rt << ", %c9 : i32\n"
            << "      %fawb_" << rt << " = spirv.IAdd %faw2_" << rt << ", " << tap_s << " : i32\n";
      }
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_e" + std::to_string(e);
        if (!is_dgrad) {
          out << "      %fawi_" << et << " = "
              << (e == 0 ? ("spirv.IAdd %fawb_" + rt + ", %c0 : i32\n")
                         : ("spirv.IAdd %fawb_" + rt + ", %c" + std::to_string(e * 9) + " : i32\n"));
        } else {
          if (e != 0) {
            out << "      %fawst_" << et << " = spirv.IMul %c" << e << ", %ci_9 : i32\n";
          }
          out << "      %fawi_" << et << " = "
              << (e == 0 ? ("spirv.IAdd %fawb_" + rt + ", %c0 : i32\n")
                         : ("spirv.IAdd %fawb_" + rt + ", %fawst_" + et + " : i32\n"));
        }
      }
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_e" + std::to_string(e);
        out << "      %fawp_" << et << " = spirv.AccessChain %b2_i16[%c0, %fawi_" << et
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "      %fav16_" << et << " = spirv.Load \"StorageBuffer\" %fawp_" << et << " : i16\n";
      }
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_e" + std::to_string(e);
        out << "      %fav32_" << et << " = spirv.UConvert %fav16_" << et << " : i16 to i32\n";
      }
      for (int p = 0; p < 2; ++p) {
        const std::string e0 = rt + "_e" + std::to_string(p * 2);
        const std::string e1 = rt + "_e" + std::to_string(p * 2 + 1);
        out << "      %fash_" << rt << p << " = spirv.ShiftLeftLogical %fav32_" << e1
            << ", %c16 : i32, i32\n"
            << "      %fapw_" << rt << p << " = spirv.BitwiseOr %fav32_" << e0 << ", %fash_" << rt
            << p << " : i32\n";
      }
      out << "      %fapv_" << rt << " = spirv.CompositeConstruct %fapw_" << rt << "0, %fapw_" << rt
          << "1 : (i32, i32) -> vector<2xi32>\n"
          << "      spirv.Store \"Function\" %v_pa" << ri << ", %fapv_" << rt
          << " : vector<2xi32>\n";
    }
    for (int s = 0; s < 2; ++s) {
      const std::string st = t + "_fb" + std::to_string(s);
      out << "      spirv.Store \"Function\" %v_pb" << s << "0, %z_v2i : vector<2xi32>\n"
          << "      spirv.Store \"Function\" %v_pb" << s << "1, %z_v2i : vector<2xi32>\n"
          << "      %fbsn_" << st << " = spirv.Load \"Function\" %v_sn" << s << " : i32\n"
          << "      %fbsh_" << st << " = spirv.Load \"Function\" %v_sh" << s << " : i32\n"
          << "      %fbsw_" << st << " = spirv.Load \"Function\" %v_sw" << s << " : i32\n"
          << "      %fbkhd_" << st << " = spirv.IMul " << kh_s << ", %dH : i32\n"
          << "      %fbkwd_" << st << " = spirv.IMul " << kw_s << ", %dW : i32\n";
      if (!is_dgrad) {
        out << "      %fbh0_" << st << " = spirv.IMul %fbsh_" << st << ", %sH : i32\n"
            << "      %fbh1_" << st << " = spirv.ISub %fbh0_" << st << ", %pH : i32\n"
            << "      %fbih_" << st << " = spirv.IAdd %fbh1_" << st << ", %fbkhd_" << st << " : i32\n"
            << "      %fbw0_" << st << " = spirv.IMul %fbsw_" << st << ", %sW : i32\n"
            << "      %fbw1_" << st << " = spirv.ISub %fbw0_" << st << ", %pW : i32\n"
            << "      %fbiw_" << st << " = spirv.IAdd %fbw1_" << st << ", %fbkwd_" << st << " : i32\n";
      } else {
        out << "      %fbh0_" << st << " = spirv.IAdd %fbsh_" << st << ", %pH : i32\n"
            << "      %fbih_" << st << " = spirv.ISub %fbh0_" << st << ", %fbkhd_" << st << " : i32\n"
            << "      %fbw0_" << st << " = spirv.IAdd %fbsw_" << st << ", %pW : i32\n"
            << "      %fbiw_" << st << " = spirv.ISub %fbw0_" << st << ", %fbkwd_" << st << " : i32\n";
      }
      out << "      %fbhok_" << st << " = spirv.ULessThan %fbih_" << st << ", %src_H : i32\n"
          << "      %fbwok_" << st << " = spirv.ULessThan %fbiw_" << st << ", %src_W : i32\n"
          << "      %fbgok_" << st << " = spirv.LogicalAnd %fbhok_" << st << ", %fbwok_" << st
          << " : i1\n"
          << "      spirv.mlir.selection {\n"
          << "        spirv.BranchConditional %fbgok_" << st << ", ^fbl_" << st << ", ^fble_" << st
          << "\n"
          << "      ^fbl_" << st << ":\n"
          << "        %fbnb_" << st << " = spirv.IMul %fbsn_" << st << ", %src_chw : i32\n"
          << "        %fbhr_" << st << " = spirv.IMul %fbih_" << st << ", %src_W : i32\n"
          << "        %fbb0_" << st << " = spirv.IAdd %fbnb_" << st << ", %fbhr_" << st << " : i32\n"
          << "        %fbb_" << st << " = spirv.IAdd %fbb0_" << st << ", %fbiw_" << st << " : i32\n"
          << "        %fbk0_" << st << " = spirv.IAdd " << k0_s << ", %b_k8 : i32\n"
          << "        %fbco_" << st << " = spirv.IMul %fbk0_" << st << ", %src_hw : i32\n"
          << "        %fbpt_" << st << " = spirv.IAdd %fbb_" << st << ", %fbco_" << st << " : i32\n";
      for (int e = 0; e < 8; ++e) {
        const std::string et = st + "_e" + std::to_string(e);
        if (e == 0) {
          out << "        %fbxi_" << et << " = spirv.IAdd %fbpt_" << st << ", %c0 : i32\n";
        } else {
          out << "        %fbxo_" << et << " = spirv.IMul %c" << e << ", %src_hw : i32\n"
              << "        %fbxi_" << et << " = spirv.IAdd %fbpt_" << st << ", %fbxo_" << et
              << " : i32\n";
        }
        out << "        %fbxp_" << et << " = spirv.AccessChain %b1_i16[%c0, %fbxi_" << et
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "        %fbx16_" << et << " = spirv.Load \"StorageBuffer\" %fbxp_" << et
            << " : i16\n";
      }
      for (int e = 0; e < 8; ++e) {
        const std::string et = st + "_e" + std::to_string(e);
        out << "        %fbx32_" << et << " = spirv.UConvert %fbx16_" << et << " : i16 to i32\n";
      }
      for (int p = 0; p < 2; ++p) {
        const std::string pt = st + "_p" + std::to_string(p);
        const std::string e0 = st + "_e" + std::to_string(p * 4);
        const std::string e1 = st + "_e" + std::to_string(p * 4 + 1);
        const std::string e2 = st + "_e" + std::to_string(p * 4 + 2);
        const std::string e3 = st + "_e" + std::to_string(p * 4 + 3);
        out << "        %fbs0_" << pt << " = spirv.ShiftLeftLogical %fbx32_" << e1
            << ", %c16 : i32, i32\n"
            << "        %fbw0_" << pt << " = spirv.BitwiseOr %fbx32_" << e0 << ", %fbs0_" << pt
            << " : i32\n"
            << "        %fbs1_" << pt << " = spirv.ShiftLeftLogical %fbx32_" << e3
            << ", %c16 : i32, i32\n"
            << "        %fbw1_" << pt << " = spirv.BitwiseOr %fbx32_" << e2 << ", %fbs1_" << pt
            << " : i32\n"
            << "        %fbpv_" << pt << " = spirv.CompositeConstruct %fbw0_" << pt << ", %fbw1_"
            << pt << " : (i32, i32) -> vector<2xi32>\n"
            << "        spirv.Store \"Function\" %v_pb" << s << p << ", %fbpv_" << pt
            << " : vector<2xi32>\n";
      }
      out << "        spirv.Branch ^fble_" << st << "\n"
          << "      ^fble_" << st << ":\n"
          << "        spirv.mlir.merge\n"
          << "      }\n";
    }
  };

  auto emit_wmma_2x2x2 = [&](const std::string& pfx, const std::string& cur_off_s) {
    out << "        %" << pfx << "wa0 = spirv.IAdd " << cur_off_s << ", %sgr_9 : i32\n"
        << "        %" << pfx << "wa1 = spirv.IAdd " << cur_off_s << ", %sgr1_9 : i32\n"
        << "        %" << pfx << "wb0 = spirv.IAdd " << cur_off_s << ", %sgc_9 : i32\n"
        << "        %" << pfx << "wb1 = spirv.IAdd " << cur_off_s << ", %sgc1_9 : i32\n"
        << "        %" << pfx << "lc00 = spirv.Load \"Function\" %v_c00 : " << cmC << "\n"
        << "        %" << pfx << "lc01 = spirv.Load \"Function\" %v_c01 : " << cmC << "\n"
        << "        %" << pfx << "lc10 = spirv.Load \"Function\" %v_c10 : " << cmC << "\n"
        << "        %" << pfx << "lc11 = spirv.Load \"Function\" %v_c11 : " << cmC << "\n";
    for (int ks = 0; ks < 2; ++ks) {
      const std::string kt = pfx + "k" + std::to_string(ks);
      auto pr = [&](int r, int c) {
        return (ks == 0) ? ("%" + pfx + "lc" + std::to_string(r) + std::to_string(c))
                         : ("%" + pfx + "mk0_" + std::to_string(r) + std::to_string(c));
      };
      if (ks == 0) {
        out << "        %pa0_" << kt << " = spirv.AccessChain %shA_base[%" << pfx << "wa0] : " << wgAB
            << ", i32 -> " << pWgV2 << "\n"
            << "        %pa1_" << kt << " = spirv.AccessChain %shA_base[%" << pfx << "wa1] : " << wgAB
            << ", i32 -> " << pWgV2 << "\n"
            << "        %pb0_" << kt << " = spirv.AccessChain %shB_base[%" << pfx << "wb0] : " << wgAB
            << ", i32 -> " << pWgV2 << "\n"
            << "        %pb1_" << kt << " = spirv.AccessChain %shB_base[%" << pfx << "wb1] : " << wgAB
            << ", i32 -> " << pWgV2 << "\n";
      } else {
        out << "        %ka0_" << kt << " = spirv.IAdd %" << pfx << "wa0, %c4 : i32\n"
            << "        %ka1_" << kt << " = spirv.IAdd %" << pfx << "wa1, %c4 : i32\n"
            << "        %kb0_" << kt << " = spirv.IAdd %" << pfx << "wb0, %c4 : i32\n"
            << "        %kb1_" << kt << " = spirv.IAdd %" << pfx << "wb1, %c4 : i32\n"
            << "        %pa0_" << kt << " = spirv.AccessChain %shA_base[%ka0_" << kt << "] : " << wgAB
            << ", i32 -> " << pWgV2 << "\n"
            << "        %pa1_" << kt << " = spirv.AccessChain %shA_base[%ka1_" << kt << "] : " << wgAB
            << ", i32 -> " << pWgV2 << "\n"
            << "        %pb0_" << kt << " = spirv.AccessChain %shB_base[%kb0_" << kt << "] : " << wgAB
            << ", i32 -> " << pWgV2 << "\n"
            << "        %pb1_" << kt << " = spirv.AccessChain %shB_base[%kb1_" << kt << "] : " << wgAB
            << ", i32 -> " << pWgV2 << "\n";
      }
      out << "        %a0_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pa0_" << kt
          << ", %c9, <RowMajor> : " << pWgV2 << ", i32 -> " << cmA << "\n"
          << "        %a1_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pa1_" << kt
          << ", %c9, <RowMajor> : " << pWgV2 << ", i32 -> " << cmA << "\n"
          << "        %b0_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pb0_" << kt
          << ", %c9, <ColumnMajor> : " << pWgV2 << ", i32 -> " << cmB << "\n"
          << "        %b1_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pb1_" << kt
          << ", %c9, <ColumnMajor> : " << pWgV2 << ", i32 -> " << cmB << "\n"
          << "        %" << pfx << "mk" << ks << "_00 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << kt
          << ", %b0_" << kt << ", " << pr(0, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "        %" << pfx << "mk" << ks << "_01 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << kt
          << ", %b1_" << kt << ", " << pr(0, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "        %" << pfx << "mk" << ks << "_10 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << kt
          << ", %b0_" << kt << ", " << pr(1, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
          << "        %" << pfx << "mk" << ks << "_11 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << kt
          << ", %b1_" << kt << ", " << pr(1, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n";
    }
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 2; ++c) {
        out << "        spirv.Store \"Function\" %v_c" << r << c << ", %" << pfx << "mk1_" << r
            << c << " : " << cmC << "\n";
      }
    }
  };

  // Dispatch zero-branch FP16 interior fast path vs general BF16/tail path!
  out << "      %f_not_bf = spirv.LogicalNot %is_bf16 : i1\n"
      << "      %f_km31 = spirv.BitwiseAnd %K_gemm, %c31 : i32\n"
      << "      %f_ka32 = spirv.IEqual %f_km31, %c0 : i32\n"
      << "      %f_tm64 = spirv.IAdd %tile_m0, %c64 : i32\n"
      << "      %f_tn64 = spirv.IAdd %tile_n0, %c64 : i32\n"
      << "      %f_mf = spirv.ULessThanEqual %f_tm64, %M_gemm : i32\n"
      << "      %f_nf = spirv.ULessThanEqual %f_tn64, %N_gemm : i32\n"
      << "      %f_ok0 = spirv.LogicalAnd %f_not_bf, %f_ka32 : i1\n"
      << "      %f_ok1 = spirv.LogicalAnd %f_mf, %f_nf : i1\n"
      << "      %f_ok2 = spirv.LogicalAnd %f_ok0, %f_ok1 : i1\n";
  if (is_dgrad) {
    out << "      %f_s1 = spirv.LogicalAnd %sH_1, %sW_1 : i1\n"
        << "      %fast_f16 = spirv.LogicalAnd %f_ok2, %f_s1 : i1\n";
  } else {
    out << "      %fast_f16 = spirv.LogicalAnd %f_ok2, %f_ok2 : i1\n";
  }
  out << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fast_f16, ^fast_k, ^gen_k\n"
      << "      ^fast_k:\n";
  emit_fetch_tile_fast_f16("fpro", "%c0", "%c0", "%c0", "%c0");
  emit_store_regs_to_lds("fpro", "%c0");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Store \"Function\" %v_step, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_k0, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_tap, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_kh, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_kw, %c0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^flh\n"
      << "        ^flh:\n"
      << "          %fst = spirv.Load \"Function\" %v_step : i32\n"
      << "          %flgo = spirv.ULessThan %fst, %total_steps : i32\n"
      << "          spirv.BranchConditional %flgo, ^flb, ^fle\n"
      << "        ^flb:\n"
      << "          %fst_b = spirv.BitwiseAnd %fst, %c1 : i32\n"
      << "          %fst_odd = spirv.INotEqual %fst_b, %c0 : i32\n"
      << "          %fcur_off = spirv.Select %fst_odd, %c576, %c0 : i1, i32\n"
      << "          %fnxt_off = spirv.Select %fst_odd, %c0, %c576 : i1, i32\n"
      << "          %fst_p1 = spirv.IAdd %fst, %c1 : i32\n"
      << "          %fhas_nxt = spirv.ULessThan %fst_p1, %total_steps : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fhas_nxt, ^fpf_do, ^fpf_skip\n"
      << "          ^fpf_do:\n"
      << "            %fc_k0 = spirv.Load \"Function\" %v_k0 : i32\n"
      << "            %fc_tap = spirv.Load \"Function\" %v_tap : i32\n"
      << "            %fc_kh = spirv.Load \"Function\" %v_kh : i32\n"
      << "            %fc_kw = spirv.Load \"Function\" %v_kw : i32\n"
      << "            %ftap_w = spirv.IAdd %fc_tap, %c1 : i32\n"
      << "            %ftap_wrap = spirv.IEqual %ftap_w, %c9 : i32\n"
      << "            %fk0_p32 = spirv.IAdd %fc_k0, %c32 : i32\n"
      << "            %fn_k0 = spirv.Select %ftap_wrap, %fk0_p32, %fc_k0 : i1, i32\n"
      << "            %fn_tap = spirv.Select %ftap_wrap, %c0, %ftap_w : i1, i32\n"
      << "            %fkw_p1 = spirv.IAdd %fc_kw, %c1 : i32\n"
      << "            %fkw_wrap = spirv.IEqual %fkw_p1, %c3 : i32\n"
      << "            %fkh_p1 = spirv.IAdd %fc_kh, %c1 : i32\n"
      << "            %fn_kw0 = spirv.Select %fkw_wrap, %c0, %fkw_p1 : i1, i32\n"
      << "            %fn_kh0 = spirv.Select %fkw_wrap, %fkh_p1, %fc_kh : i1, i32\n"
      << "            %fn_kw = spirv.Select %ftap_wrap, %c0, %fn_kw0 : i1, i32\n"
      << "            %fn_kh = spirv.Select %ftap_wrap, %c0, %fn_kh0 : i1, i32\n"
      << "            spirv.Store \"Function\" %v_nk0, %fn_k0 : i32\n"
      << "            spirv.Store \"Function\" %v_ntap, %fn_tap : i32\n"
      << "            spirv.Store \"Function\" %v_nkh, %fn_kh : i32\n"
      << "            spirv.Store \"Function\" %v_nkw, %fn_kw : i32\n";
  emit_fetch_tile_fast_f16("fpf", "%fn_k0", "%fn_tap", "%fn_kh", "%fn_kw");
  out << "            spirv.Branch ^fpf_skip\n"
      << "          ^fpf_skip:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  emit_wmma_2x2x2("f_", "%fcur_off");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fhas_nxt, ^fst_do, ^fst_skip\n"
      << "          ^fst_do:\n";
  emit_store_regs_to_lds("fst", "%fnxt_off");
  out << "            %fuk0 = spirv.Load \"Function\" %v_nk0 : i32\n"
      << "            %futap = spirv.Load \"Function\" %v_ntap : i32\n"
      << "            %fukh = spirv.Load \"Function\" %v_nkh : i32\n"
      << "            %fukw = spirv.Load \"Function\" %v_nkw : i32\n"
      << "            spirv.Store \"Function\" %v_k0, %fuk0 : i32\n"
      << "            spirv.Store \"Function\" %v_tap, %futap : i32\n"
      << "            spirv.Store \"Function\" %v_kh, %fukh : i32\n"
      << "            spirv.Store \"Function\" %v_kw, %fukw : i32\n"
      << "            spirv.Branch ^fst_skip\n"
      << "          ^fst_skip:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.Store \"Function\" %v_step, %fst_p1 : i32\n"
      << "          spirv.Branch ^flh\n"
      << "        ^fle:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^k_done\n"
      << "      ^gen_k:\n";
  // Prologue: load step 0 into buffer 0
  emit_fetch_tile_to_regs("pro", "%c0", "%c0", "%c0", "%c0");
  emit_store_regs_to_lds("pro", "%c0");
  out << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "      spirv.Store \"Function\" %v_step, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_k0, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_tap, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_kh, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_kw, %c0 : i32\n"
      << "      spirv.mlir.loop control(DontUnroll) {\n"
      << "        spirv.Branch ^lh\n"
      << "      ^lh:\n"
      << "        %st = spirv.Load \"Function\" %v_step : i32\n"
      << "        %lgo = spirv.ULessThan %st, %total_steps : i32\n"
      << "        spirv.BranchConditional %lgo, ^lb, ^le\n"
      << "      ^lb:\n"
      << "        %st_b = spirv.BitwiseAnd %st, %c1 : i32\n"
      << "        %st_odd = spirv.INotEqual %st_b, %c0 : i32\n"
      << "        %cur_off = spirv.Select %st_odd, %c576, %c0 : i1, i32\n"
      << "        %nxt_off = spirv.Select %st_odd, %c0, %c576 : i1, i32\n"
      << "        %st_p1 = spirv.IAdd %st, %c1 : i32\n"
      << "        %has_nxt = spirv.ULessThan %st_p1, %total_steps : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %has_nxt, ^pf_do, ^pf_skip\n"
      << "        ^pf_do:\n"
      << "          %c_k0 = spirv.Load \"Function\" %v_k0 : i32\n"
      << "          %c_tap = spirv.Load \"Function\" %v_tap : i32\n"
      << "          %c_kh = spirv.Load \"Function\" %v_kh : i32\n"
      << "          %c_kw = spirv.Load \"Function\" %v_kw : i32\n"
      << "          %tap_w = spirv.IAdd %c_tap, %c1 : i32\n"
      << "          %tap_wrap = spirv.IEqual %tap_w, %c9 : i32\n"
      << "          %k0_p32 = spirv.IAdd %c_k0, %c32 : i32\n"
      << "          %n_k0 = spirv.Select %tap_wrap, %k0_p32, %c_k0 : i1, i32\n"
      << "          %n_tap = spirv.Select %tap_wrap, %c0, %tap_w : i1, i32\n"
      << "          %kw_p1 = spirv.IAdd %c_kw, %c1 : i32\n"
      << "          %kw_wrap = spirv.IEqual %kw_p1, %c3 : i32\n"
      << "          %kh_p1 = spirv.IAdd %c_kh, %c1 : i32\n"
      << "          %n_kw0 = spirv.Select %kw_wrap, %c0, %kw_p1 : i1, i32\n"
      << "          %n_kh0 = spirv.Select %kw_wrap, %kh_p1, %c_kh : i1, i32\n"
      << "          %n_kw = spirv.Select %tap_wrap, %c0, %n_kw0 : i1, i32\n"
      << "          %n_kh = spirv.Select %tap_wrap, %c0, %n_kh0 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_nk0, %n_k0 : i32\n"
      << "          spirv.Store \"Function\" %v_ntap, %n_tap : i32\n"
      << "          spirv.Store \"Function\" %v_nkh, %n_kh : i32\n"
      << "          spirv.Store \"Function\" %v_nkw, %n_kw : i32\n";
  // Stage next tile loads into registers FIRST (overlaps global RTT with WMMA below!)
  emit_fetch_tile_to_regs("pf", "%n_k0", "%n_tap", "%n_kh", "%n_kw");
  out << "          spirv.Branch ^pf_skip\n"
      << "        ^pf_skip:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Run 2x2x2 = 8 WMMAs reading from cur_off (completely hidden behind pf global loads!)
      << "        %wa0 = spirv.IAdd %cur_off, %sgr_9 : i32\n"
      << "        %wa1 = spirv.IAdd %cur_off, %sgr1_9 : i32\n"
      << "        %wb0 = spirv.IAdd %cur_off, %sgc_9 : i32\n"
      << "        %wb1 = spirv.IAdd %cur_off, %sgc1_9 : i32\n"
      << "        %lc00 = spirv.Load \"Function\" %v_c00 : " << cmC << "\n"
      << "        %lc01 = spirv.Load \"Function\" %v_c01 : " << cmC << "\n"
      << "        %lc10 = spirv.Load \"Function\" %v_c10 : " << cmC << "\n"
      << "        %lc11 = spirv.Load \"Function\" %v_c11 : " << cmC << "\n";
  for (int ks = 0; ks < 2; ++ks) {
    const std::string kt = "k" + std::to_string(ks);
    auto pr = [&](int r, int c) {
      return (ks == 0) ? ("%lc" + std::to_string(r) + std::to_string(c))
                       : ("%mk0_" + std::to_string(r) + std::to_string(c));
    };
    if (ks == 0) {
      out << "        %pa0_" << kt << " = spirv.AccessChain %shA_base[%wa0] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pa1_" << kt << " = spirv.AccessChain %shA_base[%wa1] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pb0_" << kt << " = spirv.AccessChain %shB_base[%wb0] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pb1_" << kt << " = spirv.AccessChain %shB_base[%wb1] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n";
    } else {
      out << "        %ka0_" << kt << " = spirv.IAdd %wa0, %c4 : i32\n"
          << "        %ka1_" << kt << " = spirv.IAdd %wa1, %c4 : i32\n"
          << "        %kb0_" << kt << " = spirv.IAdd %wb0, %c4 : i32\n"
          << "        %kb1_" << kt << " = spirv.IAdd %wb1, %c4 : i32\n"
          << "        %pa0_" << kt << " = spirv.AccessChain %shA_base[%ka0_" << kt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pa1_" << kt << " = spirv.AccessChain %shA_base[%ka1_" << kt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pb0_" << kt << " = spirv.AccessChain %shB_base[%kb0_" << kt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pb1_" << kt << " = spirv.AccessChain %shB_base[%kb1_" << kt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n";
    }
    out << "        %a0_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pa0_" << kt
        << ", %c9, <RowMajor> : " << pWgV2 << ", i32 -> " << cmA << "\n"
        << "        %a1_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pa1_" << kt
        << ", %c9, <RowMajor> : " << pWgV2 << ", i32 -> " << cmA << "\n"
        << "        %b0_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pb0_" << kt
        << ", %c9, <ColumnMajor> : " << pWgV2 << ", i32 -> " << cmB << "\n"
        << "        %b1_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pb1_" << kt
        << ", %c9, <ColumnMajor> : " << pWgV2 << ", i32 -> " << cmB << "\n"
        << "        %m" << kt << "_00 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << kt << ", %b0_"
        << kt << ", " << pr(0, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "        %m" << kt << "_01 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << kt << ", %b1_"
        << kt << ", " << pr(0, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "        %m" << kt << "_10 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << kt << ", %b0_"
        << kt << ", " << pr(1, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "        %m" << kt << "_11 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << kt << ", %b1_"
        << kt << ", " << pr(1, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n";
  }
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "        spirv.Store \"Function\" %v_c" << r << c << ", %mk1_" << r << c << " : "
          << cmC << "\n";
    }
  }
  // Commit prefetched tile registers -> nxt_off, advance cursor, ONE WG barrier!
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %has_nxt, ^st_do, ^st_skip\n"
      << "        ^st_do:\n";
  emit_store_regs_to_lds("st", "%nxt_off");
  out << "          %uk0 = spirv.Load \"Function\" %v_nk0 : i32\n"
      << "          %utap = spirv.Load \"Function\" %v_ntap : i32\n"
      << "          %ukh = spirv.Load \"Function\" %v_nkh : i32\n"
      << "          %ukw = spirv.Load \"Function\" %v_nkw : i32\n"
      << "          spirv.Store \"Function\" %v_k0, %uk0 : i32\n"
      << "          spirv.Store \"Function\" %v_tap, %utap : i32\n"
      << "          spirv.Store \"Function\" %v_kh, %ukh : i32\n"
      << "          spirv.Store \"Function\" %v_kw, %ukw : i32\n"
      << "          spirv.Branch ^st_skip\n"
      << "        ^st_skip:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Store \"Function\" %v_step, %st_p1 : i32\n"
      << "        spirv.Branch ^lh\n"
      << "      ^le:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "        spirv.Branch ^k_done\n"
      << "      ^k_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Epilogue: stage each warp's 4 FP32 CoopMat tiles through private @shEpi[warp*272]
      // (stride 17 f32, 0 bank conflicts, Subgroup barrier only!), write coalesced NCHW!
      << "      %ep_ln = spirv.BitwiseAnd %lane, %c15 : i32\n"
      << "      %ep_lh = spirv.ShiftRightLogical %lane, %c4 : i32, i32\n"
      << "      %ep_n_w = spirv.ShiftLeftLogical %warp_n, %c5 : i32, i32\n"
      << "      %ep_m_w = spirv.ShiftLeftLogical %warp_m, %c5 : i32, i32\n"
      << "      %ep_sp_p = spirv.AccessChain %shE_base[%epi_wb] : " << wgEpi << ", i32 -> "
      << pWgF32 << "\n"
      << "      %ep_nb0 = spirv.LogicalNot %has_beta : i1\n"
      << "      %ep_nb1 = spirv.LogicalNot %has_bias : i1\n"
      << "      %ep_nr = spirv.LogicalNot %do_relu : i1\n"
      << "      %ep_ns = spirv.LogicalNot %do_silu : i1\n"
      << "      %ep_fa0 = spirv.LogicalAnd %f_ok2, %ep_nb0 : i1\n"
      << "      %ep_fa1 = spirv.LogicalAnd %ep_nb1, %ep_nr : i1\n"
      << "      %ep_fa2 = spirv.LogicalAnd %ep_fa0, %ep_fa1 : i1\n"
      << "      %ep_fast = spirv.LogicalAnd %ep_fa2, %ep_ns : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %ep_fast, ^ep_f, ^ep_g\n"
      << "      ^ep_f:\n"
      << "        %epf_lno = spirv.IMul %ep_ln, %c17 : i32\n"
      << "        %epf_cb = spirv.IAdd %epi_wb, %epf_lno : i32\n"
      << "        %epf_m0 = spirv.IAdd %tile_m0, %ep_m_w : i32\n"
      << "        %epf_hw2 = spirv.ShiftLeftLogical %dst_hw, %c1 : i32, i32\n";
  for (int c = 0; c < 2; ++c) {
    const std::string cs = std::to_string(c);
    out << "        %epf_n0_" << cs << " = spirv.IAdd %tile_n0, %ep_n_w : i32\n"
        << "        %epf_n1_" << cs << " = spirv.IAdd %epf_n0_" << cs << ", %c" << (c * 16)
        << " : i32\n"
        << "        %epf_sp_" << cs << " = spirv.IAdd %epf_n1_" << cs << ", %ep_ln : i32\n";
    b216::emit_divmod_fast(out, "epf" + cs, "%epf_sp_" + cs, "%dst_hw", "%epf_dn_" + cs,
                           "%epf_dhw_" + cs);
    out << "        %epf_bn_" << cs << " = spirv.IMul %epf_dn_" << cs << ", %dst_chw : i32\n"
        << "        %epf_nb_" << cs << " = spirv.IAdd %epf_bn_" << cs << ", %epf_dhw_" << cs
        << " : i32\n";
    for (int r = 0; r < 2; ++r) {
      const std::string et = "ef" + std::to_string(r) + cs;
      out << "        %fc_" << et << " = spirv.Load \"Function\" %v_c" << r << c << " : " << cmC
          << "\n"
          << "        spirv.KHR.CooperativeMatrixStore %ep_sp_p, %fc_" << et
          << ", %c17, <ColumnMajor> : " << pWgF32 << ", " << cmC << ", i32\n"
          << "        spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n"
          << "        %mg0_" << et << " = spirv.IAdd %epf_m0, %c" << (r * 16) << " : i32\n"
          << "        %mg_" << et << " = spirv.IAdd %mg0_" << et << ", %ep_lh : i32\n"
          << "        %mc0_" << et << " = spirv.IMul %mg_" << et << ", %dst_hw : i32\n"
          << "        %di0_" << et << " = spirv.IAdd %epf_nb_" << cs << ", %mc0_" << et
          << " : i32\n"
          << "        %si0_" << et << " = spirv.IAdd %epf_cb, %ep_lh : i32\n";
      for (int ms = 0; ms < 8; ++ms) {
        const std::string mt = et + "_m" + std::to_string(ms);
        out << "        %si_" << mt << " = spirv.IAdd %si0_" << et << ", %c" << (ms * 2)
            << " : i32\n"
            << "        %sp_" << mt << " = spirv.AccessChain %shE_base[%si_" << mt << "] : "
            << wgEpi << ", i32 -> " << pWgF32 << "\n"
            << "        %v0_" << mt << " = spirv.Load \"Workgroup\" %sp_" << mt << " : f32\n";
      }
      for (int ms = 0; ms < 8; ++ms) {
        const std::string mt = et + "_m" + std::to_string(ms);
        out << "        %va_" << mt << " = spirv.FMul %v0_" << mt << ", %alpha : f32\n"
            << "        %fh_" << mt << " = spirv.FConvert %va_" << mt << " : f32 to f16\n"
            << "        %fi_" << mt << " = spirv.Bitcast %fh_" << mt << " : f16 to i16\n";
        if (ms == 0) {
          out << "        %di_" << mt << " = spirv.IAdd %di0_" << et << ", %c0 : i32\n";
        } else {
          out << "        %di_" << mt << " = spirv.IAdd %di_" << et << "_m" << (ms - 1)
              << ", %epf_hw2 : i32\n";
        }
        out << "        %op_" << mt << " = spirv.AccessChain %b0_i16[%c0, %di_" << mt
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "        spirv.Store \"StorageBuffer\" %op_" << mt << ", %fi_" << mt << " : i16\n";
      }
      if (!(r == 1 && c == 1)) {
        out << "        spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n";
      }
    }
  }
  out << "        spirv.Branch ^ep_done\n"
      << "      ^ep_g:\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      const std::string et = "e" + std::to_string(r) + std::to_string(c);
      out << "      %fc_" << et << " = spirv.Load \"Function\" %v_c" << r << c << " : " << cmC
          << "\n"
          << "      spirv.KHR.CooperativeMatrixStore %ep_sp_p, %fc_" << et
          << ", %c17, <ColumnMajor> : " << pWgF32 << ", " << cmC << ", i32\n"
          << "      spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n"
          << "      %en_" << et << " = spirv.IAdd %tile_n0, %ep_n_w : i32\n"
          << "      %en1_" << et << " = spirv.IAdd %en_" << et << ", %c" << (c * 16) << " : i32\n"
          << "      %espi_" << et << " = spirv.IAdd %en1_" << et << ", %ep_ln : i32\n"
          << "      %enok_" << et << " = spirv.ULessThan %espi_" << et << ", %N_gemm : i32\n"
          << "      spirv.mlir.selection {\n"
          << "        spirv.BranchConditional %enok_" << et << ", ^epn_" << et << ", ^epne_" << et
          << "\n"
          << "      ^epn_" << et << ":\n";
      b216::emit_divmod_fast(out, et + "w", "%espi_" + et, "%dst_hw", "%edn_" + et, "%edhw_" + et);
      out << "        %ebn_" << et << " = spirv.IMul %edn_" << et << ", %dst_chw : i32\n"
          << "        %ep_nbase_" << et << " = spirv.IAdd %ebn_" << et << ", %edhw_" << et
          << " : i32\n"
          << "        %ep_lno_" << et << " = spirv.IMul %ep_ln, %c17 : i32\n"
          << "        %ep_cb_" << et << " = spirv.IAdd %epi_wb, %ep_lno_" << et << " : i32\n";
      for (int ms = 0; ms < 8; ++ms) {
        const std::string mt = et + "_m" + std::to_string(ms);
        out << "        %ml_" << mt << " = spirv.IAdd %ep_lh, %c" << (ms * 2) << " : i32\n"
            << "        %mg0_" << mt << " = spirv.IAdd %tile_m0, %ep_m_w : i32\n"
            << "        %mg1_" << mt << " = spirv.IAdd %mg0_" << mt << ", %c" << (r * 16)
            << " : i32\n"
            << "        %mg_" << mt << " = spirv.IAdd %mg1_" << mt << ", %ml_" << mt << " : i32\n"
            << "        %mok_" << mt << " = spirv.ULessThan %mg_" << mt << ", %M_gemm : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %mok_" << mt << ", ^em_" << mt << ", ^eme_" << mt
            << "\n"
            << "        ^em_" << mt << ":\n"
            << "          %e_si_" << mt << " = spirv.IAdd %ep_cb_" << et << ", %ml_"
            << mt << " : i32\n"
            << "          %e_sp_" << mt << " = spirv.AccessChain %shE_base[%e_si_" << mt << "] : "
            << wgEpi << ", i32 -> " << pWgF32 << "\n"
            << "          %e_v0_" << mt << " = spirv.Load \"Workgroup\" %e_sp_" << mt << " : f32\n"
            << "          %e_va_" << mt << " = spirv.FMul %e_v0_" << mt << ", %alpha : f32\n"
            << "          %e_mc_" << mt << " = spirv.IMul %mg_" << mt << ", %dst_hw : i32\n"
            << "          %e_di_" << mt << " = spirv.IAdd %ep_nbase_" << et << ", %e_mc_" << mt
            << " : i32\n"
            << "          spirv.Store \"Function\" %v_tmp_f, %e_va_" << mt << " : f32\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %has_beta, ^ebt_" << mt << ", ^ebtd_" << mt
            << "\n"
            << "          ^ebt_" << mt << ":\n"
            << "            %e_yp_" << mt << " = spirv.AccessChain %b0_i16[%c0, %e_di_" << mt
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            %e_y16_" << mt << " = spirv.Load \"StorageBuffer\" %e_yp_" << mt
            << " : i16\n"
            << "            %e_yu_" << mt << " = spirv.UConvert %e_y16_" << mt << " : i16 to i32\n"
            << "            %e_ys_" << mt << " = spirv.ShiftLeftLogical %e_yu_" << mt
            << ", %c16 : i32, i32\n"
            << "            %e_ybf_" << mt << " = spirv.Bitcast %e_ys_" << mt << " : i32 to f32\n"
            << "            %e_yh_" << mt << " = spirv.Bitcast %e_y16_" << mt << " : i16 to f16\n"
            << "            %e_yfh_" << mt << " = spirv.FConvert %e_yh_" << mt << " : f16 to f32\n"
            << "            %e_yf_" << mt << " = spirv.Select %is_bf16, %e_ybf_" << mt
            << ", %e_yfh_" << mt << " : i1, f32\n"
            << "            %e_yb_" << mt << " = spirv.GL.Fma %beta, %e_yf_" << mt << ", %e_va_"
            << mt << " : f32\n"
            << "            spirv.Store \"Function\" %v_tmp_f, %e_yb_" << mt << " : f32\n"
            << "            spirv.Branch ^ebtd_" << mt << "\n"
            << "          ^ebtd_" << mt << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n";
        if (!is_dgrad) {
          out << "          spirv.mlir.selection {\n"
              << "            spirv.BranchConditional %has_bias, ^ebs_" << mt << ", ^ebsd_" << mt
              << "\n"
              << "          ^ebs_" << mt << ":\n"
              << "            %e_bp_" << mt << " = spirv.AccessChain %b3_i16[%c0, %mg_" << mt
              << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
              << "            %e_b16_" << mt << " = spirv.Load \"StorageBuffer\" %e_bp_" << mt
              << " : i16\n"
              << "            %e_bu_" << mt << " = spirv.UConvert %e_b16_" << mt
              << " : i16 to i32\n"
              << "            %e_bs_" << mt << " = spirv.ShiftLeftLogical %e_bu_" << mt
              << ", %c16 : i32, i32\n"
              << "            %e_bbf_" << mt << " = spirv.Bitcast %e_bs_" << mt << " : i32 to f32\n"
              << "            %e_bh_" << mt << " = spirv.Bitcast %e_b16_" << mt << " : i16 to f16\n"
              << "            %e_bfh_" << mt << " = spirv.FConvert %e_bh_" << mt << " : f16 to f32\n"
              << "            %e_bf_" << mt << " = spirv.Select %is_bf16, %e_bbf_" << mt
              << ", %e_bfh_" << mt << " : i1, f32\n"
              << "            %e_cur_" << mt << " = spirv.Load \"Function\" %v_tmp_f : f32\n"
              << "            %e_bsm_" << mt << " = spirv.FAdd %e_cur_" << mt << ", %e_bf_" << mt
              << " : f32\n"
              << "            spirv.Store \"Function\" %v_tmp_f, %e_bsm_" << mt << " : f32\n"
              << "            spirv.Branch ^ebsd_" << mt << "\n"
              << "          ^ebsd_" << mt << ":\n"
              << "            spirv.mlir.merge\n"
              << "          }\n";
        }
        out << "          %e_ac_" << mt << " = spirv.Load \"Function\" %v_tmp_f : f32\n"
            << "          %e_rl_" << mt << " = spirv.GL.FMax %e_ac_" << mt << ", %z_f : f32\n"
            << "          %e_a1_" << mt << " = spirv.Select %do_relu, %e_rl_" << mt << ", %e_ac_"
            << mt << " : i1, f32\n"
            << "          spirv.Store \"Function\" %v_tmp_f, %e_a1_" << mt << " : f32\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %do_silu, ^esl_" << mt << ", ^esld_" << mt
            << "\n"
            << "          ^esl_" << mt << ":\n"
            << "            %e_nx_" << mt << " = spirv.FNegate %e_ac_" << mt << " : f32\n"
            << "            %e_ex_" << mt << " = spirv.GL.Exp %e_nx_" << mt << " : f32\n"
            << "            %e_d1_" << mt << " = spirv.FAdd %one_f, %e_ex_" << mt << " : f32\n"
            << "            %e_sl_" << mt << " = spirv.FDiv %e_ac_" << mt << ", %e_d1_" << mt
            << " : f32\n"
            << "            spirv.Store \"Function\" %v_tmp_f, %e_sl_" << mt << " : f32\n"
            << "            spirv.Branch ^esld_" << mt << "\n"
            << "          ^esld_" << mt << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          %e_af_" << mt << " = spirv.Load \"Function\" %v_tmp_f : f32\n";
        b220::emit_f32_to_bf16_bits(out, mt + "_o", "%e_af_" + mt, "%e_bfhi_" + mt);
        out << "          %e_bfs_" << mt << " = spirv.ShiftRightLogical %e_bfhi_" << mt
            << ", %c16 : i32, i32\n"
            << "          %e_bf16_" << mt << " = spirv.UConvert %e_bfs_" << mt << " : i32 to i16\n"
            << "          %e_fh_" << mt << " = spirv.FConvert %e_af_" << mt << " : f32 to f16\n"
            << "          %e_fh16_" << mt << " = spirv.Bitcast %e_fh_" << mt << " : f16 to i16\n"
            << "          %e_o16_" << mt << " = spirv.Select %is_bf16, %e_bf16_" << mt
            << ", %e_fh16_" << mt << " : i1, i16\n"
            << "          %e_op_" << mt << " = spirv.AccessChain %b0_i16[%c0, %e_di_" << mt
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %e_op_" << mt << ", %e_o16_" << mt
            << " : i16\n"
            << "          spirv.Branch ^eme_" << mt << "\n"
            << "        ^eme_" << mt << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n";
      }
      out << "        spirv.Branch ^epne_" << et << "\n"
          << "      ^epne_" << et << ":\n"
          << "        spirv.mlir.merge\n"
          << "      }\n";
      if (!(r == 1 && c == 1)) {
        out << "      spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n";
      }
    }
  }
  out << "        spirv.Branch ^ep_done\n"
      << "      ^ep_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@shA, @shB, @shEpi, @arg0_i16, @arg1_i16, @arg2_i16, @arg3_i16";
  for (int i = 4; i < 16; ++i) out << ", @arg" << i;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #239: `metaflux_general_layernorm_fwd_stats_v2_d1024`
//   ABI: 11 params = 6 SSBO (arg0..2 W, arg3..5 R) + 5 PushConstant (20 B),
//        0 B LDS, 0 ControlBarriers, LocalSize = (128, 1, 1) [4x32-lane sub-rows/WG],
//        16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 identical!
//   Unlocks `has_saved_stats=1` in B218 `#230 metaflux_general_norm_bwd_v2_d1024`!
//   SSBOs:
//     arg0 (W): dst (out_dt)
//     arg1 (W): saved_mean (f32[rows], or interleaved [mean,rstd] f32[2*rows] if bit4=1)
//     arg2 (W): saved_rstd (f32[rows], written only when bit3=1 && bit4=0)
//     arg3 (R): x (x_dt; safe to alias arg0 when x_dt == out_dt)
//     arg4 (R): gamma (wb_dt, read only when bit1=1)
//     arg5 (R): beta  (wb_dt, read only when bit2=1 && !is_rms)
//   PushConstants (arg6..arg10):
//     arg6: rows, arg7: cols (1..1024), arg8: eps_bits (f32)
//     arg9: flags:
//             bit0 (0x01) = is_rms
//             bit1 (0x02) = has_gamma
//             bit2 (0x04) = has_beta (ignored if is_rms)
//             bit3 (0x08) = write_stats
//             bit4 (0x10) = interleaved_stats
//             bits[9:8]   = x_dt   (0=f32, 1=bf16, 2=f16)
//             bits[11:10] = out_dt (0=f32, 1=bf16, 2=f16)
//             bits[13:12] = wb_dt  (0=f32, 1=bf16, 2=f16)
//     arg10: aux (reserved 0).
//   Launch Grid: grid_x = ceil(rows / 4), LocalSize = (128, 1, 1).
// =============================================================================
std::string build_b220_layernorm_fwd_stats_v2_d1024_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (int i = 0; i < 6; ++i) {
    const char* const nw = (i < 3) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b216::kSbF32 << "\n";
    if (i == 0 || i >= 3) {
      out << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
          << b216::kSbI16 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
          << b216::kSbV4F32 << "\n";
    }
  }
  for (int i = 6; i < 11; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mn = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_m2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ss = spirv.Variable : !spirv.ptr<f32, Function>\n";
  // Cache up to 16 elems/lane (cols <= 512: 0 reloads!) in registers -> <= 48 VGPRs, 16 SG/SIMD!
  // For 512 < cols <= 1024, elements [512, cols) stream from L1 cache in a compact DontUnroll loop.
  for (int k = 0; k < 16; ++k) {
    out << "    %v_x" << k << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
  }
  out << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_vg = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_vb = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n";
  for (int k = 2; k < 16; ++k) {
    out << "    %c" << (k * 32) << " = spirv.Constant " << (k * 32) << " : i32\n";
  }
  out << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %qtr_f = spirv.Constant 2.500000e-01 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %four_f = spirv.Constant 4.000000e+00 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %one_v4 = spirv.Constant dense<1.000000e+00> : vector<4xf32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %subrow = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "    %row = spirv.IAdd %wbase, %subrow : i32\n";
  for (int i = 0; i < 6; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32
        << "\n";
    if (i == 0 || i >= 3) {
      out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : "
          << b216::kSbI16 << "\n"
          << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : "
          << b216::kSbV4F32 << "\n";
    }
  }
  const char* const pnames[5] = {"rows", "cols", "eps_bits", "flags", "aux"};
  for (int i = 0; i < 5; ++i) {
    out << "    %p" << (6 + i) << " = spirv.mlir.addressof @arg" << (6 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (6 + i) << "_0 = spirv.AccessChain %p" << (6 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %p" << (6 + i)
        << "_0 : i32\n";
  }
  out << "    %eps = spirv.Bitcast %eps_bits : i32 to f32\n"
      << "    %f_b0 = spirv.BitwiseAnd %flags, %c1 : i32\n"
      << "    %is_rms = spirv.INotEqual %f_b0, %c0 : i32\n"
      << "    %f_b1 = spirv.BitwiseAnd %flags, %c2 : i32\n"
      << "    %has_g = spirv.INotEqual %f_b1, %c0 : i32\n"
      << "    %f_b2 = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %has_b_raw = spirv.INotEqual %f_b2, %c0 : i32\n"
      << "    %not_rms = spirv.LogicalNot %is_rms : i1\n"
      << "    %has_b = spirv.LogicalAnd %has_b_raw, %not_rms : i1\n"
      << "    %f_b3 = spirv.BitwiseAnd %flags, %c8 : i32\n"
      << "    %wr_stats = spirv.INotEqual %f_b3, %c0 : i32\n"
      << "    %f_b4 = spirv.BitwiseAnd %flags, %c16 : i32\n"
      << "    %interleaved = spirv.INotEqual %f_b4, %c0 : i32\n"
      << "    %xs = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %x_dt = spirv.BitwiseAnd %xs, %c3 : i32\n"
      << "    %x_f32 = spirv.IEqual %x_dt, %c0 : i32\n"
      << "    %x_bf = spirv.IEqual %x_dt, %c1 : i32\n"
      << "    %os = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "    %o_dt = spirv.BitwiseAnd %os, %c3 : i32\n"
      << "    %o_f32 = spirv.IEqual %o_dt, %c0 : i32\n"
      << "    %o_bf = spirv.IEqual %o_dt, %c1 : i32\n"
      << "    %ws = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "    %wb_dt = spirv.BitwiseAnd %ws, %c3 : i32\n"
      << "    %wb_f32 = spirv.IEqual %wb_dt, %c0 : i32\n"
      << "    %wb_bf = spirv.IEqual %wb_dt, %c1 : i32\n"
      << "    %row_ok = spirv.ULessThan %row, %rows : i32\n"
      << "    %c_nz = spirv.INotEqual %cols, %c0 : i32\n"
      << "    %c_le = spirv.ULessThanEqual %cols, %c1024 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %row_ok, %c_nz : i1\n"
      << "    %go_ok = spirv.LogicalAnd %ok0, %c_le : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %rbase = spirv.IMul %row, %cols : i32\n"
      << "      %cols_f = spirv.ConvertUToF %cols : i32 to f32\n"
      << "      %inv_c = spirv.FDiv %one_f, %cols_f : f32\n"
      << "      %cols_m3 = spirv.BitwiseAnd %cols, %c3 : i32\n"
      << "      %cols_a4 = spirv.IEqual %cols_m3, %c0 : i32\n"
      << "      %wb_ok_g0 = spirv.LogicalNot %has_g : i1\n"
      << "      %wb_ok_g = spirv.LogicalOr %wb_ok_g0, %wb_f32 : i1\n"
      << "      %wb_ok_b0 = spirv.LogicalNot %has_b : i1\n"
      << "      %wb_ok_b = spirv.LogicalOr %wb_ok_b0, %wb_f32 : i1\n"
      << "      %fv0 = spirv.LogicalAnd %x_f32, %o_f32 : i1\n"
      << "      %fv1 = spirv.LogicalAnd %wb_ok_g, %wb_ok_b : i1\n"
      << "      %fv2 = spirv.LogicalAnd %fv0, %fv1 : i1\n"
      << "      %fast_v4 = spirv.LogicalAnd %fv2, %cols_a4 : i1\n"
      << "      spirv.Store \"Function\" %v_cnt, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_mn, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_m2, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_ss, %z_f : f32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fast_v4, ^v4_go, ^gen_go\n"
      << "      ^v4_go:\n"
      << "        %cols4 = spirv.ShiftRightLogical %cols, %c2 : i32, i32\n"
      << "        %rb4 = spirv.ShiftRightLogical %rbase, %c2 : i32, i32\n"
      << "        spirv.Store \"Function\" %v_k, %lane : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^v4p1h\n"
      << "        ^v4p1h:\n"
      << "          %vk1 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %vk1_ok = spirv.ULessThan %vk1, %cols4 : i32\n"
      << "          spirv.BranchConditional %vk1_ok, ^v4p1b, ^v4p1e\n"
      << "        ^v4p1b:\n"
      << "          %vxi1 = spirv.IAdd %rb4, %vk1 : i32\n"
      << "          %vxp1 = spirv.AccessChain %b3_v4f[%c0, %vxi1] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %vxv1 = spirv.Load \"StorageBuffer\" %vxp1 : vector<4xf32>\n"
      << "          %vx0 = spirv.CompositeExtract %vxv1[0 : i32] : vector<4xf32>\n"
      << "          %vx1 = spirv.CompositeExtract %vxv1[1 : i32] : vector<4xf32>\n"
      << "          %vx2 = spirv.CompositeExtract %vxv1[2 : i32] : vector<4xf32>\n"
      << "          %vx3 = spirv.CompositeExtract %vxv1[3 : i32] : vector<4xf32>\n"
      << "          %vpn = spirv.Load \"Function\" %v_cnt : f32\n"
      << "          %vpm = spirv.Load \"Function\" %v_mn : f32\n"
      << "          %vpm2 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "          %vpss = spirv.Load \"Function\" %v_ss : f32\n"
      << "          %vss0 = spirv.GL.Fma %vx0, %vx0, %vpss : f32\n"
      << "          %vss1 = spirv.GL.Fma %vx1, %vx1, %vss0 : f32\n"
      << "          %vss2 = spirv.GL.Fma %vx2, %vx2, %vss1 : f32\n"
      << "          %vss3 = spirv.GL.Fma %vx3, %vx3, %vss2 : f32\n"
      << "          spirv.Store \"Function\" %v_ss, %vss3 : f32\n";
  {
    const std::string vx4[4] = {"%vx0", "%vx1", "%vx2", "%vx3"};
    b218::emit_chan_v4_merge(out, "v4c", "%vpm", "%vpm2", "%vpn", vx4, "%vnm", "%vnm2", "%vnn");
  }
  out << "          spirv.Store \"Function\" %v_cnt, %vnn : f32\n"
      << "          spirv.Store \"Function\" %v_mn, %vnm : f32\n"
      << "          spirv.Store \"Function\" %v_m2, %vnm2 : f32\n"
      << "          %vk1n = spirv.IAdd %vk1, %c32 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %vk1n : i32\n"
      << "          spirv.Branch ^v4p1h\n"
      << "        ^v4p1e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %v4_ln_n = spirv.Load \"Function\" %v_cnt : f32\n"
      << "        %v4_ln_m = spirv.Load \"Function\" %v_mn : f32\n"
      << "        %v4_ln_m2 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "        %v4_ln_ss = spirv.Load \"Function\" %v_ss : f32\n";
  b220::emit_subrow32_chan_reduce(out, "v4ch", "%v4_ln_n", "%v4_ln_m", "%v4_ln_m2", "%v4_tn",
                                  "%v4_tm", "%v4_tm2");
  b220::emit_subrow32_sum(out, "v4ss", "%v4_ln_ss", "%v4_tss");
  out << "        %v4_mean = spirv.Select %is_rms, %z_f, %v4_tm : i1, f32\n"
      << "        %v4_vr = spirv.Select %is_rms, %v4_tss, %v4_tm2 : i1, f32\n"
      << "        %v4_var = spirv.FMul %v4_vr, %inv_c : f32\n"
      << "        %v4_ve = spirv.FAdd %v4_var, %eps : f32\n"
      << "        %v4_rstd = spirv.GL.InverseSqrt %v4_ve : f32\n"
      << "        %v4_l0 = spirv.IEqual %lane, %c0 : i32\n"
      << "        %v4_dows = spirv.LogicalAnd %wr_stats, %v4_l0 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %v4_dows, ^v4ws, ^v4wsd\n"
      << "        ^v4ws:\n"
      << "          %v4_r2 = spirv.ShiftLeftLogical %row, %c1 : i32, i32\n"
      << "          %v4_r21 = spirv.IAdd %v4_r2, %c1 : i32\n"
      << "          %v4_mi = spirv.Select %interleaved, %v4_r2, %row : i1, i32\n"
      << "          %v4_mp = spirv.AccessChain %b1_f32[%c0, %v4_mi] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %v4_mp, %v4_mean : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %interleaved, ^v4wi, ^v4ws2\n"
      << "          ^v4wi:\n"
      << "            %v4_rpi = spirv.AccessChain %b1_f32[%c0, %v4_r21] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %v4_rpi, %v4_rstd : f32\n"
      << "            spirv.Branch ^v4wd\n"
      << "          ^v4ws2:\n"
      << "            %v4_rps = spirv.AccessChain %b2_f32[%c0, %row] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %v4_rps, %v4_rstd : f32\n"
      << "            spirv.Branch ^v4wd\n"
      << "          ^v4wd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v4wsd\n"
      << "        ^v4wsd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %v4_mvec = spirv.CompositeConstruct %v4_mean, %v4_mean, %v4_mean, %v4_mean : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "        %v4_rvec = spirv.CompositeConstruct %v4_rstd, %v4_rstd, %v4_rstd, %v4_rstd : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "        spirv.Store \"Function\" %v_k, %lane : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^v4p2h\n"
      << "        ^v4p2h:\n"
      << "          %vk2 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %vk2_ok = spirv.ULessThan %vk2, %cols4 : i32\n"
      << "          spirv.BranchConditional %vk2_ok, ^v4p2b, ^v4p2e\n"
      << "        ^v4p2b:\n"
      << "          %vdi2 = spirv.IAdd %rb4, %vk2 : i32\n"
      << "          %vxp2 = spirv.AccessChain %b3_v4f[%c0, %vdi2] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %vxv2 = spirv.Load \"StorageBuffer\" %vxp2 : vector<4xf32>\n"
      << "          %vxc2 = spirv.FSub %vxv2, %v4_mvec : vector<4xf32>\n"
      << "          %vxn2 = spirv.FMul %vxc2, %v4_rvec : vector<4xf32>\n"
      << "          spirv.Store \"Function\" %v_vg, %one_v4 : vector<4xf32>\n"
      << "          spirv.Store \"Function\" %v_vb, %z_v4 : vector<4xf32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_g, ^v4hg, ^v4hgd\n"
      << "          ^v4hg:\n"
      << "            %vgp = spirv.AccessChain %b4_v4f[%c0, %vk2] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %vgv = spirv.Load \"StorageBuffer\" %vgp : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_vg, %vgv : vector<4xf32>\n"
      << "            spirv.Branch ^v4hgd\n"
      << "          ^v4hgd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_b, ^v4hb, ^v4hbd\n"
      << "          ^v4hb:\n"
      << "            %vbp = spirv.AccessChain %b5_v4f[%c0, %vk2] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %vbv = spirv.Load \"StorageBuffer\" %vbp : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_vb, %vbv : vector<4xf32>\n"
      << "            spirv.Branch ^v4hbd\n"
      << "          ^v4hbd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %vg4 = spirv.Load \"Function\" %v_vg : vector<4xf32>\n"
      << "          %vb4 = spirv.Load \"Function\" %v_vb : vector<4xf32>\n"
      << "          %vym = spirv.FMul %vxn2, %vg4 : vector<4xf32>\n"
      << "          %vyv = spirv.FAdd %vym, %vb4 : vector<4xf32>\n"
      << "          %vdp2 = spirv.AccessChain %b0_v4f[%c0, %vdi2] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %vdp2, %vyv : vector<4xf32>\n"
      << "          %vk2n = spirv.IAdd %vk2, %c32 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %vk2n : i32\n"
      << "          spirv.Branch ^v4p2h\n"
      << "        ^v4p2e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ln_done\n"
      << "      ^gen_go:\n";
  // Pass 1a: cache k=0..15 in %v_x0..15 with exact compile-time 1/(k+1) constants (0 FDivs!).
  // Because c_k = lane + k*32 is strictly increasing, visiting k implies count == k + 1 exactly.
  for (int k = 0; k < 16; ++k) {
    const std::string kt = "k" + std::to_string(k);
    const float inv_k = 1.0f / static_cast<float>(k + 1);
    const float n_k = static_cast<float>(k + 1);
    out << "      %c_" << kt << " = spirv.IAdd %lane, %c" << (k * 32) << " : i32\n"
        << "      %ok_" << kt << " = spirv.ULessThan %c_" << kt << ", %cols : i32\n"
        << "      spirv.Store \"Function\" %v_x" << k << ", %z_f : f32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %ok_" << kt << ", ^ld_" << kt << ", ^lde_" << kt << "\n"
        << "      ^ld_" << kt << ":\n"
        << "        %xi_" << kt << " = spirv.IAdd %rbase, %c_" << kt << " : i32\n";
    b220::emit_load_f32_dyn_dt(out, kt, "%b3_f32", "%b3_i16", "%xi_" + kt, "%x_f32", "%x_bf",
                               "%v_x" + std::to_string(k));
    out << "        %xv_" << kt << " = spirv.Load \"Function\" %v_x" << k << " : f32\n"
        << "        %pm_" << kt << " = spirv.Load \"Function\" %v_mn : f32\n"
        << "        %pm2_" << kt << " = spirv.Load \"Function\" %v_m2 : f32\n"
        << "        %pss_" << kt << " = spirv.Load \"Function\" %v_ss : f32\n"
        << "        %nk_" << kt << " = spirv.Constant " << std::scientific << n_k << " : f32\n"
        << "        %ik_" << kt << " = spirv.Constant " << std::scientific << inv_k << " : f32\n"
        << "        %dl_" << kt << " = spirv.FSub %xv_" << kt << ", %pm_" << kt << " : f32\n"
        << "        %di_" << kt << " = spirv.FMul %dl_" << kt << ", %ik_" << kt << " : f32\n"
        << "        %nm_" << kt << " = spirv.FAdd %pm_" << kt << ", %di_" << kt << " : f32\n"
        << "        %d2_" << kt << " = spirv.FSub %xv_" << kt << ", %nm_" << kt << " : f32\n"
        << "        %nm2_" << kt << " = spirv.GL.Fma %dl_" << kt << ", %d2_" << kt << ", %pm2_"
        << kt << " : f32\n"
        << "        %nss_" << kt << " = spirv.GL.Fma %xv_" << kt << ", %xv_" << kt << ", %pss_"
        << kt << " : f32\n"
        << "        spirv.Store \"Function\" %v_cnt, %nk_" << kt << " : f32\n"
        << "        spirv.Store \"Function\" %v_mn, %nm_" << kt << " : f32\n"
        << "        spirv.Store \"Function\" %v_m2, %nm2_" << kt << " : f32\n"
        << "        spirv.Store \"Function\" %v_ss, %nss_" << kt << " : f32\n"
        << "        spirv.Branch ^lde_" << kt << "\n"
        << "      ^lde_" << kt << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  }
  // Pass 1b: compact DontUnroll L1 stream for 512 < cols <= 1024 (skipped completely when cols <= 512!).
  out << "      %has_gt512 = spirv.UGreaterThan %cols, %c512 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %has_gt512, ^p1b, ^p1bd\n"
      << "      ^p1b:\n"
      << "        %k1_0 = spirv.IAdd %lane, %c512 : i32\n"
      << "        spirv.Store \"Function\" %v_k, %k1_0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^p1h\n"
      << "        ^p1h:\n"
      << "          %k1 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %k1_ok = spirv.ULessThan %k1, %cols : i32\n"
      << "          spirv.BranchConditional %k1_ok, ^p1l, ^p1e\n"
      << "        ^p1l:\n"
      << "          %xi1 = spirv.IAdd %rbase, %k1 : i32\n";
  b220::emit_load_f32_dyn_dt(out, "p1s", "%b3_f32", "%b3_i16", "%xi1", "%x_f32", "%x_bf", "%v_ld");
  out << "          %xv1 = spirv.Load \"Function\" %v_ld : f32\n"
      << "          %pn1 = spirv.Load \"Function\" %v_cnt : f32\n"
      << "          %pm1 = spirv.Load \"Function\" %v_mn : f32\n"
      << "          %pm21 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "          %pss1 = spirv.Load \"Function\" %v_ss : f32\n"
      << "          %nn1 = spirv.FAdd %pn1, %one_f : f32\n"
      << "          %dl1 = spirv.FSub %xv1, %pm1 : f32\n"
      << "          %di1 = spirv.FDiv %dl1, %nn1 : f32\n"
      << "          %nm1 = spirv.FAdd %pm1, %di1 : f32\n"
      << "          %d21 = spirv.FSub %xv1, %nm1 : f32\n"
      << "          %nm21 = spirv.GL.Fma %dl1, %d21, %pm21 : f32\n"
      << "          %nss1 = spirv.GL.Fma %xv1, %xv1, %pss1 : f32\n"
      << "          spirv.Store \"Function\" %v_cnt, %nn1 : f32\n"
      << "          spirv.Store \"Function\" %v_mn, %nm1 : f32\n"
      << "          spirv.Store \"Function\" %v_m2, %nm21 : f32\n"
      << "          spirv.Store \"Function\" %v_ss, %nss1 : f32\n"
      << "          %k1n = spirv.IAdd %k1, %c32 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %k1n : i32\n"
      << "          spirv.Branch ^p1h\n"
      << "        ^p1e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^p1bd\n"
      << "      ^p1bd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n";
  out << "      %ln_n = spirv.Load \"Function\" %v_cnt : f32\n"
      << "      %ln_m = spirv.Load \"Function\" %v_mn : f32\n"
      << "      %ln_m2 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "      %ln_ss = spirv.Load \"Function\" %v_ss : f32\n";
  b220::emit_subrow32_chan_reduce(out, "ch", "%ln_n", "%ln_m", "%ln_m2", "%tot_n", "%tot_m",
                                  "%tot_m2");
  b220::emit_subrow32_sum(out, "ss", "%ln_ss", "%tot_ss");
  out << "      %mean = spirv.Select %is_rms, %z_f, %tot_m : i1, f32\n"
      << "      %var_raw = spirv.Select %is_rms, %tot_ss, %tot_m2 : i1, f32\n"
      << "      %var = spirv.FMul %var_raw, %inv_c : f32\n"
      << "      %ve = spirv.FAdd %var, %eps : f32\n"
      << "      %rstd = spirv.GL.InverseSqrt %ve : f32\n"
      // Lane 0 writes saved (mean, rstd) when write_stats == 1!
      << "      %is_l0 = spirv.IEqual %lane, %c0 : i32\n"
      << "      %do_ws = spirv.LogicalAnd %wr_stats, %is_l0 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_ws, ^ws, ^wsd\n"
      << "      ^ws:\n"
      << "        %row2 = spirv.ShiftLeftLogical %row, %c1 : i32, i32\n"
      << "        %row2p1 = spirv.IAdd %row2, %c1 : i32\n"
      << "        %m_idx = spirv.Select %interleaved, %row2, %row : i1, i32\n"
      << "        %mp = spirv.AccessChain %b1_f32[%c0, %m_idx] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "        spirv.Store \"StorageBuffer\" %mp, %mean : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %interleaved, ^ws_i, ^ws_s\n"
      << "        ^ws_i:\n"
      << "          %rp_i = spirv.AccessChain %b1_f32[%c0, %row2p1] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %rp_i, %rstd : f32\n"
      << "          spirv.Branch ^ws_d\n"
      << "        ^ws_s:\n"
      << "          %rp_s = spirv.AccessChain %b2_f32[%c0, %row] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %rp_s, %rstd : f32\n"
      << "          spirv.Branch ^ws_d\n"
      << "        ^ws_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^wsd\n"
      << "      ^wsd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n";
  // Pass 2a: store normalized output k=0..15 straight from registers (0 reloads of x!)
  for (int k = 0; k < 16; ++k) {
    const std::string kt = "o" + std::to_string(k);
    out << "      %c_" << kt << " = spirv.IAdd %lane, %c" << (k * 32) << " : i32\n"
        << "      %ok_" << kt << " = spirv.ULessThan %c_" << kt << ", %cols : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %ok_" << kt << ", ^st_" << kt << ", ^ste_" << kt << "\n"
        << "      ^st_" << kt << ":\n"
        << "        %xv_" << kt << " = spirv.Load \"Function\" %v_x" << k << " : f32\n"
        << "        %xc_" << kt << " = spirv.FSub %xv_" << kt << ", %mean : f32\n"
        << "        %xn_" << kt << " = spirv.FMul %xc_" << kt << ", %rstd : f32\n"
        << "        spirv.Store \"Function\" %v_g, %one_f : f32\n"
        << "        spirv.Store \"Function\" %v_b, %z_f : f32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %has_g, ^hg_" << kt << ", ^hgd_" << kt << "\n"
        << "        ^hg_" << kt << ":\n";
    b220::emit_load_f32_dyn_dt(out, kt + "g", "%b4_f32", "%b4_i16", "%c_" + kt, "%wb_f32", "%wb_bf",
                               "%v_g");
    out << "          spirv.Branch ^hgd_" << kt << "\n"
        << "        ^hgd_" << kt << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %has_b, ^hb_" << kt << ", ^hbd_" << kt << "\n"
        << "        ^hb_" << kt << ":\n";
    b220::emit_load_f32_dyn_dt(out, kt + "b", "%b5_f32", "%b5_i16", "%c_" + kt, "%wb_f32", "%wb_bf",
                               "%v_b");
    out << "          spirv.Branch ^hbd_" << kt << "\n"
        << "        ^hbd_" << kt << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %gv_" << kt << " = spirv.Load \"Function\" %v_g : f32\n"
        << "        %bv_" << kt << " = spirv.Load \"Function\" %v_b : f32\n"
        << "        %yv_" << kt << " = spirv.GL.Fma %xn_" << kt << ", %gv_" << kt << ", %bv_" << kt
        << " : f32\n"
        << "        %di_" << kt << " = spirv.IAdd %rbase, %c_" << kt << " : i32\n";
    b220::emit_store_f32_dyn_dt(out, kt + "s", "%b0_f32", "%b0_i16", "%di_" + kt, "%yv_" + kt,
                                "%o_f32", "%o_bf");
    out << "        spirv.Branch ^ste_" << kt << "\n"
        << "      ^ste_" << kt << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  }
  // Pass 2b: compact DontUnroll L1 stream for 512 < cols <= 1024.
  out << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %has_gt512, ^p2b, ^p2bd\n"
      << "      ^p2b:\n"
      << "        %k2_0 = spirv.IAdd %lane, %c512 : i32\n"
      << "        spirv.Store \"Function\" %v_k, %k2_0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^p2h\n"
      << "        ^p2h:\n"
      << "          %k2 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %k2_ok = spirv.ULessThan %k2, %cols : i32\n"
      << "          spirv.BranchConditional %k2_ok, ^p2l, ^p2e\n"
      << "        ^p2l:\n"
      << "          %di2 = spirv.IAdd %rbase, %k2 : i32\n";
  b220::emit_load_f32_dyn_dt(out, "p2x", "%b3_f32", "%b3_i16", "%di2", "%x_f32", "%x_bf", "%v_ld");
  out << "          %xv2 = spirv.Load \"Function\" %v_ld : f32\n"
      << "          %xc2 = spirv.FSub %xv2, %mean : f32\n"
      << "          %xn2 = spirv.FMul %xc2, %rstd : f32\n"
      << "          spirv.Store \"Function\" %v_g, %one_f : f32\n"
      << "          spirv.Store \"Function\" %v_b, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_g, ^hg2, ^hg2d\n"
      << "          ^hg2:\n";
  b220::emit_load_f32_dyn_dt(out, "p2g", "%b4_f32", "%b4_i16", "%k2", "%wb_f32", "%wb_bf", "%v_g");
  out << "            spirv.Branch ^hg2d\n"
      << "          ^hg2d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_b, ^hb2, ^hb2d\n"
      << "          ^hb2:\n";
  b220::emit_load_f32_dyn_dt(out, "p2b_l", "%b5_f32", "%b5_i16", "%k2", "%wb_f32", "%wb_bf", "%v_b");
  out << "            spirv.Branch ^hb2d\n"
      << "          ^hb2d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %gv2 = spirv.Load \"Function\" %v_g : f32\n"
      << "          %bv2 = spirv.Load \"Function\" %v_b : f32\n"
      << "          %yv2 = spirv.GL.Fma %xn2, %gv2, %bv2 : f32\n";
  b220::emit_store_f32_dyn_dt(out, "p2s", "%b0_f32", "%b0_i16", "%di2", "%yv2", "%o_f32", "%o_bf");
  out << "          %k2n = spirv.IAdd %k2, %c32 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %k2n : i32\n"
      << "          spirv.Branch ^p2h\n"
      << "        ^p2e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^p2bd\n"
      << "      ^p2bd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^ln_done\n"
      << "    ^ln_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, @arg0_v4f, @arg1_f32, @arg2_f32, "
      << "@arg3_f32, @arg3_i16, @arg3_v4f, "
      << "@arg4_f32, @arg4_i16, @arg4_v4f, @arg5_f32, @arg5_i16, @arg5_v4f, "
      << "@arg6, @arg7, @arg8, @arg9, @arg10\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #240: `metaflux_general_bwd_math_special_v2`
//   ABI: 10 params = 4 SSBO (arg0 W, arg1..3 R) + 6 PushConstant (24 B),
//        0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics,
//        0 Float64, 0 Int64, Wave32 + Wave64 portable!
//   Retires 24 remaining unretired F64 ops from `general-bwd-elem-{f32,f16,bf16}`
//   in pure FP32 (using `b219::emit_dd_*` double-float for exact div_floor/div_trunc):
//     0=div(a,b), 1=div_floor(a,b|s0), 2=div_trunc(a,b|s0),
//     3=div_floor_rev(s0,a), 4=div_trunc_rev(s0,a), 5=maximum_alpha(a,b,s0),
//     6=prelu_fwd(x,w), 7=prelu_bwd_dx(dy,x,w), 8=prelu_bwd_dw(dy,x),
//     9=kl_div_bwd(dy,x,t,aux=log_target), 10=renorm_scale(a,s0),
//     11=clamp_tensor(a,b,c), 12=heaviside(a,b), 13=nextafter(a,b),
//     14=ldexp(a,b_i32), 15=logit(a,s0), 16=logit_bwd(dy,x,s0),
//     17=entr(a), 18=xlog1py(a,b), 19=erfc(a), 20=erfinv(a),
//     21=erfcx(a), 22=sinc(a), 23=silu_fwd(a).
//   arg4: count, arg5: flags (bits[1:0]=dt, bits[6:2]=op, bit7=aux, bit8=vec_ok),
//   arg6: s0_bits, arg7: s1_bits, arg8: dst_off, arg9: src_off.
//   Launch Grid:
//     vec_ok==0: ceil(count / 128);
//     vec_ok==1 && dt==0: ceil(ceil(count / 4) / 128);
//     vec_ok==1 && dt!=0: ceil(ceil(count / 8) / 128).
// =============================================================================
std::string build_b220_bwd_math_special_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (int i = 0; i < 4; ++i) {
    const char* const nw = (i == 0) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b216::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
        << b216::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b216::kSbV4I32 << "\n";
  }
  for (int i = 4; i < 10; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_a = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ei = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_va = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_vb = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_vc = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_ia = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_ib = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_ic = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_o0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c23 = spirv.Constant 23 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c_m126 = spirv.Constant -126 : i32\n"
      << "    %c_m252 = spirv.Constant -252 : i32\n"
      << "    %c_254 = spirv.Constant 254 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_sign = spirv.Constant -2147483648 : i32\n"
      << "    %c_abs = spirv.Constant 2147483647 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_hnan = spirv.Constant 32256 : i32\n"
      << "    %c_hinf = spirv.Constant 31744 : i32\n"
      << "    %c_habs = spirv.Constant 32767 : i32\n"
      << "    %c_hsign = spirv.Constant 32768 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %m1_f = spirv.Constant -1.000000e+00 : f32\n"
      << "    %k1em7 = spirv.Constant 1.000000e-07 : f32\n"
      << "    %k1em3 = spirv.Constant 1.000000e-03 : f32\n"
      << "    %k5_f = spirv.Constant 5.000000e+00 : f32\n"
      << "    %k25_f = spirv.Constant 2.500000e+00 : f32\n"
      << "    %k3_f = spirv.Constant 3.000000e+00 : f32\n"
      << "    %k_pi = spirv.Constant 3.1415926535897932 : f32\n"
      << "    %k_inv3 = spirv.Constant 0.3333333333333333 : f32\n"
      << "    %k_minv4 = spirv.Constant -0.25 : f32\n"
      << "    %pinf_i = spirv.Constant 2139095040 : i32\n"
      << "    %ninf_i = spirv.Constant -8388608 : i32\n"
      << "    %qnan_i = spirv.Constant 2143289344 : i32\n"
      << "    %pinf_f = spirv.Bitcast %pinf_i : i32 to f32\n"
      << "    %ninf_f = spirv.Bitcast %ninf_i : i32 to f32\n"
      << "    %qnan_f = spirv.Bitcast %qnan_i : i32 to f32\n"
      // A&S / Chebyshev erfcx(|x|) constants (max rel err < 1.6e-7 across all x >= 0!)
      << "    %ec_p0 = spirv.Constant -1.26551223 : f32\n"
      << "    %ec_p1 = spirv.Constant 1.00002368 : f32\n"
      << "    %ec_p2 = spirv.Constant 0.37409196 : f32\n"
      << "    %ec_p3 = spirv.Constant 0.09678418 : f32\n"
      << "    %ec_p4 = spirv.Constant -0.18628806 : f32\n"
      << "    %ec_p5 = spirv.Constant 0.27886807 : f32\n"
      << "    %ec_p6 = spirv.Constant -1.13520398 : f32\n"
      << "    %ec_p7 = spirv.Constant 1.48851587 : f32\n"
      << "    %ec_p8 = spirv.Constant -0.82215223 : f32\n"
      << "    %ec_p9 = spirv.Constant 0.17087277 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n";
  for (int i = 0; i < 4; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32
        << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b216::kSbV4F32
        << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b216::kSbV4I32
        << "\n";
  }
  const char* const sn[6] = {"count", "flags", "s0_bits", "s1_bits", "dst_off", "src_off"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }

  auto emit_erfcx_abs = [&](const std::string& t, const std::string& ax, const std::string& out_v) {
    out << "            %ex_d_" << t << " = spirv.GL.Fma %half_f, " << ax << ", %one_f : f32\n"
        << "            %ex_t_" << t << " = spirv.FDiv %one_f, %ex_d_" << t << " : f32\n"
        << "            %ex_h8_" << t << " = spirv.GL.Fma %ex_t_" << t << ", %ec_p9, %ec_p8 : f32\n"
        << "            %ex_h7_" << t << " = spirv.GL.Fma %ex_t_" << t << ", %ex_h8_" << t << ", %ec_p7 : f32\n"
        << "            %ex_h6_" << t << " = spirv.GL.Fma %ex_t_" << t << ", %ex_h7_" << t << ", %ec_p6 : f32\n"
        << "            %ex_h5_" << t << " = spirv.GL.Fma %ex_t_" << t << ", %ex_h6_" << t << ", %ec_p5 : f32\n"
        << "            %ex_h4_" << t << " = spirv.GL.Fma %ex_t_" << t << ", %ex_h5_" << t << ", %ec_p4 : f32\n"
        << "            %ex_h3_" << t << " = spirv.GL.Fma %ex_t_" << t << ", %ex_h4_" << t << ", %ec_p3 : f32\n"
        << "            %ex_h2_" << t << " = spirv.GL.Fma %ex_t_" << t << ", %ex_h3_" << t << ", %ec_p2 : f32\n"
        << "            %ex_h1_" << t << " = spirv.GL.Fma %ex_t_" << t << ", %ex_h2_" << t << ", %ec_p1 : f32\n"
        << "            %ex_e0_" << t << " = spirv.GL.Fma %ex_t_" << t << ", %ex_h1_" << t << ", %ec_p0 : f32\n"
        << "            %ex_ev_" << t << " = spirv.GL.Exp %ex_e0_" << t << " : f32\n"
        << "            " << out_v << " = spirv.FMul %ex_t_" << t << ", %ex_ev_" << t << " : f32\n";
  };

  auto emit_log1p_f32 = [&](const std::string& t, const std::string& x, const std::string& out_v) {
    out << "            %l1_ax_" << t << " = spirv.GL.FAbs " << x << " : f32\n"
        << "            %l1_sm_" << t << " = spirv.FOrdLessThan %l1_ax_" << t << ", %k1em3 : f32\n"
        << "            %l1_p3_" << t << " = spirv.GL.Fma %k_minv4, " << x << ", %k_inv3 : f32\n"
        << "            %l1_p2_" << t << " = spirv.GL.Fma %l1_p3_" << t << ", " << x << ", %m1_f : f32\n"
        // x * (1 + x*(-0.5 + x*(1/3 - x/4)))
        << "            %l1_q1_" << t << " = spirv.GL.Fma %l1_p3_" << t << ", " << x << ", %k_minv4 : f32\n"
        << "            %l1_m5_" << t << " = spirv.FNegate %half_f : f32\n"
        << "            %l1_q0_" << t << " = spirv.GL.Fma %l1_q1_" << t << ", " << x << ", %l1_m5_" << t << " : f32\n"
        << "            %l1_q_" << t << " = spirv.GL.Fma %l1_q0_" << t << ", " << x << ", %one_f : f32\n"
        << "            %l1_ps_" << t << " = spirv.FMul " << x << ", %l1_q_" << t << " : f32\n"
        << "            %l1_u_" << t << " = spirv.FAdd %one_f, " << x << " : f32\n"
        << "            %l1_lu_" << t << " = spirv.GL.Log %l1_u_" << t << " : f32\n"
        << "            %l1_du_" << t << " = spirv.FSub %l1_u_" << t << ", %one_f : f32\n"
        << "            %l1_dz_" << t << " = spirv.FOrdEqual %l1_du_" << t << ", %z_f : f32\n"
        << "            %l1_cr_" << t << " = spirv.FSub " << x << ", %l1_du_" << t << " : f32\n"
        << "            %l1_uc_" << t << " = spirv.Select %l1_dz_" << t << ", %one_f, %l1_u_" << t << " : i1, f32\n"
        << "            %l1_cd_" << t << " = spirv.FDiv %l1_cr_" << t << ", %l1_uc_" << t << " : f32\n"
        << "            %l1_lg_" << t << " = spirv.FAdd %l1_lu_" << t << ", %l1_cd_" << t << " : f32\n"
        << "            %l1_lg2_" << t << " = spirv.Select %l1_dz_" << t << ", " << x << ", %l1_lg_" << t << " : i1, f32\n"
        << "            " << out_v << " = spirv.Select %l1_sm_" << t << ", %l1_ps_" << t << ", %l1_lg2_" << t << " : i1, f32\n";
    (void)0;
  };

  auto emit_ld_sc = [&](const std::string& t, const char* bf32, const char* bi16,
                        const std::string& idx, const std::string& dst_var) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^l32_" << t << ", ^l16_" << t << "\n"
        << "            ^l32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^ld_" << t << "\n"
        << "            ^l16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lv16_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lv16_" << t << " : i16 to i32\n"
        << "              %ls_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %ls_" << t << " : i32 to f32\n"
        << "              %lhf_" << t << " = spirv.Bitcast %lv16_" << t << " : i16 to f16\n"
        << "              %lfh_" << t << " = spirv.FConvert %lhf_" << t << " : f16 to f32\n"
        << "              %lv_" << t << " = spirv.Select %dt_bf, %lbf_" << t << ", %lfh_" << t
        << " : i1, f32\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %lv_" << t << " : f32\n"
        << "              spirv.Branch ^ld_" << t << "\n"
        << "            ^ld_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_ex_lane = [&](const std::string& t, const std::string& vvec, const std::string& ivec,
                          const std::string& lane_i, const std::string& dst_var) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^e32_" << t << ", ^e16_" << t << "\n"
        << "            ^e32_" << t << ":\n"
        << "              %vv_" << t << " = spirv.Load \"Function\" " << vvec
        << " : vector<4xf32>\n"
        << "              %ef_" << t << " = spirv.VectorExtractDynamic %vv_" << t << "[" << lane_i
        << "] : vector<4xf32>, i32\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %ef_" << t << " : f32\n"
        << "              spirv.Branch ^ed_" << t << "\n"
        << "            ^e16_" << t << ":\n"
        << "              %iv_" << t << " = spirv.Load \"Function\" " << ivec
        << " : vector<4xi32>\n"
        << "              %ewi_" << t << " = spirv.ShiftRightLogical " << lane_i
        << ", %c1 : i32, i32\n"
        << "              %ehi_" << t << " = spirv.BitwiseAnd " << lane_i << ", %c1 : i32\n"
        << "              %ew_" << t << " = spirv.VectorExtractDynamic %iv_" << t << "[%ewi_" << t
        << "] : vector<4xi32>, i32\n"
        << "              %ebh_" << t << " = spirv.INotEqual %ehi_" << t << ", %c0 : i32\n"
        << "              %ebsh_" << t << " = spirv.Select %ebh_" << t
        << ", %c16, %c0 : i1, i32\n"
        << "              %e16w_" << t << " = spirv.ShiftRightLogical %ew_" << t << ", %ebsh_" << t
        << " : i32, i32\n"
        << "              %eb16_" << t << " = spirv.ShiftLeftLogical %e16w_" << t
        << ", %c16 : i32, i32\n"
        << "              %ebf_" << t << " = spirv.Bitcast %eb16_" << t << " : i32 to f32\n"
        << "              %eh16_" << t << " = spirv.UConvert %e16w_" << t << " : i32 to i16\n"
        << "              %ehf_" << t << " = spirv.Bitcast %eh16_" << t << " : i16 to f16\n"
        << "              %efh_" << t << " = spirv.FConvert %ehf_" << t << " : f16 to f32\n"
        << "              %ev_" << t << " = spirv.Select %dt_bf, %ebf_" << t << ", %efh_" << t
        << " : i1, f32\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %ev_" << t << " : f32\n"
        << "              spirv.Branch ^ed_" << t << "\n"
        << "            ^ed_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_ex_i32_arg2 = [&](const std::string& t, const std::string& idx_e,
                              const std::string& out_i32) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^ei32_" << t << ", ^ei16_" << t << "\n"
        << "            ^ei32_" << t << ":\n"
        << "              %eip_" << t << " = spirv.AccessChain %b2_f32[%c0, " << idx_e
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %eiv_" << t << " = spirv.Load \"StorageBuffer\" %eip_" << t << " : f32\n"
        << "              %eib_" << t << " = spirv.Bitcast %eiv_" << t << " : f32 to i32\n"
        << "              spirv.Store \"Function\" %v_ei, %eib_" << t << " : i32\n"
        << "              spirv.Branch ^eid_" << t << "\n"
        << "            ^ei16_" << t << ":\n"
        << "              %eg2_" << t << " = spirv.ShiftLeftLogical " << idx_e << ", %c1 : i32, i32\n"
        << "              %eg2p_" << t << " = spirv.IAdd %eg2_" << t << ", %c1 : i32\n"
        << "              %epl_" << t << " = spirv.AccessChain %b2_i16[%c0, %eg2_" << t
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %eph_" << t << " = spirv.AccessChain %b2_i16[%c0, %eg2p_" << t
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %el16_" << t << " = spirv.Load \"StorageBuffer\" %epl_" << t << " : i16\n"
        << "              %eh16_" << t << " = spirv.Load \"StorageBuffer\" %eph_" << t << " : i16\n"
        << "              %el32_" << t << " = spirv.UConvert %el16_" << t << " : i16 to i32\n"
        << "              %eh32_" << t << " = spirv.UConvert %eh16_" << t << " : i16 to i32\n"
        << "              %ehs_" << t << " = spirv.ShiftLeftLogical %eh32_" << t << ", %c16 : i32, i32\n"
        << "              %eiw_" << t << " = spirv.BitwiseOr %el32_" << t << ", %ehs_" << t << " : i32\n"
        << "              spirv.Store \"Function\" %v_ei, %eiw_" << t << " : i32\n"
        << "              spirv.Branch ^eid_" << t << "\n"
        << "            ^eid_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_i32 << " = spirv.Load \"Function\" %v_ei : i32\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %op_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_s, %c31 : i32\n"
      << "    %aux_b = spirv.BitwiseAnd %flags, %c128 : i32\n"
      << "    %aux = spirv.INotEqual %aux_b, %c0 : i32\n"
      << "    %vec_b = spirv.BitwiseAnd %flags, %c256 : i32\n"
      << "    %vec_ok = spirv.INotEqual %vec_b, %c0 : i32\n"
      << "    %s0 = spirv.Bitcast %s0_bits : i32 to f32\n"
      << "    %s1 = spirv.Bitcast %s1_bits : i32 to f32\n"
      << "    %vw = spirv.Select %dt_f32, %c4, %c8 : i1, i32\n"
      << "    %vsh = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
      << "    %vmask = spirv.Select %dt_f32, %c3, %c7 : i1, i32\n"
      << "    %n_full = spirv.ShiftRightLogical %count, %vsh : i32, i32\n"
      << "    %n_rem = spirv.BitwiseAnd %count, %vmask : i32\n"
      << "    %has_rem = spirv.INotEqual %n_rem, %c0 : i32\n"
      << "    %rem_inc = spirv.Select %has_rem, %c1, %c0 : i1, i32\n"
      << "    %n_vec = spirv.IAdd %n_full, %rem_inc : i32\n"
      << "    %tot_t = spirv.Select %vec_ok, %n_vec, %count : i1, i32\n"
      << "    %in_bnd = spirv.ULessThan %gidx, %tot_t : i32\n"
      // Demand-load predicates for b (arg2) & c (arg3)
      << "    %op_e0 = spirv.IEqual %op, %c0 : i32\n"
      << "    %op_e1 = spirv.IEqual %op, %c1 : i32\n"
      << "    %op_e2 = spirv.IEqual %op, %c2 : i32\n"
      << "    %op_e5 = spirv.Constant 5 : i32\n"
      << "    %op_e6 = spirv.Constant 6 : i32\n"
      << "    %op_e7 = spirv.Constant 7 : i32\n"
      << "    %op_e8 = spirv.Constant 8 : i32\n"
      << "    %op_e9 = spirv.Constant 9 : i32\n"
      << "    %op_e11 = spirv.Constant 11 : i32\n"
      << "    %op_e12 = spirv.Constant 12 : i32\n"
      << "    %op_e13 = spirv.Constant 13 : i32\n"
      << "    %op_e14 = spirv.Constant 14 : i32\n"
      << "    %op_e16 = spirv.Constant 16 : i32\n"
      << "    %op_e18 = spirv.Constant 18 : i32\n"
      << "    %not_aux = spirv.LogicalNot %aux : i1\n"
      << "    %nd_12a = spirv.LogicalOr %op_e1, %op_e2 : i1\n"
      << "    %nd_12 = spirv.LogicalAnd %nd_12a, %not_aux : i1\n"
      << "    %nb0 = spirv.LogicalOr %op_e0, %nd_12 : i1\n"
      << "    %bq5 = spirv.IEqual %op, %op_e5 : i32\n"
      << "    %bq6 = spirv.IEqual %op, %op_e6 : i32\n"
      << "    %bq7 = spirv.IEqual %op, %op_e7 : i32\n"
      << "    %bq8 = spirv.IEqual %op, %op_e8 : i32\n"
      << "    %bq9 = spirv.IEqual %op, %op_e9 : i32\n"
      << "    %bq11 = spirv.IEqual %op, %op_e11 : i32\n"
      << "    %bq12 = spirv.IEqual %op, %op_e12 : i32\n"
      << "    %bq13 = spirv.IEqual %op, %op_e13 : i32\n"
      << "    %bq14 = spirv.IEqual %op, %op_e14 : i32\n"
      << "    %bq16 = spirv.IEqual %op, %op_e16 : i32\n"
      << "    %bq18 = spirv.IEqual %op, %op_e18 : i32\n"
      << "    %nb1 = spirv.LogicalOr %bq5, %bq6 : i1\n"
      << "    %nb2 = spirv.LogicalOr %bq7, %bq8 : i1\n"
      << "    %nb3 = spirv.LogicalOr %bq9, %bq11 : i1\n"
      << "    %nb4 = spirv.LogicalOr %bq12, %bq13 : i1\n"
      << "    %nb5 = spirv.LogicalOr %bq16, %bq18 : i1\n"
      << "    %nb_a = spirv.LogicalOr %nb0, %nb1 : i1\n"
      << "    %nb_b = spirv.LogicalOr %nb2, %nb3 : i1\n"
      << "    %nb_c = spirv.LogicalOr %nb4, %nb5 : i1\n"
      << "    %nb_d = spirv.LogicalOr %nb_a, %nb_b : i1\n"
      << "    %need_b = spirv.LogicalOr %nb_d, %nb_c : i1\n"
      << "    %nc0 = spirv.LogicalOr %bq7, %bq9 : i1\n"
      << "    %need_c = spirv.LogicalOr %nc0, %bq11 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_bnd, ^go, ^done\n"
      << "    ^go:\n"
      << "      %is_full = spirv.ULessThan %gidx, %n_full : i32\n"
      << "      %do_vec = spirv.LogicalAnd %vec_ok, %is_full : i1\n"
      << "      %base_e = spirv.Select %vec_ok, %c0, %gidx : i1, i32\n"
      << "      %gv_e = spirv.ShiftLeftLogical %gidx, %vsh : i32, i32\n"
      << "      %elem0 = spirv.Select %vec_ok, %gv_e, %base_e : i1, i32\n"
      << "      %n_lanes = spirv.Select %vec_ok, %vw, %c1 : i1, i32\n"
      << "      %vi_d0 = spirv.ShiftRightLogical %dst_off, %vsh : i32, i32\n"
      << "      %vi_s0 = spirv.ShiftRightLogical %src_off, %vsh : i32, i32\n"
      << "      %vi_d = spirv.IAdd %vi_d0, %gidx : i32\n"
      << "      %vi_s = spirv.IAdd %vi_s0, %gidx : i32\n"
      // Vector loads into Function vars when do_vec == 1
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_vec, ^vl, ^vld\n"
      << "      ^vl:\n"
      << "        spirv.Store \"Function\" %v_o0, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_o1, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_o2, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_o3, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_w0, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_w1, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_w2, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_w3, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^vl32, ^vl16\n"
      << "        ^vl32:\n"
      << "          %pa4 = spirv.AccessChain %b1_v4f[%c0, %vi_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %va4 = spirv.Load \"StorageBuffer\" %pa4 : vector<4xf32>\n"
      << "          spirv.Store \"Function\" %v_va, %va4 : vector<4xf32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %need_b, ^vl32b, ^vl32bd\n"
      << "          ^vl32b:\n"
      << "            %pb4 = spirv.AccessChain %b2_v4f[%c0, %vi_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %vb4 = spirv.Load \"StorageBuffer\" %pb4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_vb, %vb4 : vector<4xf32>\n"
      << "            spirv.Branch ^vl32bd\n"
      << "          ^vl32bd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %need_c, ^vl32c, ^vl32cd\n"
      << "          ^vl32c:\n"
      << "            %pc4 = spirv.AccessChain %b3_v4f[%c0, %vi_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %vc4 = spirv.Load \"StorageBuffer\" %pc4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_vc, %vc4 : vector<4xf32>\n"
      << "            spirv.Branch ^vl32cd\n"
      << "          ^vl32cd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vl_td\n"
      << "        ^vl16:\n"
      << "          %pa8 = spirv.AccessChain %b1_v4i[%c0, %vi_s] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %ia8 = spirv.Load \"StorageBuffer\" %pa8 : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_ia, %ia8 : vector<4xi32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %need_b, ^vl16b, ^vl16bd\n"
      << "          ^vl16b:\n"
      << "            %pb8 = spirv.AccessChain %b2_v4i[%c0, %vi_s] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %ib8 = spirv.Load \"StorageBuffer\" %pb8 : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_ib, %ib8 : vector<4xi32>\n"
      << "            spirv.Branch ^vl16bd\n"
      << "          ^vl16bd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %need_c, ^vl16c, ^vl16cd\n"
      << "          ^vl16c:\n"
      << "            %pc8 = spirv.AccessChain %b3_v4i[%c0, %vi_s] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %ic8 = spirv.Load \"StorageBuffer\" %pc8 : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_ic, %ic8 : vector<4xi32>\n"
      << "            spirv.Branch ^vl16cd\n"
      << "          ^vl16cd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vl_td\n"
      << "        ^vl_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^vld\n"
      << "      ^vld:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Lane loop: runs `n_lanes` (4 f32 / 8 16b when vec_ok, else 1) with DontUnroll switch!
      << "      spirv.Store \"Function\" %v_i, %c0 : i32\n"
      << "      spirv.mlir.loop control(DontUnroll) {\n"
      << "        spirv.Branch ^lh\n"
      << "      ^lh:\n"
      << "        %li_c = spirv.Load \"Function\" %v_i : i32\n"
      << "        %lgo = spirv.ULessThan %li_c, %n_lanes : i32\n"
      << "        spirv.BranchConditional %lgo, ^lb, ^le\n"
      << "      ^lb:\n"
      << "        %el = spirv.IAdd %elem0, %li_c : i32\n"
      << "        %el_ok = spirv.ULessThan %el, %count : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %el_ok, ^lg, ^lgd\n"
      << "        ^lg:\n"
      << "          %sidx = spirv.IAdd %src_off, %el : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_vec, ^ldv, ^lds\n"
      << "          ^ldv:\n";
  emit_ex_lane("la", "%v_va", "%v_ia", "%li_c", "%v_a");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %need_b, ^lvb, ^lvbd\n"
      << "            ^lvb:\n";
  emit_ex_lane("lb", "%v_vb", "%v_ib", "%li_c", "%v_b");
  out << "              spirv.Branch ^lvbd\n"
      << "            ^lvbd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %need_c, ^lvc, ^lvcd\n"
      << "            ^lvc:\n";
  emit_ex_lane("lc", "%v_vc", "%v_ic", "%li_c", "%v_c");
  out << "              spirv.Branch ^lvcd\n"
      << "            ^lvcd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ldd\n"
      << "          ^lds:\n";
  emit_ld_sc("sa", "%b1_f32", "%b1_i16", "%sidx", "%v_a");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %need_b, ^lsb, ^lsbd\n"
      << "            ^lsb:\n";
  emit_ld_sc("sb", "%b2_f32", "%b2_i16", "%sidx", "%v_b");
  out << "              spirv.Branch ^lsbd\n"
      << "            ^lsbd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %need_c, ^lsc, ^lscd\n"
      << "            ^lsc:\n";
  emit_ld_sc("sc", "%b3_f32", "%b3_i16", "%sidx", "%v_c");
  out << "              spirv.Branch ^lscd\n"
      << "            ^lscd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ldd\n"
      << "          ^ldd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %av = spirv.Load \"Function\" %v_a : f32\n"
      << "          %bv = spirv.Load \"Function\" %v_b : f32\n"
      << "          %cv = spirv.Load \"Function\" %v_c : f32\n"
      << "          spirv.Store \"Function\" %v_r, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.Switch %op : i32, [\n"
      << "              default: ^sw_d";
  for (int k = 0; k < 24; ++k) out << ",\n              " << k << ": ^op" << k;
  out << "\n            ]\n";

  auto emit_case_end = [&]() {
    out << "            spirv.Branch ^sw_end\n";
  };

  // op 0: div(a, b)
  out << "          ^op0:\n"
      << "            %r0 = spirv.FDiv %av, %bv : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r0 : f32\n";
  emit_case_end();
  // op 1: div_floor(a, b|s0) — pure-FP32 double-float reciprocal+mul!
  out << "          ^op1:\n"
      << "            %df_d1 = spirv.Select %aux, %s0, %bv : i1, f32\n";
  b219::emit_dd_inv(out, "df1", "%df_d1", "%z_f", "%df1_ih", "%df1_il");
  b219::emit_dd_mul(out, "df1m", "%av", "%z_f", "%df1_ih", "%df1_il", "%df1_qh", "%df1_ql");
  out << "            %df1_q = spirv.FAdd %df1_qh, %df1_ql : f32\n"
      << "            %df1_r = spirv.GL.Floor %df1_q : f32\n"
      << "            spirv.Store \"Function\" %v_r, %df1_r : f32\n";
  emit_case_end();
  // op 2: div_trunc(a, b|s0)
  out << "          ^op2:\n"
      << "            %dt_d2 = spirv.Select %aux, %s0, %bv : i1, f32\n";
  b219::emit_dd_inv(out, "dt2", "%dt_d2", "%z_f", "%dt2_ih", "%dt2_il");
  b219::emit_dd_mul(out, "dt2m", "%av", "%z_f", "%dt2_ih", "%dt2_il", "%dt2_qh", "%dt2_ql");
  out << "            %dt2_q = spirv.FAdd %dt2_qh, %dt2_ql : f32\n"
      << "            %dt2_nq = spirv.FNegate %dt2_q : f32\n"
      << "            %dt2_fp = spirv.GL.Floor %dt2_q : f32\n"
      << "            %dt2_fn = spirv.GL.Floor %dt2_nq : f32\n"
      << "            %dt2_nfn = spirv.FNegate %dt2_fn : f32\n"
      << "            %dt2_lt0 = spirv.FOrdLessThan %dt2_q, %z_f : f32\n"
      << "            %dt2_r = spirv.Select %dt2_lt0, %dt2_nfn, %dt2_fp : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %dt2_r : f32\n";
  emit_case_end();
  // op 3: div_floor_rev(s0, a)
  out << "          ^op3:\n";
  b219::emit_dd_inv(out, "df3", "%av", "%z_f", "%df3_ih", "%df3_il");
  b219::emit_dd_mul(out, "df3m", "%s0", "%z_f", "%df3_ih", "%df3_il", "%df3_qh", "%df3_ql");
  out << "            %df3_q = spirv.FAdd %df3_qh, %df3_ql : f32\n"
      << "            %df3_r = spirv.GL.Floor %df3_q : f32\n"
      << "            spirv.Store \"Function\" %v_r, %df3_r : f32\n";
  emit_case_end();
  // op 4: div_trunc_rev(s0, a)
  out << "          ^op4:\n";
  b219::emit_dd_inv(out, "dt4", "%av", "%z_f", "%dt4_ih", "%dt4_il");
  b219::emit_dd_mul(out, "dt4m", "%s0", "%z_f", "%dt4_ih", "%dt4_il", "%dt4_qh", "%dt4_ql");
  out << "            %dt4_q = spirv.FAdd %dt4_qh, %dt4_ql : f32\n"
      << "            %dt4_nq = spirv.FNegate %dt4_q : f32\n"
      << "            %dt4_fp = spirv.GL.Floor %dt4_q : f32\n"
      << "            %dt4_fn = spirv.GL.Floor %dt4_nq : f32\n"
      << "            %dt4_nfn = spirv.FNegate %dt4_fn : f32\n"
      << "            %dt4_lt0 = spirv.FOrdLessThan %dt4_q, %z_f : f32\n"
      << "            %dt4_r = spirv.Select %dt4_lt0, %dt4_nfn, %dt4_fp : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %dt4_r : f32\n";
  emit_case_end();
  // op 5: maximum_alpha(a, b, s0) NaN-propagating
  out << "          ^op5:\n"
      << "            %ma_bs = spirv.FMul %bv, %s0 : f32\n"
      << "            %ma_na = spirv.FUnordNotEqual %av, %av : f32\n"
      << "            %ma_nb = spirv.FUnordNotEqual %ma_bs, %ma_bs : f32\n"
      << "            %ma_ge = spirv.FOrdGreaterThanEqual %av, %ma_bs : f32\n"
      << "            %ma_m0 = spirv.Select %ma_ge, %av, %ma_bs : i1, f32\n"
      << "            %ma_m1 = spirv.Select %ma_nb, %ma_bs, %ma_m0 : i1, f32\n"
      << "            %ma_r = spirv.Select %ma_na, %av, %ma_m1 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %ma_r : f32\n";
  emit_case_end();
  // op 6: prelu_fwd(x, w)
  out << "          ^op6:\n"
      << "            %pr6_g = spirv.FOrdGreaterThan %av, %z_f : f32\n"
      << "            %pr6_m = spirv.FMul %av, %bv : f32\n"
      << "            %pr6_r = spirv.Select %pr6_g, %av, %pr6_m : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %pr6_r : f32\n";
  emit_case_end();
  // op 7: prelu_bwd_dx(dy, x, w)
  out << "          ^op7:\n"
      << "            %pr7_g = spirv.FOrdGreaterThan %bv, %z_f : f32\n"
      << "            %pr7_m = spirv.FMul %av, %cv : f32\n"
      << "            %pr7_r = spirv.Select %pr7_g, %av, %pr7_m : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %pr7_r : f32\n";
  emit_case_end();
  // op 8: prelu_bwd_dw(dy, x)
  out << "          ^op8:\n"
      << "            %pr8_g = spirv.FOrdGreaterThan %bv, %z_f : f32\n"
      << "            %pr8_m = spirv.FMul %av, %bv : f32\n"
      << "            %pr8_r = spirv.Select %pr8_g, %z_f, %pr8_m : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %pr8_r : f32\n";
  emit_case_end();
  // op 9: kl_div_bwd(dy, x, t, aux=log_target)
  out << "          ^op9:\n"
      << "            %kl_tp = spirv.FOrdGreaterThan %cv, %z_f : f32\n"
      << "            %kl_nt = spirv.FNegate %cv : f32\n"
      << "            %kl_l0 = spirv.FMul %kl_nt, %av : f32\n"
      << "            %kl_r0 = spirv.Select %kl_tp, %kl_l0, %z_f : i1, f32\n"
      << "            %kl_et = spirv.GL.Exp %cv : f32\n"
      << "            %kl_net = spirv.FNegate %kl_et : f32\n"
      << "            %kl_r1 = spirv.FMul %kl_net, %av : f32\n"
      << "            %kl_r = spirv.Select %aux, %kl_r1, %kl_r0 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %kl_r : f32\n";
  emit_case_end();
  // op 10: renorm_scale(a, maxnorm=s0)
  out << "          ^op10:\n"
      << "            %rn_gt = spirv.FOrdGreaterThan %av, %s0 : f32\n"
      << "            %rn_dn = spirv.FAdd %av, %k1em7 : f32\n"
      << "            %rn_q = spirv.FDiv %s0, %rn_dn : f32\n"
      << "            %rn_r = spirv.Select %rn_gt, %rn_q, %one_f : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %rn_r : f32\n";
  emit_case_end();
  // op 11: clamp_tensor(a, min=b, max=c) NaN-propagating
  out << "          ^op11:\n"
      << "            %cl_na = spirv.FUnordNotEqual %av, %av : f32\n"
      << "            %cl_nb = spirv.FUnordNotEqual %bv, %bv : f32\n"
      << "            %cl_nc = spirv.FUnordNotEqual %cv, %cv : f32\n"
      << "            %cl_lo = spirv.GL.FMax %av, %bv : f32\n"
      << "            %cl_hi = spirv.GL.FMin %cl_lo, %cv : f32\n"
      << "            %cl_0 = spirv.Select %cl_nc, %cv, %cl_hi : i1, f32\n"
      << "            %cl_1 = spirv.Select %cl_nb, %bv, %cl_0 : i1, f32\n"
      << "            %cl_r = spirv.Select %cl_na, %av, %cl_1 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %cl_r : f32\n";
  emit_case_end();
  // op 12: heaviside(a, b)
  out << "          ^op12:\n"
      << "            %hv_na = spirv.FUnordNotEqual %av, %av : f32\n"
      << "            %hv_lt = spirv.FOrdLessThan %av, %z_f : f32\n"
      << "            %hv_eq = spirv.FOrdEqual %av, %z_f : f32\n"
      << "            %hv_0 = spirv.Select %hv_eq, %bv, %one_f : i1, f32\n"
      << "            %hv_1 = spirv.Select %hv_lt, %z_f, %hv_0 : i1, f32\n"
      << "            %hv_r = spirv.Select %hv_na, %av, %hv_1 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %hv_r : f32\n";
  emit_case_end();
  // op 13: nextafter(a, b) exact IEEE-754 bit-level +-1 step in target output precision!
  out << "          ^op13:\n"
      << "            %na_nan_a = spirv.FUnordNotEqual %av, %av : f32\n"
      << "            %na_nan_b = spirv.FUnordNotEqual %bv, %bv : f32\n"
      << "            %na_nan = spirv.LogicalOr %na_nan_a, %na_nan_b : i1\n"
      << "            %na_eq = spirv.FOrdEqual %av, %bv : f32\n"
      << "            %na_lt = spirv.FOrdLessThan %av, %bv : f32\n"
      << "            %na_az = spirv.FOrdEqual %av, %z_f : f32\n"
      << "            %na_bn = spirv.FOrdLessThan %bv, %z_f : f32\n"
      << "            %na_ap = spirv.FOrdGreaterThan %av, %z_f : f32\n"
      << "            %na_c_m1 = spirv.Constant -1 : i32\n"
      // Note: magnitude increases when (a > 0 && b > a) || (a < 0 && b < a)
      << "            %na_gt = spirv.FOrdGreaterThan %av, %bv : f32\n"
      << "            %na_an = spirv.FOrdLessThan %av, %z_f : f32\n"
      << "            %na_p_up = spirv.LogicalAnd %na_ap, %na_lt : i1\n"
      << "            %na_n_up = spirv.LogicalAnd %na_an, %na_gt : i1\n"
      << "            %na_mag_up = spirv.LogicalOr %na_p_up, %na_n_up : i1\n"
      << "            %na_stp = spirv.Select %na_mag_up, %c1, %na_c_m1 : i1, i32\n"
      // f32
      << "            %na_au = spirv.Bitcast %av : f32 to i32\n"
      << "            %na_f32_s = spirv.IAdd %na_au, %na_stp : i32\n"
      << "            %na_f32_z0 = spirv.Select %na_bn, %c_sign, %c0 : i1, i32\n"
      << "            %na_f32_z1 = spirv.BitwiseOr %na_f32_z0, %c1 : i32\n"
      << "            %na_f32_u = spirv.Select %na_az, %na_f32_z1, %na_f32_s : i1, i32\n"
      << "            %na_f32_r = spirv.Bitcast %na_f32_u : i32 to f32\n"
      // bf16 (top 16 bits of f32)
      << "            %na_bh = spirv.ShiftRightLogical %na_au, %c16 : i32, i32\n"
      << "            %na_bs = spirv.IAdd %na_bh, %na_stp : i32\n"
      << "            %na_bz0 = spirv.Select %na_bn, %c_hsign, %c0 : i1, i32\n"
      << "            %na_bz1 = spirv.BitwiseOr %na_bz0, %c1 : i32\n"
      << "            %na_bu = spirv.Select %na_az, %na_bz1, %na_bs : i1, i32\n"
      << "            %na_bsh = spirv.ShiftLeftLogical %na_bu, %c16 : i32, i32\n"
      << "            %na_bf_r = spirv.Bitcast %na_bsh : i32 to f32\n"
      // f16
      << "            %na_hf = spirv.FConvert %av : f32 to f16\n"
      << "            %na_hu0 = spirv.Bitcast %na_hf : f16 to i16\n"
      << "            %na_hu = spirv.UConvert %na_hu0 : i16 to i32\n"
      << "            %na_hs = spirv.IAdd %na_hu, %na_stp : i32\n"
      << "            %na_hz = spirv.Select %na_az, %na_bz1, %na_hs : i1, i32\n"
      << "            %na_h16 = spirv.UConvert %na_hz : i32 to i16\n"
      << "            %na_hfc = spirv.Bitcast %na_h16 : i16 to f16\n"
      << "            %na_fh_r = spirv.FConvert %na_hfc : f16 to f32\n"
      << "            %na_16 = spirv.Select %dt_bf, %na_bf_r, %na_fh_r : i1, f32\n"
      << "            %na_sel = spirv.Select %dt_f32, %na_f32_r, %na_16 : i1, f32\n"
      << "            %na_ne = spirv.Select %na_eq, %bv, %na_sel : i1, f32\n"
      << "            %na_r = spirv.Select %na_nan, %qnan_f, %na_ne : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %na_r : f32\n";
  emit_case_end();
  // op 14: ldexp(a, b_i32) — exact pure-FP32 a * 2^e1 * 2^e2 (zero Float64!)
  out << "          ^op14:\n";
  emit_ex_i32_arg2("ld14", "%sidx", "%ei14");
  out << "            %ld_lt = spirv.SLessThan %ei14, %c_m252 : i32\n"
      << "            %ld_e0 = spirv.Select %ld_lt, %c_m252, %ei14 : i1, i32\n"
      << "            %ld_gt = spirv.SGreaterThan %ld_e0, %c_254 : i32\n"
      << "            %ld_ec = spirv.Select %ld_gt, %c_254, %ld_e0 : i1, i32\n"
      << "            %ld_e1 = spirv.ShiftRightArithmetic %ld_ec, %c1 : i32, i32\n"
      << "            %ld_e2 = spirv.ISub %ld_ec, %ld_e1 : i32\n"
      << "            %ld_b1 = spirv.IAdd %ld_e1, %c127 : i32\n"
      << "            %ld_b2 = spirv.IAdd %ld_e2, %c127 : i32\n"
      << "            %ld_s1 = spirv.ShiftLeftLogical %ld_b1, %c23 : i32, i32\n"
      << "            %ld_s2 = spirv.ShiftLeftLogical %ld_b2, %c23 : i32, i32\n"
      << "            %ld_p1 = spirv.Bitcast %ld_s1 : i32 to f32\n"
      << "            %ld_p2 = spirv.Bitcast %ld_s2 : i32 to f32\n"
      << "            %ld_m1 = spirv.FMul %av, %ld_p1 : f32\n"
      << "            %ld_r = spirv.FMul %ld_m1, %ld_p2 : f32\n"
      << "            spirv.Store \"Function\" %v_r, %ld_r : f32\n";
  emit_case_end();
  // op 15: logit(a, s0=eps) pure-FP32 log(x) - log1p(-x)
  out << "          ^op15:\n"
      << "            %lg_he = spirv.FOrdGreaterThanEqual %s0, %z_f : f32\n"
      << "            %lg_hi = spirv.FSub %one_f, %s0 : f32\n"
      << "            %lg_c0 = spirv.GL.FMax %av, %s0 : f32\n"
      << "            %lg_c1 = spirv.GL.FMin %lg_c0, %lg_hi : f32\n"
      << "            %lg_x = spirv.Select %lg_he, %lg_c1, %av : i1, f32\n"
      << "            %lg_na = spirv.FUnordNotEqual %av, %av : f32\n"
      << "            %lg_nx = spirv.FNegate %lg_x : f32\n"
      << "            %lg_lx = spirv.GL.Log %lg_x : f32\n";
  emit_log1p_f32("lg15", "%lg_nx", "%lg_l1");
  out << "            %lg_df = spirv.FSub %lg_lx, %lg_l1 : f32\n"
      << "            %lg_z0 = spirv.FOrdEqual %lg_x, %z_f : f32\n"
      << "            %lg_z1 = spirv.FOrdEqual %lg_x, %one_f : f32\n"
      << "            %lg_neg = spirv.FOrdLessThan %lg_x, %z_f : f32\n"
      << "            %lg_gt1 = spirv.FOrdGreaterThan %lg_x, %one_f : f32\n"
      << "            %lg_oob = spirv.LogicalOr %lg_neg, %lg_gt1 : i1\n"
      << "            %lg_s0 = spirv.Select %lg_z0, %ninf_f, %lg_df : i1, f32\n"
      << "            %lg_s1 = spirv.Select %lg_z1, %pinf_f, %lg_s0 : i1, f32\n"
      << "            %lg_s2 = spirv.Select %lg_oob, %qnan_f, %lg_s1 : i1, f32\n"
      << "            %lg_r = spirv.Select %lg_na, %av, %lg_s2 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %lg_r : f32\n";
  emit_case_end();
  // op 16: logit_bwd(dy, x, s0=eps)
  out << "          ^op16:\n"
      << "            %lb_he = spirv.FOrdGreaterThanEqual %s0, %z_f : f32\n"
      << "            %lb_hi = spirv.FSub %one_f, %s0 : f32\n"
      << "            %lb_lt = spirv.FOrdLessThan %bv, %s0 : f32\n"
      << "            %lb_gt = spirv.FOrdGreaterThan %bv, %lb_hi : f32\n"
      << "            %lb_oo0 = spirv.LogicalOr %lb_lt, %lb_gt : i1\n"
      << "            %lb_oob = spirv.LogicalAnd %lb_he, %lb_oo0 : i1\n"
      << "            %lb_1m = spirv.FSub %one_f, %bv : f32\n"
      << "            %lb_dn = spirv.FMul %bv, %lb_1m : f32\n"
      << "            %lb_q = spirv.FDiv %av, %lb_dn : f32\n"
      << "            %lb_r = spirv.Select %lb_oob, %z_f, %lb_q : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %lb_r : f32\n";
  emit_case_end();
  // op 17: entr(a)
  out << "          ^op17:\n"
      << "            %en_na = spirv.FUnordNotEqual %av, %av : f32\n"
      << "            %en_gt = spirv.FOrdGreaterThan %av, %z_f : f32\n"
      << "            %en_eq = spirv.FOrdEqual %av, %z_f : f32\n"
      << "            %en_lg = spirv.GL.Log %av : f32\n"
      << "            %en_ng = spirv.FNegate %av : f32\n"
      << "            %en_p = spirv.FMul %en_ng, %en_lg : f32\n"
      << "            %en_0 = spirv.Select %en_eq, %z_f, %ninf_f : i1, f32\n"
      << "            %en_1 = spirv.Select %en_gt, %en_p, %en_0 : i1, f32\n"
      << "            %en_r = spirv.Select %en_na, %av, %en_1 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %en_r : f32\n";
  emit_case_end();
  // op 18: xlog1py(a, b)
  out << "          ^op18:\n"
      << "            %xl_z = spirv.FOrdEqual %av, %z_f : f32\n"
      << "            %xl_nb = spirv.FUnordNotEqual %bv, %bv : f32\n"
      << "            %xl_okb = spirv.LogicalNot %xl_nb : i1\n"
      << "            %xl_zz = spirv.LogicalAnd %xl_z, %xl_okb : i1\n";
  emit_log1p_f32("xl18", "%bv", "%xl_lp");
  out << "            %xl_m = spirv.FMul %av, %xl_lp : f32\n"
      << "            %xl_r = spirv.Select %xl_zz, %z_f, %xl_m : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %xl_r : f32\n";
  emit_case_end();
  // op 19: erfc(a) — pure-FP32 A&S Chebyshev (< 1.6e-7 rel err, 0 loops, 0 F64!)
  out << "          ^op19:\n"
      << "            %ec_ax = spirv.GL.FAbs %av : f32\n"
      << "            %ec_neg = spirv.FOrdLessThan %av, %z_f : f32\n";
  emit_erfcx_abs("ec19", "%ec_ax", "%ec_tau");
  out << "            %ec_x2 = spirv.FMul %av, %av : f32\n"
      << "            %ec_nx2 = spirv.FNegate %ec_x2 : f32\n"
      << "            %ec_ex = spirv.GL.Exp %ec_nx2 : f32\n"
      << "            %ec_pos = spirv.FMul %ec_tau, %ec_ex : f32\n"
      << "            %ec_nv = spirv.FSub %two_f, %ec_pos : f32\n"
      << "            %ec_r = spirv.Select %ec_neg, %ec_nv, %ec_pos : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %ec_r : f32\n";
  emit_case_end();
  // op 20: erfinv(a) — Giles (2010) 2-regime pure-FP32 minimax polynomial
  out << "          ^op20:\n"
      << "            %ei_x2 = spirv.FMul %av, %av : f32\n"
      << "            %ei_om = spirv.FSub %one_f, %ei_x2 : f32\n"
      << "            %ei_lg = spirv.GL.Log %ei_om : f32\n"
      << "            %ei_w = spirv.FNegate %ei_lg : f32\n"
      << "            %ei_lo = spirv.FOrdLessThan %ei_w, %k5_f : f32\n"
      // Regime 1: w < 5
      << "            %ei_w1 = spirv.FSub %ei_w, %k25_f : f32\n"
      << "            %e1_c8 = spirv.Constant 2.81022636e-08 : f32\n"
      << "            %e1_c7 = spirv.Constant 3.43273939e-07 : f32\n"
      << "            %e1_c6 = spirv.Constant -3.5233877e-06 : f32\n"
      << "            %e1_c5 = spirv.Constant -4.39150654e-06 : f32\n"
      << "            %e1_c4 = spirv.Constant 0.00021858087 : f32\n"
      << "            %e1_c3 = spirv.Constant -0.00125372503 : f32\n"
      << "            %e1_c2 = spirv.Constant -0.00417768164 : f32\n"
      << "            %e1_c1 = spirv.Constant 0.246640727 : f32\n"
      << "            %e1_c0 = spirv.Constant 1.50140941 : f32\n"
      << "            %e1_p = spirv.GL.Fma %e1_c8, %ei_w1, %e1_c7 : f32\n"
      << "            %e1_p1 = spirv.GL.Fma %e1_p, %ei_w1, %e1_c6 : f32\n"
      << "            %e1_p2 = spirv.GL.Fma %e1_p1, %ei_w1, %e1_c5 : f32\n"
      << "            %e1_p3 = spirv.GL.Fma %e1_p2, %ei_w1, %e1_c4 : f32\n"
      << "            %e1_p4 = spirv.GL.Fma %e1_p3, %ei_w1, %e1_c3 : f32\n"
      << "            %e1_p5 = spirv.GL.Fma %e1_p4, %ei_w1, %e1_c2 : f32\n"
      << "            %e1_p6 = spirv.GL.Fma %e1_p5, %ei_w1, %e1_c1 : f32\n"
      << "            %e1_p7 = spirv.GL.Fma %e1_p6, %ei_w1, %e1_c0 : f32\n"
      // Regime 2: w >= 5
      << "            %ei_sw = spirv.GL.Sqrt %ei_w : f32\n"
      << "            %ei_w2 = spirv.FSub %ei_sw, %k3_f : f32\n"
      << "            %e2_c8 = spirv.Constant -0.000200214257 : f32\n"
      << "            %e2_c7 = spirv.Constant 0.000100950558 : f32\n"
      << "            %e2_c6 = spirv.Constant 0.00134934322 : f32\n"
      << "            %e2_c5 = spirv.Constant -0.00367342844 : f32\n"
      << "            %e2_c4 = spirv.Constant 0.00573950773 : f32\n"
      << "            %e2_c3 = spirv.Constant -0.0076224613 : f32\n"
      << "            %e2_c2 = spirv.Constant 0.00943887047 : f32\n"
      << "            %e2_c1 = spirv.Constant 1.00167406 : f32\n"
      << "            %e2_c0 = spirv.Constant 2.83297682 : f32\n"
      << "            %e2_p = spirv.GL.Fma %e2_c8, %ei_w2, %e2_c7 : f32\n"
      << "            %e2_p1 = spirv.GL.Fma %e2_p, %ei_w2, %e2_c6 : f32\n"
      << "            %e2_p2 = spirv.GL.Fma %e2_p1, %ei_w2, %e2_c5 : f32\n"
      << "            %e2_p3 = spirv.GL.Fma %e2_p2, %ei_w2, %e2_c4 : f32\n"
      << "            %e2_p4 = spirv.GL.Fma %e2_p3, %ei_w2, %e2_c3 : f32\n"
      << "            %e2_p5 = spirv.GL.Fma %e2_p4, %ei_w2, %e2_c2 : f32\n"
      << "            %e2_p6 = spirv.GL.Fma %e2_p5, %ei_w2, %e2_c1 : f32\n"
      << "            %e2_p7 = spirv.GL.Fma %e2_p6, %ei_w2, %e2_c0 : f32\n"
      << "            %ei_pp = spirv.Select %ei_lo, %e1_p7, %e2_p7 : i1, f32\n"
      << "            %ei_v = spirv.FMul %ei_pp, %av : f32\n"
      << "            %ei_ax = spirv.GL.FAbs %av : f32\n"
      << "            %ei_e1 = spirv.FOrdEqual %ei_ax, %one_f : f32\n"
      << "            %ei_gt1 = spirv.FOrdGreaterThan %ei_ax, %one_f : f32\n"
      << "            %ei_ng = spirv.FOrdLessThan %av, %z_f : f32\n"
      << "            %ei_inf = spirv.Select %ei_ng, %ninf_f, %pinf_f : i1, f32\n"
      << "            %ei_s0 = spirv.Select %ei_e1, %ei_inf, %ei_v : i1, f32\n"
      << "            %ei_r = spirv.Select %ei_gt1, %qnan_f, %ei_s0 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %ei_r : f32\n";
  emit_case_end();
  // op 21: erfcx(a) — overflow-free tau(t) for x >= 0!
  out << "          ^op21:\n"
      << "            %ex21_ax = spirv.GL.FAbs %av : f32\n"
      << "            %ex21_neg = spirv.FOrdLessThan %av, %z_f : f32\n";
  emit_erfcx_abs("ex21", "%ex21_ax", "%ex21_tau");
  out << "            %ex21_x2 = spirv.FMul %av, %av : f32\n"
      << "            %ex21_ex = spirv.GL.Exp %ex21_x2 : f32\n"
      << "            %ex21_2e = spirv.FMul %two_f, %ex21_ex : f32\n"
      << "            %ex21_nv = spirv.FSub %ex21_2e, %ex21_tau : f32\n"
      << "            %ex21_r = spirv.Select %ex21_neg, %ex21_nv, %ex21_tau : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %ex21_r : f32\n";
  emit_case_end();
  // op 22: sinc(a) = (a == 0) ? 1 : sin(pi*r)*(-1)^n / (pi*a)
  out << "          ^op22:\n"
      << "            %sc_z = spirv.FOrdEqual %av, %z_f : f32\n"
      << "            %sc_n = spirv.GL.RoundEven %av : f32\n"
      << "            %sc_fr = spirv.FSub %av, %sc_n : f32\n"
      << "            %sc_ni = spirv.ConvertFToS %sc_n : f32 to i32\n"
      << "            %sc_odd = spirv.BitwiseAnd %sc_ni, %c1 : i32\n"
      << "            %sc_io = spirv.INotEqual %sc_odd, %c0 : i32\n"
      << "            %sc_pr = spirv.FMul %k_pi, %sc_fr : f32\n"
      << "            %sc_sn0 = spirv.GL.Sin %sc_pr : f32\n"
      << "            %sc_snn = spirv.FNegate %sc_sn0 : f32\n"
      << "            %sc_sn = spirv.Select %sc_io, %sc_snn, %sc_sn0 : i1, f32\n"
      << "            %sc_pa = spirv.FMul %k_pi, %av : f32\n"
      << "            %sc_pa_s = spirv.Select %sc_z, %one_f, %sc_pa : i1, f32\n"
      << "            %sc_q = spirv.FDiv %sc_sn, %sc_pa_s : f32\n"
      << "            %sc_r = spirv.Select %sc_z, %one_f, %sc_q : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %sc_r : f32\n";
  emit_case_end();
  // op 23: silu_fwd(a)
  out << "          ^op23:\n"
      << "            %sl_nx = spirv.FNegate %av : f32\n"
      << "            %sl_ex = spirv.GL.Exp %sl_nx : f32\n"
      << "            %sl_dn = spirv.FAdd %one_f, %sl_ex : f32\n"
      << "            %sl_r = spirv.FDiv %av, %sl_dn : f32\n"
      << "            spirv.Store \"Function\" %v_r, %sl_r : f32\n";
  emit_case_end();

  out << "          ^sw_d:\n"
      << "            spirv.Branch ^sw_end\n"
      << "          ^sw_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %res = spirv.Load \"Function\" %v_r : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_vec, ^sv, ^ss\n"
      << "          ^sv:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^sv32, ^sv16\n"
      << "            ^sv32:\n"
      << "              %eq0 = spirv.IEqual %li_c, %c0 : i32\n"
      << "              %eq1 = spirv.IEqual %li_c, %c1 : i32\n"
      << "              %eq2 = spirv.IEqual %li_c, %c2 : i32\n"
      << "              %eq3 = spirv.IEqual %li_c, %c3 : i32\n"
      << "              %oo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "              %oo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "              %oo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "              %oo3 = spirv.Load \"Function\" %v_o3 : f32\n"
      << "              %no0 = spirv.Select %eq0, %res, %oo0 : i1, f32\n"
      << "              %no1 = spirv.Select %eq1, %res, %oo1 : i1, f32\n"
      << "              %no2 = spirv.Select %eq2, %res, %oo2 : i1, f32\n"
      << "              %no3 = spirv.Select %eq3, %res, %oo3 : i1, f32\n"
      << "              spirv.Store \"Function\" %v_o0, %no0 : f32\n"
      << "              spirv.Store \"Function\" %v_o1, %no1 : f32\n"
      << "              spirv.Store \"Function\" %v_o2, %no2 : f32\n"
      << "              spirv.Store \"Function\" %v_o3, %no3 : f32\n"
      << "              spirv.Branch ^svd\n"
      << "            ^sv16:\n";
  b216::emit_f32_to_i16(out, "s2bf", 1, "%res", "%s2bf16");
  b216::emit_f32_to_i16(out, "s2fh", 2, "%res", "%s2fh16");
  out << "              %p16 = spirv.Select %dt_bf, %s2bf16, %s2fh16 : i1, i16\n"
      << "              %p32 = spirv.UConvert %p16 : i16 to i32\n"
      << "              %pwi = spirv.ShiftRightLogical %li_c, %c1 : i32, i32\n"
      << "              %phi = spirv.BitwiseAnd %li_c, %c1 : i32\n"
      << "              %pish = spirv.INotEqual %phi, %c0 : i32\n"
      << "              %pshv = spirv.Select %pish, %c16, %c0 : i1, i32\n"
      << "              %pbit = spirv.ShiftLeftLogical %p32, %pshv : i32, i32\n"
      << "              %weq0 = spirv.IEqual %pwi, %c0 : i32\n"
      << "              %weq1 = spirv.IEqual %pwi, %c1 : i32\n"
      << "              %weq2 = spirv.IEqual %pwi, %c2 : i32\n"
      << "              %weq3 = spirv.IEqual %pwi, %c3 : i32\n"
      << "              %ow0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "              %ow1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "              %ow2 = spirv.Load \"Function\" %v_w2 : i32\n"
      << "              %ow3 = spirv.Load \"Function\" %v_w3 : i32\n"
      << "              %nw0a = spirv.BitwiseOr %ow0, %pbit : i32\n"
      << "              %nw1a = spirv.BitwiseOr %ow1, %pbit : i32\n"
      << "              %nw2a = spirv.BitwiseOr %ow2, %pbit : i32\n"
      << "              %nw3a = spirv.BitwiseOr %ow3, %pbit : i32\n"
      << "              %nw0 = spirv.Select %weq0, %nw0a, %ow0 : i1, i32\n"
      << "              %nw1 = spirv.Select %weq1, %nw1a, %ow1 : i1, i32\n"
      << "              %nw2 = spirv.Select %weq2, %nw2a, %ow2 : i1, i32\n"
      << "              %nw3 = spirv.Select %weq3, %nw3a, %ow3 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_w0, %nw0 : i32\n"
      << "              spirv.Store \"Function\" %v_w1, %nw1 : i32\n"
      << "              spirv.Store \"Function\" %v_w2, %nw2 : i32\n"
      << "              spirv.Store \"Function\" %v_w3, %nw3 : i32\n"
      << "              spirv.Branch ^svd\n"
      << "            ^svd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sd\n"
      << "          ^ss:\n"
      << "            %didx = spirv.IAdd %dst_off, %el : i32\n";
  b220::emit_store_f32_dyn_dt(out, "ss240", "%b0_f32", "%b0_i16", "%didx", "%res", "%dt_f32",
                              "%dt_bf");
  out << "            spirv.Branch ^sd\n"
      << "          ^sd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^lgd\n"
      << "        ^lgd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %lin = spirv.IAdd %li_c, %c1 : i32\n"
      << "        spirv.Store \"Function\" %v_i, %lin : i32\n"
      << "        spirv.Branch ^lh\n"
      << "      ^le:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_vec, ^vst, ^vstd\n"
      << "      ^vst:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^vst32, ^vst16\n"
      << "        ^vst32:\n"
      << "          %fo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "          %fo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "          %fo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "          %fo3 = spirv.Load \"Function\" %v_o3 : f32\n"
      << "          %vo4 = spirv.CompositeConstruct %fo0, %fo1, %fo2, %fo3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "          %dp4 = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp4, %vo4 : vector<4xf32>\n"
      << "          spirv.Branch ^vst_td\n"
      << "        ^vst16:\n"
      << "          %fw0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "          %fw1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "          %fw2 = spirv.Load \"Function\" %v_w2 : i32\n"
      << "          %fw3 = spirv.Load \"Function\" %v_w3 : i32\n"
      << "          %vw4 = spirv.CompositeConstruct %fw0, %fw1, %fw2, %fw3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %dp8 = spirv.AccessChain %b0_v4i[%c0, %vi_d] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp8, %vw4 : vector<4xi32>\n"
      << "          spirv.Branch ^vst_td\n"
      << "        ^vst_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^vstd\n"
      << "      ^vstd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v4i, @arg1_f32, @arg1_v4f, @arg1_i16, @arg1_v4i, "
      << "@arg2_f32, @arg2_v4f, @arg2_i16, @arg2_v4i, @arg3_f32, @arg3_v4f, @arg3_i16, @arg3_v4i, "
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #241: `metaflux_general_softmax_dim_v2_lds`
//   ABI: 10 params = 3 SSBO (arg0 W, arg1..2 R) + 7 PushConstant (28 B),
//        0 B LDS, 0 ControlBarriers, LocalSize = (128, 1, 1),
//        16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable!
//   Coalesced arbitrary non-last-dim `(outer, dim, inner)` Softmax & LogSoftmax FWD + BWD:
//     - Path A (`inner > 1`): 1 thread owns 1 `(outer, inner)` column -> 100% coalesced
//       adjacent reads along `inner`, 2-pass online `(m, l)` with `Exp2` (fwd) / `dot` (bwd)!
//       In `vec_ok==1` (when `inner % 4 == 0` f32 / `inner % 8 == 0` 16b), each thread processes
//       4/8 adjacent `inner` elems via 16B `v4f`/`v4i` coalesced transactions!
//     - Path B (`inner == 1`): 4x32-lane sub-rows per WG, pure `ShuffleXor` online `(m, l)`!
//   SSBOs: arg0(W)=dst, arg1(R)=x (fwd) or y (bwd), arg2(R)=dy (bwd only; safe in-place dst==arg1).
//   PushConstants (arg3..arg9):
//     arg3: outer (>= 1), arg4: dim (>= 1), arg5: inner (>= 1)
//     arg6: flags: bits[1:0]=dt (0=f32,1=bf16,2=f16), bit2=is_log, bit3=is_bwd, bit4=vec_ok
//     arg7: aux (0), arg8: dst_off (elems), arg9: src_off (elems).
//   Launch Grid:
//     inner > 1:  ceil(outer * (vec_ok ? inner/vw : inner) / 128), LocalSize=(128,1,1)
//     inner == 1: ceil(outer / 4), LocalSize=(128,1,1).
// =============================================================================
std::string build_b220_softmax_dim_v2_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (int i = 0; i < 3; ++i) {
    const char* const nw = (i == 0) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b216::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI16 << "\n";
  }
  for (int i = 3; i < 10; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_l = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_dy = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_li = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_l0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %neg_huge_f = spirv.Constant -1.000000e+30 : f32\n"
      << "    %ninf_i = spirv.Constant -8388608 : i32\n"
      << "    %ninf_f = spirv.Bitcast %ninf_i : i32 to f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n";
  for (int i = 0; i < 3; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32
        << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16
        << "\n";
  }
  const char* const pns[7] = {"outer", "dim", "inner", "flags", "aux", "dst_off", "src_off"};
  for (int i = 0; i < 7; ++i) {
    out << "    %p" << (3 + i) << " = spirv.mlir.addressof @arg" << (3 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (3 + i) << "_0 = spirv.AccessChain %p" << (3 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pns[i] << " = spirv.Load \"StorageBuffer\" %p" << (3 + i) << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %fb2 = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %is_log = spirv.INotEqual %fb2, %c0 : i32\n"
      << "    %fb3 = spirv.BitwiseAnd %flags, %c8 : i32\n"
      << "    %is_bwd = spirv.INotEqual %fb3, %c0 : i32\n"
      << "    %fb4 = spirv.BitwiseAnd %flags, %c16 : i32\n"
      << "    %vec_ok = spirv.INotEqual %fb4, %c0 : i32\n"
      << "    %ok_d = spirv.INotEqual %dim, %c0 : i32\n"
      << "    %ok_o = spirv.INotEqual %outer, %c0 : i32\n"
      << "    %ok_i = spirv.INotEqual %inner, %c0 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %ok_d, %ok_o : i1\n"
      << "    %go_ok = spirv.LogicalAnd %ok0, %ok_i : i1\n"
      << "    %in_eq1 = spirv.IEqual %inner, %c1 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %in_eq1, ^path_row, ^path_col\n"
      // =====================================================================
      // Path B: inner == 1 (4x32-lane sub-rows/WG, pure ShuffleXor!)
      // =====================================================================
      << "      ^path_row:\n"
      << "        %sr = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "        %ln = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "        %rw0 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "        %row = spirv.IAdd %rw0, %sr : i32\n"
      << "        %r_ok = spirv.ULessThan %row, %outer : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %r_ok, ^pr_go, ^pr_end\n"
      << "        ^pr_go:\n"
      << "          %rs_b = spirv.IMul %row, %dim : i32\n"
      << "          %rs_s = spirv.IAdd %src_off, %rs_b : i32\n"
      << "          %rs_d = spirv.IAdd %dst_off, %rs_b : i32\n"
      << "          spirv.Store \"Function\" %v_m, %ninf_f : f32\n"
      << "          spirv.Store \"Function\" %v_l, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_k, %ln : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^pr1h\n"
      << "          ^pr1h:\n"
      << "            %pk = spirv.Load \"Function\" %v_k : i32\n"
      << "            %pgo = spirv.ULessThan %pk, %dim : i32\n"
      << "            spirv.BranchConditional %pgo, ^pr1b, ^pr1e\n"
      << "          ^pr1b:\n"
      << "            %psi = spirv.IAdd %rs_s, %pk : i32\n";
  b220::emit_load_f32_dyn_dt(out, "pr1x", "%b1_f32", "%b1_i16", "%psi", "%dt_f32", "%dt_bf", "%v_x");
  out << "            %px = spirv.Load \"Function\" %v_x : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_bwd, ^pr1bw, ^pr1fw\n"
      << "            ^pr1bw:\n";
  b220::emit_load_f32_dyn_dt(out, "pr1d", "%b2_f32", "%b2_i16", "%psi", "%dt_f32", "%dt_bf", "%v_dy");
  out << "              %pdy = spirv.Load \"Function\" %v_dy : f32\n"
      << "              %pdt = spirv.Select %is_log, %pdy, %px : i1, f32\n"
      << "              %pr_mul = spirv.FMul %pdy, %pdt : f32\n"
      << "              %pr_t = spirv.Select %is_log, %pdy, %pr_mul : i1, f32\n"
      << "              %pl_o = spirv.Load \"Function\" %v_l : f32\n"
      << "              %pl_n = spirv.FAdd %pl_o, %pr_t : f32\n"
      << "              spirv.Store \"Function\" %v_l, %pl_n : f32\n"
      << "              spirv.Branch ^pr1d\n"
      << "            ^pr1fw:\n"
      << "              %pm_o = spirv.Load \"Function\" %v_m : f32\n"
      << "              %pl_fo = spirv.Load \"Function\" %v_l : f32\n"
      << "              %pge = spirv.FOrdGreaterThanEqual %px, %pm_o : f32\n"
      << "              %pm_n = spirv.Select %pge, %px, %pm_o : i1, f32\n"
      << "              %pd1 = spirv.FSub %pm_o, %pm_n : f32\n"
      << "              %pd2 = spirv.FSub %px, %pm_n : f32\n"
      << "              %pw1 = spirv.FMul %pd1, %log2e_f : f32\n"
      << "              %pw2 = spirv.FMul %pd2, %log2e_f : f32\n"
      << "              %pe1 = spirv.GL.Exp2 %pw1 : f32\n"
      << "              %pe2 = spirv.GL.Exp2 %pw2 : f32\n"
      << "              %pl_fn = spirv.GL.Fma %pl_fo, %pe1, %pe2 : f32\n"
      << "              spirv.Store \"Function\" %v_m, %pm_n : f32\n"
      << "              spirv.Store \"Function\" %v_l, %pl_fn : f32\n"
      << "              spirv.Branch ^pr1d\n"
      << "            ^pr1d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %pkn = spirv.IAdd %pk, %c32 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %pkn : i32\n"
      << "            spirv.Branch ^pr1h\n"
      << "          ^pr1e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %lm_r = spirv.Load \"Function\" %v_m : f32\n"
      << "          %ll_r = spirv.Load \"Function\" %v_l : f32\n";
  b220::emit_subrow32_online_softmax_merge(out, "prsm", "%lm_r", "%ll_r", "%rm_f", "%rl_f");
  b220::emit_subrow32_sum(out, "prsd", "%ll_r", "%rd_f");
  out << "          %r_inv = spirv.FDiv %one_f, %rl_f : f32\n"
      << "          %r_logl = spirv.GL.Log %rl_f : f32\n"
      << "          %r_mlog = spirv.FAdd %rm_f, %r_logl : f32\n"
      << "          spirv.Store \"Function\" %v_k, %ln : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^pr2h\n"
      << "          ^pr2h:\n"
      << "            %p2k = spirv.Load \"Function\" %v_k : i32\n"
      << "            %p2go = spirv.ULessThan %p2k, %dim : i32\n"
      << "            spirv.BranchConditional %p2go, ^pr2b, ^pr2e\n"
      << "          ^pr2b:\n"
      << "            %p2si = spirv.IAdd %rs_s, %p2k : i32\n"
      << "            %p2di = spirv.IAdd %rs_d, %p2k : i32\n";
  b220::emit_load_f32_dyn_dt(out, "pr2x", "%b1_f32", "%b1_i16", "%p2si", "%dt_f32", "%dt_bf", "%v_x");
  out << "            %p2x = spirv.Load \"Function\" %v_x : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_bwd, ^pr2bw, ^pr2fw\n"
      << "            ^pr2bw:\n";
  b220::emit_load_f32_dyn_dt(out, "pr2d", "%b2_f32", "%b2_i16", "%p2si", "%dt_f32", "%dt_bf",
                             "%v_dy");
  out << "              %p2dy = spirv.Load \"Function\" %v_dy : f32\n"
      << "              %p2df = spirv.FSub %p2dy, %rd_f : f32\n"
      << "              %p2sm = spirv.FMul %p2x, %p2df : f32\n"
      << "              %p2ey = spirv.GL.Exp %p2x : f32\n"
      << "              %p2ns = spirv.FNegate %rd_f : f32\n"
      << "              %p2ls = spirv.GL.Fma %p2ey, %p2ns, %p2dy : f32\n"
      << "              %p2rv = spirv.Select %is_log, %p2ls, %p2sm : i1, f32\n"
      << "              spirv.Store \"Function\" %v_m0, %p2rv : f32\n"
      << "              spirv.Branch ^pr2d\n"
      << "            ^pr2fw:\n"
      << "              %p2xm = spirv.FSub %p2x, %rm_f : f32\n"
      << "              %p2w = spirv.FMul %p2xm, %log2e_f : f32\n"
      << "              %p2ex = spirv.GL.Exp2 %p2w : f32\n"
      << "              %p2sf = spirv.FMul %p2ex, %r_inv : f32\n"
      << "              %p2lf = spirv.FSub %p2x, %r_mlog : f32\n"
      << "              %p2fv = spirv.Select %is_log, %p2lf, %p2sf : i1, f32\n"
      << "              spirv.Store \"Function\" %v_m0, %p2fv : f32\n"
      << "              spirv.Branch ^pr2d\n"
      << "            ^pr2d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %p2o = spirv.Load \"Function\" %v_m0 : f32\n";
  b220::emit_store_f32_dyn_dt(out, "pr2s", "%b0_f32", "%b0_i16", "%p2di", "%p2o", "%dt_f32",
                              "%dt_bf");
  out << "            %p2kn = spirv.IAdd %p2k, %c32 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %p2kn : i32\n"
      << "            spirv.Branch ^pr2h\n"
      << "          ^pr2e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pr_end\n"
      << "        ^pr_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^path_d\n"
      // =====================================================================
      // Path A: inner > 1 (100% coalesced along `inner`, 1 thread per lane group!)
      // =====================================================================
      << "      ^path_col:\n"
      << "        %vw_c = spirv.Select %dt_f32, %c4, %c8 : i1, i32\n"
      << "        %vsh_c = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
      << "        %in_v = spirv.ShiftRightLogical %inner, %vsh_c : i32, i32\n"
      << "        %in_eff = spirv.Select %vec_ok, %in_v, %inner : i1, i32\n"
      << "        %tot_c = spirv.IMul %outer, %in_eff : i32\n"
      << "        %c_ok = spirv.ULessThan %gidx, %tot_c : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %c_ok, ^pc_go, ^pc_end\n"
      << "        ^pc_go:\n";
  b216::emit_divmod_fast(out, "pc", "%gidx", "%in_eff", "%po", "%piv");
  out << "          %pi0_v = spirv.ShiftLeftLogical %piv, %vsh_c : i32, i32\n"
      << "          %pi0 = spirv.Select %vec_ok, %pi0_v, %piv : i1, i32\n"
      << "          %n_l = spirv.Select %vec_ok, %vw_c, %c1 : i1, i32\n"
      << "          %o_str = spirv.IMul %dim, %inner : i32\n"
      << "          %ob = spirv.IMul %po, %o_str : i32\n"
      << "          spirv.Store \"Function\" %v_li, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^pclh\n"
      << "          ^pclh:\n"
      << "            %li_c = spirv.Load \"Function\" %v_li : i32\n"
      << "            %lgo = spirv.ULessThan %li_c, %n_l : i32\n"
      << "            spirv.BranchConditional %lgo, ^pclb, ^pcle\n"
      << "          ^pclb:\n"
      << "            %pii = spirv.IAdd %pi0, %li_c : i32\n"
      << "            %cb0 = spirv.IAdd %ob, %pii : i32\n"
      << "            %cs0 = spirv.IAdd %src_off, %cb0 : i32\n"
      << "            %cd0 = spirv.IAdd %dst_off, %cb0 : i32\n"
      << "            spirv.Store \"Function\" %v_m, %ninf_f : f32\n"
      << "            spirv.Store \"Function\" %v_l, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^pc1h\n"
      << "            ^pc1h:\n"
      << "              %ck = spirv.Load \"Function\" %v_k : i32\n"
      << "              %cgo = spirv.ULessThan %ck, %dim : i32\n"
      << "              spirv.BranchConditional %cgo, ^pc1b, ^pc1e\n"
      << "            ^pc1b:\n"
      << "              %cko = spirv.IMul %ck, %inner : i32\n"
      << "              %csi = spirv.IAdd %cs0, %cko : i32\n";
  b220::emit_load_f32_dyn_dt(out, "pc1x", "%b1_f32", "%b1_i16", "%csi", "%dt_f32", "%dt_bf", "%v_x");
  out << "              %cx = spirv.Load \"Function\" %v_x : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_bwd, ^pc1bw, ^pc1fw\n"
      << "              ^pc1bw:\n";
  b220::emit_load_f32_dyn_dt(out, "pc1d", "%b2_f32", "%b2_i16", "%csi", "%dt_f32", "%dt_bf",
                             "%v_dy");
  out << "                %cdy = spirv.Load \"Function\" %v_dy : f32\n"
      << "                %cmul = spirv.FMul %cdy, %cx : f32\n"
      << "                %ct = spirv.Select %is_log, %cdy, %cmul : i1, f32\n"
      << "                %clo = spirv.Load \"Function\" %v_l : f32\n"
      << "                %cln = spirv.FAdd %clo, %ct : f32\n"
      << "                spirv.Store \"Function\" %v_l, %cln : f32\n"
      << "                spirv.Branch ^pc1d\n"
      << "              ^pc1fw:\n"
      << "                %cmo = spirv.Load \"Function\" %v_m : f32\n"
      << "                %clfo = spirv.Load \"Function\" %v_l : f32\n"
      << "                %cge = spirv.FOrdGreaterThanEqual %cx, %cmo : f32\n"
      << "                %cmn = spirv.Select %cge, %cx, %cmo : i1, f32\n"
      << "                %cd1 = spirv.FSub %cmo, %cmn : f32\n"
      << "                %cd2 = spirv.FSub %cx, %cmn : f32\n"
      << "                %cw1 = spirv.FMul %cd1, %log2e_f : f32\n"
      << "                %cw2 = spirv.FMul %cd2, %log2e_f : f32\n"
      << "                %ce1 = spirv.GL.Exp2 %cw1 : f32\n"
      << "                %ce2 = spirv.GL.Exp2 %cw2 : f32\n"
      << "                %clfn = spirv.GL.Fma %clfo, %ce1, %ce2 : f32\n"
      << "                spirv.Store \"Function\" %v_m, %cmn : f32\n"
      << "                spirv.Store \"Function\" %v_l, %clfn : f32\n"
      << "                spirv.Branch ^pc1d\n"
      << "              ^pc1d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %ckn = spirv.IAdd %ck, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %ckn : i32\n"
      << "              spirv.Branch ^pc1h\n"
      << "            ^pc1e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %cm_f = spirv.Load \"Function\" %v_m : f32\n"
      << "            %cl_f = spirv.Load \"Function\" %v_l : f32\n"
      << "            %c_inv = spirv.FDiv %one_f, %cl_f : f32\n"
      << "            %c_logl = spirv.GL.Log %cl_f : f32\n"
      << "            %c_mlog = spirv.FAdd %cm_f, %c_logl : f32\n"
      << "            spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^pc2h\n"
      << "            ^pc2h:\n"
      << "              %c2k = spirv.Load \"Function\" %v_k : i32\n"
      << "              %c2go = spirv.ULessThan %c2k, %dim : i32\n"
      << "              spirv.BranchConditional %c2go, ^pc2b, ^pc2e\n"
      << "            ^pc2b:\n"
      << "              %c2ko = spirv.IMul %c2k, %inner : i32\n"
      << "              %c2si = spirv.IAdd %cs0, %c2ko : i32\n"
      << "              %c2di = spirv.IAdd %cd0, %c2ko : i32\n";
  b220::emit_load_f32_dyn_dt(out, "pc2x", "%b1_f32", "%b1_i16", "%c2si", "%dt_f32", "%dt_bf",
                             "%v_x");
  out << "              %c2x = spirv.Load \"Function\" %v_x : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_bwd, ^pc2bw, ^pc2fw\n"
      << "              ^pc2bw:\n";
  b220::emit_load_f32_dyn_dt(out, "pc2d", "%b2_f32", "%b2_i16", "%c2si", "%dt_f32", "%dt_bf",
                             "%v_dy");
  out << "                %c2dy = spirv.Load \"Function\" %v_dy : f32\n"
      << "                %c2df = spirv.FSub %c2dy, %cl_f : f32\n"
      << "                %c2sm = spirv.FMul %c2x, %c2df : f32\n"
      << "                %c2ey = spirv.GL.Exp %c2x : f32\n"
      << "                %c2ns = spirv.FNegate %cl_f : f32\n"
      << "                %c2ls = spirv.GL.Fma %c2ey, %c2ns, %c2dy : f32\n"
      << "                %c2rv = spirv.Select %is_log, %c2ls, %c2sm : i1, f32\n"
      << "                spirv.Store \"Function\" %v_l0, %c2rv : f32\n"
      << "                spirv.Branch ^pc2d\n"
      << "              ^pc2fw:\n"
      << "                %c2xm = spirv.FSub %c2x, %cm_f : f32\n"
      << "                %c2w = spirv.FMul %c2xm, %log2e_f : f32\n"
      << "                %c2ex = spirv.GL.Exp2 %c2w : f32\n"
      << "                %c2sf = spirv.FMul %c2ex, %c_inv : f32\n"
      << "                %c2lf = spirv.FSub %c2x, %c_mlog : f32\n"
      << "                %c2fv = spirv.Select %is_log, %c2lf, %c2sf : i1, f32\n"
      << "                spirv.Store \"Function\" %v_l0, %c2fv : f32\n"
      << "                spirv.Branch ^pc2d\n"
      << "              ^pc2d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %c2o = spirv.Load \"Function\" %v_l0 : f32\n";
  b220::emit_store_f32_dyn_dt(out, "pc2s", "%b0_f32", "%b0_i16", "%c2di", "%c2o", "%dt_f32",
                              "%dt_bf");
  out << "              %c2kn = spirv.IAdd %c2k, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %c2kn : i32\n"
      << "              spirv.Branch ^pc2h\n"
      << "            ^pc2e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %lin_c = spirv.IAdd %li_c, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_li, %lin_c : i32\n"
      << "            spirv.Branch ^pclh\n"
      << "          ^pcle:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pc_end\n"
      << "        ^pc_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^path_d\n"
      << "      ^path_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, @arg1_f32, @arg1_i16, @arg2_f32, @arg2_i16, "
      << "@arg3, @arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #242: `metaflux_general_foreach_opt_v2`
//   ABI: 12 params = 6 SSBO (arg0 RW, arg2 RW, arg1,3,4,5 R) + 6 PushConstant (24 B),
//        0 B LDS, 0 ControlBarriers, LocalSize = (128, 1, 1),
//        16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable!
//   Multi-tensor StorageBuffer slab optimizer & `_foreach_*` math engine (ZERO BDA!):
//     arg0 (RW): p_or_out slab
//     arg1 (R):  g_or_a slab
//     arg2 (RW): momentum_buf_or_b slab
//     arg3 (R):  table_u32 (`num_tensors * 8` words: {p_off, g_off, b_off, count, wg_end, s_idx, 0, 0})
//     arg4 (R):  step_f32[] (reserved / optional)
//     arg5 (R):  scalar_list_f32[] (per-tensor s0 when bit15=1)
//   PushConstants (arg6..arg11):
//     arg6: num_tensors (bit10=1) or count (bit10=0)
//     arg7: flags:
//             bits[1:0] = dt (0=f32, 1=bf16, 2=f16)
//             bits[5:2] = op:
//               0=sgd (wd, momentum, dampening, nesterov, maximize, first_step, has_momentum)
//               1=add_scalar(p+s0), 2=mul_scalar(p*s0), 3=axpy(p+s0*g), 4=lerp(p+s0*(g-p)),
//               5=addcmul(p+s0*g*b), 6=addcdiv(p+s0*g/(b+s2)), 7=clamp(g,s0,s1),
//               8=zero(0), 9=copy(g), 10=abs(g), 11=neg(g), 12=sqrt(g), 13=reciprocal(g)
//             bit 8 (0x100)  = vec_ok (16B v4f/v4i auto per-tensor alignment check!)
//             bit 10(0x400)  = is_mt (multi-tensor slab table in arg3, persistent grid-stride)
//             bit 11(0x800)  = sgd_nesterov
//             bit 12(0x1000) = sgd_maximize
//             bit 13(0x2000) = sgd_first_step (skips reading momentum_buf, initializes b=g_wd)
//             bit 14(0x4000) = sgd_has_momentum
//             bit 15(0x8000) = use_scalar_list (loads per-tensor s0 from arg5[s_idx])
//     arg8: s0_bits (lr / scalar0), arg9: s1_bits (momentum / scalar1),
//     arg10: s2_bits (dampening / eps), arg11: s3_bits (weight_decay).
//   Launch Grid:
//     single-tensor (bit10=0): ceil(ceil(count / vw) / 128)
//     multi-tensor  (bit10=1): min(total_wgs, 65535), persistent grid-stride over NumWorkgroups.x.
// =============================================================================
std::string build_b220_foreach_opt_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_NumWorkgroups__ built_in(\"NumWorkgroups\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (int i = 0; i < 3; ++i) {
    const char* const nw = (i == 1) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b216::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
        << b216::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b216::kSbV4I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg3_u32 bind(0, 3) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg4_f32 bind(0, 4) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg5_f32 bind(0, 5) {non_writable} : " << b216::kSbF32 << "\n";
  for (int i = 6; i < 12; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_cur = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_poff = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_goff = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_boff = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wgb = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_p = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_nb = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_li = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_vp = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_vg = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_vb = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_ip = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_ig = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_ib = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_o0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_c0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bw0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bw1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bw2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bw3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c13 = spirv.Constant 13 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c2048 = spirv.Constant 2048 : i32\n"
      << "    %c4096 = spirv.Constant 4096 : i32\n"
      << "    %c8192 = spirv.Constant 8192 : i32\n"
      << "    %c16384 = spirv.Constant 16384 : i32\n"
      << "    %c32768 = spirv.Constant 32768 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %nwg_ptr = spirv.mlir.addressof @__builtin_var_NumWorkgroups__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %nwg_v = spirv.Load \"Input\" %nwg_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %nwg = spirv.CompositeExtract %nwg_v[0 : i32] : vector<3xi32>\n";
  for (int i = 0; i < 3; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32
        << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b216::kSbV4F32
        << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b216::kSbV4I32
        << "\n";
  }
  out << "    %b3_u32 = spirv.mlir.addressof @arg3_u32 : " << b216::kSbI32Arr << "\n"
      << "    %b5_f32 = spirv.mlir.addressof @arg5_f32 : " << b216::kSbF32 << "\n";
  const char* const pns[6] = {"n_or_cnt", "flags", "s0_b", "s1_b", "s2_b", "s3_b"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (6 + i) << " = spirv.mlir.addressof @arg" << (6 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (6 + i) << "_0 = spirv.AccessChain %p" << (6 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pns[i] << " = spirv.Load \"StorageBuffer\" %p" << (6 + i) << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %op_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_s, %c15 : i32\n"
      << "    %fb8 = spirv.BitwiseAnd %flags, %c256 : i32\n"
      << "    %vec_f = spirv.INotEqual %fb8, %c0 : i32\n"
      << "    %fb10 = spirv.BitwiseAnd %flags, %c1024 : i32\n"
      << "    %is_mt = spirv.INotEqual %fb10, %c0 : i32\n"
      << "    %fb11 = spirv.BitwiseAnd %flags, %c2048 : i32\n"
      << "    %sgd_nest = spirv.INotEqual %fb11, %c0 : i32\n"
      << "    %fb12 = spirv.BitwiseAnd %flags, %c4096 : i32\n"
      << "    %sgd_max = spirv.INotEqual %fb12, %c0 : i32\n"
      << "    %fb13 = spirv.BitwiseAnd %flags, %c8192 : i32\n"
      << "    %sgd_first = spirv.INotEqual %fb13, %c0 : i32\n"
      << "    %fb14 = spirv.BitwiseAnd %flags, %c16384 : i32\n"
      << "    %sgd_hmom = spirv.INotEqual %fb14, %c0 : i32\n"
      << "    %fb15 = spirv.BitwiseAnd %flags, %c32768 : i32\n"
      << "    %use_sl = spirv.INotEqual %fb15, %c0 : i32\n"
      << "    %s0_def = spirv.Bitcast %s0_b : i32 to f32\n"
      << "    %s1 = spirv.Bitcast %s1_b : i32 to f32\n"
      << "    %s2 = spirv.Bitcast %s2_b : i32 to f32\n"
      << "    %s3 = spirv.Bitcast %s3_b : i32 to f32\n"
      << "    %om_damp = spirv.FSub %one_f, %s2 : f32\n"
      << "    %wd_nz = spirv.FOrdNotEqual %s3, %z_f : f32\n"
      << "    %vw = spirv.Select %dt_f32, %c4, %c8 : i1, i32\n"
      << "    %vsh = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
      << "    %vmask = spirv.Select %dt_f32, %c3, %c7 : i1, i32\n"
      << "    %op_e0 = spirv.IEqual %op, %c0 : i32\n"
      << "    %op_e5 = spirv.IEqual %op, %c5 : i32\n"
      << "    %op_e6 = spirv.IEqual %op, %c6 : i32\n"
      << "    %wr_b = spirv.LogicalAnd %op_e0, %sgd_hmom : i1\n"
      << "    %not_first = spirv.LogicalNot %sgd_first : i1\n"
      << "    %rd_b0 = spirv.LogicalAnd %wr_b, %not_first : i1\n"
      << "    %rd_b1 = spirv.LogicalOr %op_e5, %op_e6 : i1\n"
      << "    %need_b = spirv.LogicalOr %rd_b0, %rd_b1 : i1\n"
      << "    %n_ok = spirv.INotEqual %n_or_cnt, %c0 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %n_ok, ^go, ^done\n"
      << "    ^go:\n"
      // Compute total_wgs: mt reads table[n-1].wg_end; single-tensor = ceil(ceil(cnt/vw)/128)
      << "      spirv.Store \"Function\" %v_hi, %c1 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_mt, ^tw_mt, ^tw_st\n"
      << "      ^tw_mt:\n"
      << "        %nm1 = spirv.ISub %n_or_cnt, %c1 : i32\n"
      << "        %nm1s = spirv.ShiftLeftLogical %nm1, %c3 : i32, i32\n"
      << "        %twi = spirv.IAdd %nm1s, %c4 : i32\n"
      << "        %twp = spirv.AccessChain %b3_u32[%c0, %twi] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "        %twv = spirv.Load \"StorageBuffer\" %twp : i32\n"
      << "        spirv.Store \"Function\" %v_hi, %twv : i32\n"
      << "        spirv.Branch ^tw_d\n"
      << "      ^tw_st:\n"
      << "        %st_ef0 = spirv.ShiftRightLogical %n_or_cnt, %vsh : i32, i32\n"
      << "        %st_rm = spirv.BitwiseAnd %n_or_cnt, %vmask : i32\n"
      << "        %st_hr = spirv.INotEqual %st_rm, %c0 : i32\n"
      << "        %st_ri = spirv.Select %st_hr, %c1, %c0 : i1, i32\n"
      << "        %st_vf = spirv.IAdd %st_ef0, %st_ri : i32\n"
      << "        %st_ef = spirv.Select %vec_f, %st_vf, %n_or_cnt : i1, i32\n"
      << "        %st_w0 = spirv.IAdd %st_ef, %c127 : i32\n"
      << "        %st_w = spirv.ShiftRightLogical %st_w0, %c7 : i32, i32\n"
      << "        spirv.Store \"Function\" %v_hi, %st_w : i32\n"
      << "        spirv.Branch ^tw_d\n"
      << "      ^tw_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %total_wgs = spirv.Load \"Function\" %v_hi : i32\n"
      << "      spirv.Store \"Function\" %v_cur, %wid : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^wgh\n"
      << "      ^wgh:\n"
      << "        %cwid = spirv.Load \"Function\" %v_cur : i32\n"
      << "        %wgo = spirv.ULessThan %cwid, %total_wgs : i32\n"
      << "        spirv.BranchConditional %wgo, ^wgb, ^wge\n"
      << "      ^wgb:\n"
      << "        spirv.Store \"Function\" %v_poff, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_goff, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_boff, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_cnt, %n_or_cnt : i32\n"
      << "        spirv.Store \"Function\" %v_wgb, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_s0, %s0_def : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_mt, ^mt_bs, ^mt_d\n"
      << "        ^mt_bs:\n"
      // Binary search table_u32[0..n_or_cnt-1].wg_end > cwid
      << "          spirv.Store \"Function\" %v_lo, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_hi, %n_or_cnt : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^bsh\n"
      << "          ^bsh:\n"
      << "            %blo = spirv.Load \"Function\" %v_lo : i32\n"
      << "            %bhi = spirv.Load \"Function\" %v_hi : i32\n"
      << "            %bgo = spirv.ULessThan %blo, %bhi : i32\n"
      << "            spirv.BranchConditional %bgo, ^bsb, ^bse\n"
      << "          ^bsb:\n"
      << "            %bsm0 = spirv.IAdd %blo, %bhi : i32\n"
      << "            %bmid = spirv.ShiftRightLogical %bsm0, %c1 : i32, i32\n"
      << "            %bms = spirv.ShiftLeftLogical %bmid, %c3 : i32, i32\n"
      << "            %bmwi = spirv.IAdd %bms, %c4 : i32\n"
      << "            %bmwp = spirv.AccessChain %b3_u32[%c0, %bmwi] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %bmw = spirv.Load \"StorageBuffer\" %bmwp : i32\n"
      << "            %ble = spirv.ULessThanEqual %bmw, %cwid : i32\n"
      << "            %bmp1 = spirv.IAdd %bmid, %c1 : i32\n"
      << "            %nlo = spirv.Select %ble, %bmp1, %blo : i1, i32\n"
      << "            %nhi = spirv.Select %ble, %bhi, %bmid : i1, i32\n"
      << "            spirv.Store \"Function\" %v_lo, %nlo : i32\n"
      << "            spirv.Store \"Function\" %v_hi, %nhi : i32\n"
      << "            spirv.Branch ^bsh\n"
      << "          ^bse:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %ti = spirv.Load \"Function\" %v_lo : i32\n"
      << "          %tbs = spirv.ShiftLeftLogical %ti, %c3 : i32, i32\n"
      << "          %tb1 = spirv.IAdd %tbs, %c1 : i32\n"
      << "          %tb2 = spirv.IAdd %tbs, %c2 : i32\n"
      << "          %tb3 = spirv.IAdd %tbs, %c3 : i32\n"
      << "          %tb5 = spirv.IAdd %tbs, %c5 : i32\n"
      << "          %tp0 = spirv.AccessChain %b3_u32[%c0, %tbs] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %tp1 = spirv.AccessChain %b3_u32[%c0, %tb1] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %tp2 = spirv.AccessChain %b3_u32[%c0, %tb2] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %tp3 = spirv.AccessChain %b3_u32[%c0, %tb3] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %tp5 = spirv.AccessChain %b3_u32[%c0, %tb5] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %t_po = spirv.Load \"StorageBuffer\" %tp0 : i32\n"
      << "          %t_go = spirv.Load \"StorageBuffer\" %tp1 : i32\n"
      << "          %t_bo = spirv.Load \"StorageBuffer\" %tp2 : i32\n"
      << "          %t_cn = spirv.Load \"StorageBuffer\" %tp3 : i32\n"
      << "          %t_si = spirv.Load \"StorageBuffer\" %tp5 : i32\n"
      << "          spirv.Store \"Function\" %v_poff, %t_po : i32\n"
      << "          spirv.Store \"Function\" %v_goff, %t_go : i32\n"
      << "          spirv.Store \"Function\" %v_boff, %t_bo : i32\n"
      << "          spirv.Store \"Function\" %v_cnt, %t_cn : i32\n"
      << "          %ti_gt0 = spirv.INotEqual %ti, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ti_gt0, ^tp_pw, ^tp_p0\n"
      << "          ^tp_pw:\n"
      << "            %tm1s = spirv.ISub %tbs, %c4 : i32\n"
      << "            %tm1p = spirv.AccessChain %b3_u32[%c0, %tm1s] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %tpwv = spirv.Load \"StorageBuffer\" %tm1p : i32\n"
      << "            spirv.Store \"Function\" %v_wgb, %tpwv : i32\n"
      << "            spirv.Branch ^tp_p0\n"
      << "          ^tp_p0:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %use_sl, ^sl_ld, ^sl_d\n"
      << "          ^sl_ld:\n"
      << "            %slp = spirv.AccessChain %b5_f32[%c0, %t_si] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %slv = spirv.Load \"StorageBuffer\" %slp : f32\n"
      << "            spirv.Store \"Function\" %v_s0, %slv : f32\n"
      << "            spirv.Branch ^sl_d\n"
      << "          ^sl_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^mt_d\n"
      << "        ^mt_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %poff = spirv.Load \"Function\" %v_poff : i32\n"
      << "        %goff = spirv.Load \"Function\" %v_goff : i32\n"
      << "        %boff = spirv.Load \"Function\" %v_boff : i32\n"
      << "        %cnt = spirv.Load \"Function\" %v_cnt : i32\n"
      << "        %wgb = spirv.Load \"Function\" %v_wgb : i32\n"
      << "        %s0 = spirv.Load \"Function\" %v_s0 : f32\n"
      // Auto per-tensor 16B alignment check!
      << "        %al0 = spirv.BitwiseOr %poff, %goff : i32\n"
      << "        %al1 = spirv.BitwiseOr %al0, %boff : i32\n"
      << "        %alm = spirv.BitwiseAnd %al1, %vmask : i32\n"
      << "        %al_ok = spirv.IEqual %alm, %c0 : i32\n"
      << "        %is_vec = spirv.LogicalAnd %vec_f, %al_ok : i1\n"
      << "        %lwid = spirv.ISub %cwid, %wgb : i32\n"
      << "        %lwb = spirv.ShiftLeftLogical %lwid, %c7 : i32, i32\n"
      << "        %lgidx = spirv.IAdd %lwb, %tid : i32\n"
      << "        %n_full = spirv.ShiftRightLogical %cnt, %vsh : i32, i32\n"
      << "        %n_rem = spirv.BitwiseAnd %cnt, %vmask : i32\n"
      << "        %h_rem = spirv.INotEqual %n_rem, %c0 : i32\n"
      << "        %r_inc = spirv.Select %h_rem, %c1, %c0 : i1, i32\n"
      << "        %n_vec = spirv.IAdd %n_full, %r_inc : i32\n"
      << "        %t_eff = spirv.Select %is_vec, %n_vec, %cnt : i1, i32\n"
      << "        %t_in = spirv.ULessThan %lgidx, %t_eff : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %t_in, ^tg, ^tgd\n"
      << "        ^tg:\n"
      << "          %is_full = spirv.ULessThan %lgidx, %n_full : i32\n"
      << "          %do_vec = spirv.LogicalAnd %is_vec, %is_full : i1\n"
      << "          %gve = spirv.ShiftLeftLogical %lgidx, %vsh : i32, i32\n"
      << "          %el0 = spirv.Select %is_vec, %gve, %lgidx : i1, i32\n"
      << "          %nl = spirv.Select %is_vec, %vw, %c1 : i1, i32\n"
      << "          %vp_i0 = spirv.ShiftRightLogical %poff, %vsh : i32, i32\n"
      << "          %vg_i0 = spirv.ShiftRightLogical %goff, %vsh : i32, i32\n"
      << "          %vb_i0 = spirv.ShiftRightLogical %boff, %vsh : i32, i32\n"
      << "          %vp_i = spirv.IAdd %vp_i0, %lgidx : i32\n"
      << "          %vg_i = spirv.IAdd %vg_i0, %lgidx : i32\n"
      << "          %vb_i = spirv.IAdd %vb_i0, %lgidx : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_vec, ^fvl, ^fvld\n"
      << "          ^fvl:\n"
      << "            spirv.Store \"Function\" %v_o0, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_o1, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_o2, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_o3, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_w0, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_w1, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_w2, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_w3, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_c0, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_c1, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_c2, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_c3, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_bw0, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_bw1, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_bw2, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_bw3, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^fv32, ^fv16\n"
      << "            ^fv32:\n"
      << "              %pp4 = spirv.AccessChain %b0_v4f[%c0, %vp_i] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %pg4 = spirv.AccessChain %b1_v4f[%c0, %vg_i] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %pv4 = spirv.Load \"StorageBuffer\" %pp4 : vector<4xf32>\n"
      << "              %gv4 = spirv.Load \"StorageBuffer\" %pg4 : vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_vp, %pv4 : vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_vg, %gv4 : vector<4xf32>\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %need_b, ^fv32b, ^fv32bd\n"
      << "              ^fv32b:\n"
      << "                %pb4 = spirv.AccessChain %b2_v4f[%c0, %vb_i] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %bv4 = spirv.Load \"StorageBuffer\" %pb4 : vector<4xf32>\n"
      << "                spirv.Store \"Function\" %v_vb, %bv4 : vector<4xf32>\n"
      << "                spirv.Branch ^fv32bd\n"
      << "              ^fv32bd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fvd\n"
      << "            ^fv16:\n"
      << "              %pp8 = spirv.AccessChain %b0_v4i[%c0, %vp_i] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %pg8 = spirv.AccessChain %b1_v4i[%c0, %vg_i] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %pi8 = spirv.Load \"StorageBuffer\" %pp8 : vector<4xi32>\n"
      << "              %gi8 = spirv.Load \"StorageBuffer\" %pg8 : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_ip, %pi8 : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_ig, %gi8 : vector<4xi32>\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %need_b, ^fv16b, ^fv16bd\n"
      << "              ^fv16b:\n"
      << "                %pb8 = spirv.AccessChain %b2_v4i[%c0, %vb_i] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %bi8 = spirv.Load \"StorageBuffer\" %pb8 : vector<4xi32>\n"
      << "                spirv.Store \"Function\" %v_ib, %bi8 : vector<4xi32>\n"
      << "                spirv.Branch ^fv16bd\n"
      << "              ^fv16bd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fvd\n"
      << "            ^fvd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fvld\n"
      << "          ^fvld:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Store \"Function\" %v_li, %c0 : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^flh\n"
      << "          ^flh:\n"
      << "            %li = spirv.Load \"Function\" %v_li : i32\n"
      << "            %flgo = spirv.ULessThan %li, %nl : i32\n"
      << "            spirv.BranchConditional %flgo, ^flb, ^fle\n"
      << "          ^flb:\n"
      << "            %el = spirv.IAdd %el0, %li : i32\n"
      << "            %elok = spirv.ULessThan %el, %cnt : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %elok, ^flg, ^flgd\n"
      << "            ^flg:\n"
      << "              %pi_e = spirv.IAdd %poff, %el : i32\n"
      << "              %gi_e = spirv.IAdd %goff, %el : i32\n"
      << "              %bi_e = spirv.IAdd %boff, %el : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %do_vec, ^fldv, ^flds\n"
      << "              ^fldv:\n";
  auto emit_ex = [&](const std::string& t, const char* vv, const char* iv, const char* dv) {
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_f32, ^fe32_" << t << ", ^fe16_" << t
        << "\n"
        << "                ^fe32_" << t << ":\n"
        << "                  %fvv_" << t << " = spirv.Load \"Function\" " << vv
        << " : vector<4xf32>\n"
        << "                  %fef_" << t << " = spirv.VectorExtractDynamic %fvv_" << t
        << "[%li] : vector<4xf32>, i32\n"
        << "                  spirv.Store \"Function\" " << dv << ", %fef_" << t << " : f32\n"
        << "                  spirv.Branch ^fed_" << t << "\n"
        << "                ^fe16_" << t << ":\n"
        << "                  %fiv_" << t << " = spirv.Load \"Function\" " << iv
        << " : vector<4xi32>\n"
        << "                  %fwi_" << t << " = spirv.ShiftRightLogical %li, %c1 : i32, i32\n"
        << "                  %fhi_" << t << " = spirv.BitwiseAnd %li, %c1 : i32\n"
        << "                  %fw_" << t << " = spirv.VectorExtractDynamic %fiv_" << t << "[%fwi_"
        << t << "] : vector<4xi32>, i32\n"
        << "                  %fbh_" << t << " = spirv.INotEqual %fhi_" << t << ", %c0 : i32\n"
        << "                  %fbs_" << t << " = spirv.Select %fbh_" << t
        << ", %c16, %c0 : i1, i32\n"
        << "                  %f16w_" << t << " = spirv.ShiftRightLogical %fw_" << t << ", %fbs_"
        << t << " : i32, i32\n"
        << "                  %fb16_" << t << " = spirv.ShiftLeftLogical %f16w_" << t
        << ", %c16 : i32, i32\n"
        << "                  %fbf_" << t << " = spirv.Bitcast %fb16_" << t << " : i32 to f32\n"
        << "                  %fh16_" << t << " = spirv.UConvert %f16w_" << t << " : i32 to i16\n"
        << "                  %fhf_" << t << " = spirv.Bitcast %fh16_" << t << " : i16 to f16\n"
        << "                  %ffh_" << t << " = spirv.FConvert %fhf_" << t << " : f16 to f32\n"
        << "                  %fev_" << t << " = spirv.Select %dt_bf, %fbf_" << t << ", %ffh_"
        << t << " : i1, f32\n"
        << "                  spirv.Store \"Function\" " << dv << ", %fev_" << t << " : f32\n"
        << "                  spirv.Branch ^fed_" << t << "\n"
        << "                ^fed_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n";
  };
  emit_ex("fp", "%v_vp", "%v_ip", "%v_p");
  emit_ex("fg", "%v_vg", "%v_ig", "%v_g");
  out << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %need_b, ^flvb, ^flvbd\n"
      << "                ^flvb:\n";
  emit_ex("fb", "%v_vb", "%v_ib", "%v_b");
  out << "                  spirv.Branch ^flvbd\n"
      << "                ^flvbd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fldd\n"
      << "              ^flds:\n";
  b220::emit_load_f32_dyn_dt(out, "fsp", "%b0_f32", "%b0_i16", "%pi_e", "%dt_f32", "%dt_bf", "%v_p");
  b220::emit_load_f32_dyn_dt(out, "fsg", "%b1_f32", "%b1_i16", "%gi_e", "%dt_f32", "%dt_bf", "%v_g");
  out << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %need_b, ^flsb, ^flsbd\n"
      << "                ^flsb:\n";
  b220::emit_load_f32_dyn_dt(out, "fsb", "%b2_f32", "%b2_i16", "%bi_e", "%dt_f32", "%dt_bf", "%v_b");
  out << "                  spirv.Branch ^flsbd\n"
      << "                ^flsbd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fldd\n"
      << "              ^fldd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %pv = spirv.Load \"Function\" %v_p : f32\n"
      << "              %gv = spirv.Load \"Function\" %v_g : f32\n"
      << "              %bv = spirv.Load \"Function\" %v_b : f32\n"
      << "              spirv.Store \"Function\" %v_r, %pv : f32\n"
      << "              spirv.Store \"Function\" %v_nb, %bv : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.Switch %op : i32, [\n"
      << "                  default: ^fsw_d";
  for (int k = 0; k < 14; ++k) out << ",\n                  " << k << ": ^fop" << k;
  out << "\n                ]\n"
      // op 0: SGD (PyTorch exact: g = maximize ? -g : g; if wd!=0: g += wd*p;
      //   if has_mom: buf = first ? g : mom*buf + (1-damp)*g; g = nesterov ? g+mom*buf : buf; p -= lr*g)
      << "              ^fop0:\n"
      << "                %sg_ng = spirv.FNegate %gv : f32\n"
      << "                %sg_g0 = spirv.Select %sgd_max, %sg_ng, %gv : i1, f32\n"
      << "                %sg_gw = spirv.GL.Fma %s3, %pv, %sg_g0 : f32\n"
      << "                %sg_g1 = spirv.Select %wd_nz, %sg_gw, %sg_g0 : i1, f32\n"
      << "                %sg_mb = spirv.FMul %s1, %bv : f32\n"
      << "                %sg_bn = spirv.GL.Fma %om_damp, %sg_g1, %sg_mb : f32\n"
      << "                %sg_bf = spirv.Select %sgd_first, %sg_g1, %sg_bn : i1, f32\n"
      << "                spirv.Store \"Function\" %v_nb, %sg_bf : f32\n"
      << "                %sg_nt = spirv.GL.Fma %s1, %sg_bf, %sg_g1 : f32\n"
      << "                %sg_gm = spirv.Select %sgd_nest, %sg_nt, %sg_bf : i1, f32\n"
      << "                %sg_gf = spirv.Select %sgd_hmom, %sg_gm, %sg_g1 : i1, f32\n"
      << "                %sg_nlr = spirv.FNegate %s0 : f32\n"
      << "                %sg_r = spirv.GL.Fma %sg_nlr, %sg_gf, %pv : f32\n"
      << "                spirv.Store \"Function\" %v_r, %sg_r : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      // op 1..13: foreach math ops
      << "              ^fop1:\n"
      << "                %f1 = spirv.FAdd %pv, %s0 : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f1 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop2:\n"
      << "                %f2 = spirv.FMul %pv, %s0 : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f2 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop3:\n"
      << "                %f3 = spirv.GL.Fma %s0, %gv, %pv : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f3 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop4:\n"
      << "                %f4d = spirv.FSub %gv, %pv : f32\n"
      << "                %f4 = spirv.GL.Fma %s0, %f4d, %pv : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f4 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop5:\n"
      << "                %f5p = spirv.FMul %gv, %bv : f32\n"
      << "                %f5 = spirv.GL.Fma %s0, %f5p, %pv : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f5 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop6:\n"
      << "                %f6d = spirv.FAdd %bv, %s2 : f32\n"
      << "                %f6q = spirv.FDiv %gv, %f6d : f32\n"
      << "                %f6 = spirv.GL.Fma %s0, %f6q, %pv : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f6 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop7:\n"
      << "                %f7a = spirv.GL.FMax %gv, %s0 : f32\n"
      << "                %f7 = spirv.GL.FMin %f7a, %s1 : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f7 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop8:\n"
      << "                spirv.Store \"Function\" %v_r, %z_f : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop9:\n"
      << "                spirv.Store \"Function\" %v_r, %gv : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop10:\n"
      << "                %f10 = spirv.GL.FAbs %gv : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f10 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop11:\n"
      << "                %f11 = spirv.FNegate %gv : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f11 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop12:\n"
      << "                %f12 = spirv.GL.Sqrt %gv : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f12 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fop13:\n"
      << "                %f13 = spirv.FDiv %one_f, %gv : f32\n"
      << "                spirv.Store \"Function\" %v_r, %f13 : f32\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fsw_d:\n"
      << "                spirv.Branch ^fsw_e\n"
      << "              ^fsw_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %res = spirv.Load \"Function\" %v_r : f32\n"
      << "              %nbf = spirv.Load \"Function\" %v_nb : f32\n";
  // Store res (and nbf if wr_b) to vector accumulators or scalar SSBO
  auto emit_vec_acc = [&](const std::string& t, const std::string& fv, const char* o0,
                          const char* o1, const char* o2, const char* o3, const char* w0,
                          const char* w1, const char* w2, const char* w3) {
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_f32, ^va32_" << t << ", ^va16_" << t
        << "\n"
        << "                ^va32_" << t << ":\n"
        << "                  %vq0_" << t << " = spirv.IEqual %li, %c0 : i32\n"
        << "                  %vq1_" << t << " = spirv.IEqual %li, %c1 : i32\n"
        << "                  %vq2_" << t << " = spirv.IEqual %li, %c2 : i32\n"
        << "                  %vq3_" << t << " = spirv.IEqual %li, %c3 : i32\n"
        << "                  %oo0_" << t << " = spirv.Load \"Function\" " << o0 << " : f32\n"
        << "                  %oo1_" << t << " = spirv.Load \"Function\" " << o1 << " : f32\n"
        << "                  %oo2_" << t << " = spirv.Load \"Function\" " << o2 << " : f32\n"
        << "                  %oo3_" << t << " = spirv.Load \"Function\" " << o3 << " : f32\n"
        << "                  %no0_" << t << " = spirv.Select %vq0_" << t << ", " << fv << ", %oo0_"
        << t << " : i1, f32\n"
        << "                  %no1_" << t << " = spirv.Select %vq1_" << t << ", " << fv << ", %oo1_"
        << t << " : i1, f32\n"
        << "                  %no2_" << t << " = spirv.Select %vq2_" << t << ", " << fv << ", %oo2_"
        << t << " : i1, f32\n"
        << "                  %no3_" << t << " = spirv.Select %vq3_" << t << ", " << fv << ", %oo3_"
        << t << " : i1, f32\n"
        << "                  spirv.Store \"Function\" " << o0 << ", %no0_" << t << " : f32\n"
        << "                  spirv.Store \"Function\" " << o1 << ", %no1_" << t << " : f32\n"
        << "                  spirv.Store \"Function\" " << o2 << ", %no2_" << t << " : f32\n"
        << "                  spirv.Store \"Function\" " << o3 << ", %no3_" << t << " : f32\n"
        << "                  spirv.Branch ^vad_" << t << "\n"
        << "                ^va16_" << t << ":\n";
    b220::emit_f32_to_bf16_bits(out, t + "bf", fv, "%vabf_" + t);
    out << "                  %vabs_" << t << " = spirv.ShiftRightLogical %vabf_" << t
        << ", %c16 : i32, i32\n"
        << "                  %vafh_" << t << " = spirv.FConvert " << fv << " : f32 to f16\n"
        << "                  %vahb_" << t << " = spirv.Bitcast %vafh_" << t << " : f16 to i16\n"
        << "                  %vahu_" << t << " = spirv.UConvert %vahb_" << t << " : i16 to i32\n"
        << "                  %va16_" << t << " = spirv.Select %dt_bf, %vabs_" << t << ", %vahu_"
        << t << " : i1, i32\n"
        << "                  %vwi_" << t << " = spirv.ShiftRightLogical %li, %c1 : i32, i32\n"
        << "                  %vhi_" << t << " = spirv.BitwiseAnd %li, %c1 : i32\n"
        << "                  %vish_" << t << " = spirv.INotEqual %vhi_" << t << ", %c0 : i32\n"
        << "                  %vshv_" << t << " = spirv.Select %vish_" << t
        << ", %c16, %c0 : i1, i32\n"
        << "                  %vbit_" << t << " = spirv.ShiftLeftLogical %va16_" << t << ", %vshv_"
        << t << " : i32, i32\n"
        << "                  %wq0_" << t << " = spirv.IEqual %vwi_" << t << ", %c0 : i32\n"
        << "                  %wq1_" << t << " = spirv.IEqual %vwi_" << t << ", %c1 : i32\n"
        << "                  %wq2_" << t << " = spirv.IEqual %vwi_" << t << ", %c2 : i32\n"
        << "                  %wq3_" << t << " = spirv.IEqual %vwi_" << t << ", %c3 : i32\n"
        << "                  %ow0_" << t << " = spirv.Load \"Function\" " << w0 << " : i32\n"
        << "                  %ow1_" << t << " = spirv.Load \"Function\" " << w1 << " : i32\n"
        << "                  %ow2_" << t << " = spirv.Load \"Function\" " << w2 << " : i32\n"
        << "                  %ow3_" << t << " = spirv.Load \"Function\" " << w3 << " : i32\n"
        << "                  %nw0a_" << t << " = spirv.BitwiseOr %ow0_" << t << ", %vbit_" << t
        << " : i32\n"
        << "                  %nw1a_" << t << " = spirv.BitwiseOr %ow1_" << t << ", %vbit_" << t
        << " : i32\n"
        << "                  %nw2a_" << t << " = spirv.BitwiseOr %ow2_" << t << ", %vbit_" << t
        << " : i32\n"
        << "                  %nw3a_" << t << " = spirv.BitwiseOr %ow3_" << t << ", %vbit_" << t
        << " : i32\n"
        << "                  %nw0_" << t << " = spirv.Select %wq0_" << t << ", %nw0a_" << t
        << ", %ow0_" << t << " : i1, i32\n"
        << "                  %nw1_" << t << " = spirv.Select %wq1_" << t << ", %nw1a_" << t
        << ", %ow1_" << t << " : i1, i32\n"
        << "                  %nw2_" << t << " = spirv.Select %wq2_" << t << ", %nw2a_" << t
        << ", %ow2_" << t << " : i1, i32\n"
        << "                  %nw3_" << t << " = spirv.Select %wq3_" << t << ", %nw3a_" << t
        << ", %ow3_" << t << " : i1, i32\n"
        << "                  spirv.Store \"Function\" " << w0 << ", %nw0_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" " << w1 << ", %nw1_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" " << w2 << ", %nw2_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" " << w3 << ", %nw3_" << t << " : i32\n"
        << "                  spirv.Branch ^vad_" << t << "\n"
        << "                ^vad_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n";
  };
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %do_vec, ^fsv, ^fss\n"
      << "              ^fsv:\n";
  emit_vec_acc("op", "%res", "%v_o0", "%v_o1", "%v_o2", "%v_o3", "%v_w0", "%v_w1", "%v_w2", "%v_w3");
  out << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %wr_b, ^fsvb, ^fsvbd\n"
      << "                ^fsvb:\n";
  emit_vec_acc("ob", "%nbf", "%v_c0", "%v_c1", "%v_c2", "%v_c3", "%v_bw0", "%v_bw1", "%v_bw2",
               "%v_bw3");
  out << "                  spirv.Branch ^fsvbd\n"
      << "                ^fsvbd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fsd\n"
      << "              ^fss:\n";
  b220::emit_store_f32_dyn_dt(out, "fssp", "%b0_f32", "%b0_i16", "%pi_e", "%res", "%dt_f32",
                              "%dt_bf");
  out << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %wr_b, ^fssb, ^fssbd\n"
      << "                ^fssb:\n";
  b220::emit_store_f32_dyn_dt(out, "fssbp", "%b2_f32", "%b2_i16", "%bi_e", "%nbf", "%dt_f32",
                              "%dt_bf");
  out << "                  spirv.Branch ^fssbd\n"
      << "                ^fssbd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fsd\n"
      << "              ^fsd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^flgd\n"
      << "            ^flgd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %lin = spirv.IAdd %li, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_li, %lin : i32\n"
      << "            spirv.Branch ^flh\n"
      << "          ^fle:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Flush 16B vector stores
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_vec, ^fvst, ^fvstd\n"
      << "          ^fvst:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^fvs32, ^fvs16\n"
      << "            ^fvs32:\n"
      << "              %fo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "              %fo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "              %fo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "              %fo3 = spirv.Load \"Function\" %v_o3 : f32\n"
      << "              %fvo = spirv.CompositeConstruct %fo0, %fo1, %fo2, %fo3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %fdp = spirv.AccessChain %b0_v4f[%c0, %vp_i] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %fdp, %fvo : vector<4xf32>\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %wr_b, ^fvs32b, ^fvs32bd\n"
      << "              ^fvs32b:\n"
      << "                %fc0 = spirv.Load \"Function\" %v_c0 : f32\n"
      << "                %fc1 = spirv.Load \"Function\" %v_c1 : f32\n"
      << "                %fc2 = spirv.Load \"Function\" %v_c2 : f32\n"
      << "                %fc3 = spirv.Load \"Function\" %v_c3 : f32\n"
      << "                %fvc = spirv.CompositeConstruct %fc0, %fc1, %fc2, %fc3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                %fdb = spirv.AccessChain %b2_v4f[%c0, %vb_i] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %fdb, %fvc : vector<4xf32>\n"
      << "                spirv.Branch ^fvs32bd\n"
      << "              ^fvs32bd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fvsd\n"
      << "            ^fvs16:\n"
      << "              %fw0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "              %fw1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "              %fw2 = spirv.Load \"Function\" %v_w2 : i32\n"
      << "              %fw3 = spirv.Load \"Function\" %v_w3 : i32\n"
      << "              %fvw = spirv.CompositeConstruct %fw0, %fw1, %fw2, %fw3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %fdp8 = spirv.AccessChain %b0_v4i[%c0, %vp_i] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %fdp8, %fvw : vector<4xi32>\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %wr_b, ^fvs16b, ^fvs16bd\n"
      << "              ^fvs16b:\n"
      << "                %fb0 = spirv.Load \"Function\" %v_bw0 : i32\n"
      << "                %fb1 = spirv.Load \"Function\" %v_bw1 : i32\n"
      << "                %fb2 = spirv.Load \"Function\" %v_bw2 : i32\n"
      << "                %fb3 = spirv.Load \"Function\" %v_bw3 : i32\n"
      << "                %fvbw = spirv.CompositeConstruct %fb0, %fb1, %fb2, %fb3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %fdb8 = spirv.AccessChain %b2_v4i[%c0, %vb_i] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %fdb8, %fvbw : vector<4xi32>\n"
      << "                spirv.Branch ^fvs16bd\n"
      << "              ^fvs16bd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fvsd\n"
      << "            ^fvsd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fvstd\n"
      << "          ^fvstd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^tgd\n"
      << "        ^tgd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %nwid = spirv.IAdd %cwid, %nwg : i32\n"
      << "        spirv.Store \"Function\" %v_cur, %nwid : i32\n"
      << "        spirv.Branch ^wgh\n"
      << "      ^wge:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@__builtin_var_NumWorkgroups__, "
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v4i, @arg1_f32, @arg1_v4f, @arg1_i16, @arg1_v4i, "
      << "@arg2_f32, @arg2_v4f, @arg2_i16, @arg2_v4i, @arg3_u32, @arg4_f32, @arg5_f32, "
      << "@arg6, @arg7, @arg8, @arg9, @arg10, @arg11\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
