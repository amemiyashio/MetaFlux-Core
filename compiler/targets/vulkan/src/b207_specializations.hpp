// Batch 207 specialized SPIR-V 1.6 emitters (included inside lowering.cpp):
//   1 & 2. build_b207_maxpool3d_2x2x2s2_spirv_mlir:
//          `metaflux_general_maxpool3d_2x2x2s2_{fwd,bwd}`
//          (9 params = 3 SSBO + 6 PushConstant = 24 B, 0 B LDS, 0 spills, 16 SG/SIMD):
//            - Retires monolithic general-pool2d modes 23/24 for k=(2,2,2), stride=(2,2,2),
//              dil=(1,1,1), pad_d/h/w in {0, 1}, ceil_mode (arbitrary 1<=D,H,W,oD,oH,oW<=65535),
//              f32/bf16/f16, exact i64 flattened indices (id*H*W + ih*W + iw), exact -Inf/first-NaN
//              and smallest-index tie-breaking, zero-atomic/zero-loop gather bwd (disjoint 2x2x2
//              windows for ALL pad in {0, 1}!), plus bit7=0x80 pad=0 vectorized 2x2x2 fast path!
//   3 & 4. build_b207_avgpool3d_2x2x2s2_spirv_mlir:
//          `metaflux_general_avgpool3d_2x2x2s2_{fwd,bwd}`
//          (9 params = 2 SSBO + 7 PushConstant = 28 B, 0 B LDS, 0 spills, 16 SG/SIMD):
//            - Retires monolithic general-pool2d modes 25/26 for k=(2,2,2), stride=(2,2,2),
//              pad_d/h/w in {0, 1}, count_include_pad in {0, 1}, optional divisor_override,
//              ceil_mode (arbitrary 1<=D,H,W,oD,oH,oW<=65535), f32/bf16/f16, exact power-of-2
//              IEEE-754 reciprocals (0 FDiv when div_ovr==0), zero-atomic/zero-loop gather bwd,
//              plus bit7=0x80 pad=0 vectorized 2x2x2 fast path!
//   5 & 6. build_b207_upsample_nearest3d_spirv_mlir:
//          `metaflux_general_upsample_nearest3d_{fwd,bwd}`
//          (11 params = 2 SSBO + 9 PushConstant = 36 B, 0 B LDS, 0 spills, 16 SG/SIMD):
//            - Retires monolithic general-pool2d modes 27/28 for BOTH 'nearest' and
//              'nearest-exact' (bit12 = 0x1000), optional scales_d/h/w, arbitrary
//              1<=D,H,W,oD,oH,oW<=65535, f32/bf16/f16, zero-atomic gather bwd summing the exact
//              contiguous [o_start, o_end) 3D box per input voxel (0 nn_idx inside triple loop!),
//              bit7=0x80 exact 2x vectorized path (pure 16b bit-dup on fwd, 16B coalesced sum on
//              bwd), and bit8=0x100 general oW%4==0 hoisted fwd path!

namespace b207 {

inline void emit_to_f32_u16(std::ostringstream& out, const std::string& tag, int dt_mode,
                            const std::string& u16_i32, const std::string& out_f) {
  if (dt_mode == 1) {
    out << "            %sh_" << tag << " = spirv.ShiftLeftLogical " << u16_i32
        << ", %c16 : i32, i32\n"
        << "            " << out_f << " = spirv.Bitcast %sh_" << tag << " : i32 to f32\n";
  } else {
    out << "            %t16_" << tag << " = spirv.UConvert " << u16_i32 << " : i32 to i16\n"
        << "            %hf_" << tag << " = spirv.Bitcast %t16_" << tag << " : i16 to f16\n"
        << "            " << out_f << " = spirv.FConvert %hf_" << tag << " : f16 to f32\n";
  }
}

inline void emit_cmp_max_step(std::ostringstream& out, const std::string& tag,
                              const std::string& v, const std::string& idx,
                              const std::string& b_raw, std::string& cur_v, std::string& cur_i,
                              std::string& cur_raw, bool with_raw) {
  out << "            %gt_" << tag << " = spirv.FOrdGreaterThan " << v << ", " << cur_v
      << " : f32\n"
      << "            %vn_" << tag << " = spirv.FUnordNotEqual " << v << ", " << v << " : f32\n"
      << "            %mo_" << tag << " = spirv.FOrdEqual " << cur_v << ", " << cur_v << " : f32\n"
      << "            %fn_" << tag << " = spirv.LogicalAnd %vn_" << tag << ", %mo_" << tag
      << " : i1\n"
      << "            %bt_" << tag << " = spirv.LogicalOr %gt_" << tag << ", %fn_" << tag
      << " : i1\n"
      << "            %nv_" << tag << " = spirv.Select %bt_" << tag << ", " << v << ", " << cur_v
      << " : i1, f32\n"
      << "            %ni_" << tag << " = spirv.Select %bt_" << tag << ", " << idx << ", " << cur_i
      << " : i1, i32\n";
  cur_v = "%nv_" + tag;
  cur_i = "%ni_" + tag;
  if (with_raw) {
    out << "            %nr_" << tag << " = spirv.Select %bt_" << tag << ", " << b_raw << ", "
        << cur_raw << " : i1, i32\n";
    cur_raw = "%nr_" + tag;
  }
}

inline void emit_avg3d_k2_inv1d(std::ostringstream& out, const std::string& pfx,
                                const std::string& o_ssa, const std::string& dim_ssa,
                                const std::string& pad_ssa, const std::string& dim_pp_ssa,
                                const std::string& out_inv_ssa) {
  // Exact 1D reciprocal for k=2, s=2, p in {0,1} along one axis (d in {0, 1, 2}):
  //   xs_raw = 2*o - p, xe_raw = xs_raw + 2
  //   count_include_pad=1: dp = max(min(xe_raw, dim + p) - xs_raw, 0)
  //   count_include_pad=0: dn = max(min(xe_raw, dim) - max(xs_raw, 0), 0)
  //   inv = (d == 2) ? 0.5f : ((d == 1) ? 1.0f : 0.0f) (exact IEEE-754, 0 FDiv!)
  out << "          %o2_" << pfx << " = spirv.ShiftLeftLogical " << o_ssa << ", %c1 : i32, i32\n"
      << "          %sr_" << pfx << " = spirv.ISub %o2_" << pfx << ", " << pad_ssa << " : i32\n"
      << "          %er_" << pfx << " = spirv.IAdd %sr_" << pfx << ", %c2 : i32\n"
      << "          %eplt_" << pfx << " = spirv.SLessThan %er_" << pfx << ", " << dim_pp_ssa
      << " : i32\n"
      << "          %ep_" << pfx << " = spirv.Select %eplt_" << pfx << ", %er_" << pfx << ", "
      << dim_pp_ssa << " : i1, i32\n"
      << "          %dp0_" << pfx << " = spirv.ISub %ep_" << pfx << ", %sr_" << pfx << " : i32\n"
      << "          %dpp_" << pfx << " = spirv.SGreaterThan %dp0_" << pfx << ", %c0 : i32\n"
      << "          %dp_" << pfx << " = spirv.Select %dpp_" << pfx << ", %dp0_" << pfx
      << ", %c0 : i1, i32\n"
      << "          %sgt_" << pfx << " = spirv.SGreaterThan %sr_" << pfx << ", %c0 : i32\n"
      << "          %sc_" << pfx << " = spirv.Select %sgt_" << pfx << ", %sr_" << pfx
      << ", %c0 : i1, i32\n"
      << "          %eclt_" << pfx << " = spirv.SLessThan %er_" << pfx << ", " << dim_ssa
      << " : i32\n"
      << "          %ec_" << pfx << " = spirv.Select %eclt_" << pfx << ", %er_" << pfx << ", "
      << dim_ssa << " : i1, i32\n"
      << "          %dn0_" << pfx << " = spirv.ISub %ec_" << pfx << ", %sc_" << pfx << " : i32\n"
      << "          %dnp_" << pfx << " = spirv.SGreaterThan %dn0_" << pfx << ", %c0 : i32\n"
      << "          %dn_" << pfx << " = spirv.Select %dnp_" << pfx << ", %dn0_" << pfx
      << ", %c0 : i1, i32\n"
      << "          %d_" << pfx << " = spirv.Select %count_inc_pad, %dp_" << pfx << ", %dn_" << pfx
      << " : i1, i32\n"
      << "          %eq2_" << pfx << " = spirv.IEqual %d_" << pfx << ", %c2 : i32\n"
      << "          %eq1_" << pfx << " = spirv.IEqual %d_" << pfx << ", %c1 : i32\n"
      << "          %i0_" << pfx << " = spirv.Select %eq1_" << pfx << ", %one_f, %z_f : i1, f32\n"
      << "          " << out_inv_ssa << " = spirv.Select %eq2_" << pfx << ", %half_f, %i0_" << pfx
      << " : i1, f32\n";
}

inline void emit_nn_idx(std::ostringstream& out, const std::string& pfx, const std::string& o_ssa,
                        const std::string& sc_ssa, const std::string& max_ssa,
                        const std::string& out_ssa) {
  out << "          %nnf_" << pfx << " = spirv.ConvertUToF " << o_ssa << " : i32 to f32\n"
      << "          %nnfh_" << pfx << " = spirv.FAdd %nnf_" << pfx << ", %half_f : f32\n"
      << "          %nnfu_" << pfx << " = spirv.Select %is_nn_exact, %nnfh_" << pfx << ", %nnf_"
      << pfx << " : i1, f32\n"
      << "          %nnp_" << pfx << " = spirv.FMul %nnfu_" << pfx << ", " << sc_ssa << " : f32\n"
      << "          %nnfl_" << pfx << " = spirv.GL.Floor %nnp_" << pfx << " : f32\n"
      << "          %nns_" << pfx << " = spirv.ConvertFToS %nnfl_" << pfx << " : f32 to i32\n"
      << "          %nnlt0_" << pfx << " = spirv.SLessThan %nns_" << pfx << ", %c0 : i32\n"
      << "          %nn0_" << pfx << " = spirv.Select %nnlt0_" << pfx << ", %c0, %nns_" << pfx
      << " : i1, i32\n"
      << "          %nngtm_" << pfx << " = spirv.SGreaterThan %nn0_" << pfx << ", " << max_ssa
      << " : i32\n"
      << "          " << out_ssa << " = spirv.Select %nngtm_" << pfx << ", " << max_ssa << ", %nn0_"
      << pfx << " : i1, i32\n";
}

inline void emit_nn_exact_range(std::ostringstream& out, const std::string& pfx,
                                const std::string& ix_ssa, const std::string& sc_ssa,
                                const std::string& max_i_ssa, const std::string& oX_ssa,
                                const std::string& oXf_ssa, const std::string& out_s,
                                const std::string& out_e) {
  // Computes exact contiguous [out_s, out_e) of outputs o in [0, oX) with nn_idx(o) == ix.
  // Exact for BOTH 'nearest' and 'nearest-exact', all scales > 0 (and <= 0), upsampling & downsampling.
  // Uses %v_rng (Function i32 variable) for O(1) boundary tightening (<= 3 iterations per end).
  out << "          %sp_" << pfx << " = spirv.FOrdGreaterThan " << sc_ssa << ", %z_f : f32\n"
      << "          %ss_" << pfx << " = spirv.Select %sp_" << pfx << ", " << sc_ssa
      << ", %one_f : i1, f32\n"
      << "          %ixf_" << pfx << " = spirv.ConvertUToF " << ix_ssa << " : i32 to f32\n"
      << "          %ixp1_" << pfx << " = spirv.IAdd " << ix_ssa << ", %c1 : i32\n"
      << "          %ixp1f_" << pfx << " = spirv.ConvertUToF %ixp1_" << pfx << " : i32 to f32\n"
      << "          %off_" << pfx << " = spirv.Select %is_nn_exact, %half_f, %z_f : i1, f32\n"
      << "          %hi_lim_" << pfx << " = spirv.FAdd " << oXf_ssa << ", %two_f : f32\n"
      << "          %loq0_" << pfx << " = spirv.FDiv %ixf_" << pfx << ", %ss_" << pfx << " : f32\n"
      << "          %loq1_" << pfx << " = spirv.FSub %loq0_" << pfx << ", %off_" << pfx << " : f32\n"
      << "          %lol0_" << pfx << " = spirv.FOrdLessThan %loq1_" << pfx << ", %ntwo_f : f32\n"
      << "          %loc0_" << pfx << " = spirv.Select %lol0_" << pfx << ", %ntwo_f, %loq1_" << pfx
      << " : i1, f32\n"
      << "          %log0_" << pfx << " = spirv.FOrdGreaterThan %loc0_" << pfx << ", %hi_lim_"
      << pfx << " : f32\n"
      << "          %loc1_" << pfx << " = spirv.Select %log0_" << pfx << ", %hi_lim_" << pfx
      << ", %loc0_" << pfx << " : i1, f32\n"
      << "          %lofl_" << pfx << " = spirv.GL.Floor %loc1_" << pfx << " : f32\n"
      << "          %loi0_" << pfx << " = spirv.ConvertFToS %lofl_" << pfx << " : f32 to i32\n"
      << "          %loi_" << pfx << " = spirv.ISub %loi0_" << pfx << ", %c1 : i32\n";
  b206::emit_clamp_0_hi(out, pfx + "cs", "%loi_" + pfx, oX_ssa, "%cs0_" + pfx);
  out << "          %iz_" << pfx << " = spirv.IEqual " << ix_ssa << ", %c0 : i32\n"
      << "          %snp_" << pfx << " = spirv.LogicalNot %sp_" << pfx << " : i1\n"
      << "          %csz_" << pfx << " = spirv.LogicalOr %iz_" << pfx << ", %snp_" << pfx
      << " : i1\n"
      << "          %cs_" << pfx << " = spirv.Select %csz_" << pfx << ", %c0, %cs0_" << pfx
      << " : i1, i32\n"
      << "          %hiq0_" << pfx << " = spirv.FDiv %ixp1f_" << pfx << ", %ss_" << pfx
      << " : f32\n"
      << "          %hiq1_" << pfx << " = spirv.FSub %hiq0_" << pfx << ", %off_" << pfx
      << " : f32\n"
      << "          %hil0_" << pfx << " = spirv.FOrdLessThan %hiq1_" << pfx << ", %ntwo_f : f32\n"
      << "          %hic0_" << pfx << " = spirv.Select %hil0_" << pfx << ", %ntwo_f, %hiq1_" << pfx
      << " : i1, f32\n"
      << "          %hig0_" << pfx << " = spirv.FOrdGreaterThan %hic0_" << pfx << ", %hi_lim_"
      << pfx << " : f32\n"
      << "          %hic1_" << pfx << " = spirv.Select %hig0_" << pfx << ", %hi_lim_" << pfx
      << ", %hic0_" << pfx << " : i1, f32\n"
      << "          %hifl_" << pfx << " = spirv.GL.Floor %hic1_" << pfx << " : f32\n"
      << "          %hii0_" << pfx << " = spirv.ConvertFToS %hifl_" << pfx << " : f32 to i32\n"
      << "          %hii_" << pfx << " = spirv.IAdd %hii0_" << pfx << ", %c2 : i32\n";
  b206::emit_clamp_0_hi(out, pfx + "ce", "%hii_" + pfx, oX_ssa, "%ce0_" + pfx);
  out << "          %ilast_" << pfx << " = spirv.IEqual " << ix_ssa << ", " << max_i_ssa
      << " : i32\n"
      << "          %ce1_" << pfx << " = spirv.Select %ilast_" << pfx << ", " << oX_ssa << ", %ce0_"
      << pfx << " : i1, i32\n"
      << "          %ce_np_" << pfx << " = spirv.Select %iz_" << pfx << ", " << oX_ssa
      << ", %c0 : i1, i32\n"
      << "          %ce_" << pfx << " = spirv.Select %sp_" << pfx << ", %ce1_" << pfx << ", %ce_np_"
      << pfx << " : i1, i32\n"
      // Tighten start: advance while r < ce && nn_idx(r) < ix
      << "          spirv.Store \"Function\" %v_rng, %cs_" << pfx << " : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sp_" << pfx << ", ^rtgo_" << pfx << ", ^rtend_"
      << pfx << "\n"
      << "          ^rtgo_" << pfx << ":\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^rsh_" << pfx << "\n"
      << "            ^rsh_" << pfx << ":\n"
      << "              %rs_" << pfx << " = spirv.Load \"Function\" %v_rng : i32\n"
      << "              %rsl_" << pfx << " = spirv.ULessThan %rs_" << pfx << ", %ce_" << pfx
      << " : i32\n"
      << "              spirv.BranchConditional %rsl_" << pfx << ", ^rsb_" << pfx << ", ^rse_"
      << pfx << "\n"
      << "            ^rsb_" << pfx << ":\n";
  emit_nn_idx(out, pfx + "ts", "%rs_" + pfx, sc_ssa, max_i_ssa, "%ms_" + pfx);
  out << "              %mslt_" << pfx << " = spirv.ULessThan %ms_" << pfx << ", " << ix_ssa
      << " : i32\n"
      << "              spirv.BranchConditional %mslt_" << pfx << ", ^rsc_" << pfx << ", ^rse_"
      << pfx << "\n"
      << "            ^rsc_" << pfx << ":\n"
      << "              %rsn_" << pfx << " = spirv.IAdd %rs_" << pfx << ", %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_rng, %rsn_" << pfx << " : i32\n"
      << "              spirv.Branch ^rsh_" << pfx << "\n"
      << "            ^rse_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^rtend_" << pfx << "\n"
      << "          ^rtend_" << pfx << ":\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          " << out_s << " = spirv.Load \"Function\" %v_rng : i32\n"
      // Tighten end: retreat while r > out_s && nn_idx(r - 1) > ix
      << "          spirv.Store \"Function\" %v_rng, %ce_" << pfx << " : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sp_" << pfx << ", ^rego_" << pfx << ", ^reend_"
      << pfx << "\n"
      << "          ^rego_" << pfx << ":\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^reh_" << pfx << "\n"
      << "            ^reh_" << pfx << ":\n"
      << "              %re_" << pfx << " = spirv.Load \"Function\" %v_rng : i32\n"
      << "              %reg_" << pfx << " = spirv.UGreaterThan %re_" << pfx << ", " << out_s
      << " : i32\n"
      << "              spirv.BranchConditional %reg_" << pfx << ", ^reb_" << pfx << ", ^ree_"
      << pfx << "\n"
      << "            ^reb_" << pfx << ":\n"
      << "              %rem1_" << pfx << " = spirv.ISub %re_" << pfx << ", %c1 : i32\n";
  emit_nn_idx(out, pfx + "te", "%rem1_" + pfx, sc_ssa, max_i_ssa, "%me_" + pfx);
  out << "              %megt_" << pfx << " = spirv.UGreaterThan %me_" << pfx << ", " << ix_ssa
      << " : i32\n"
      << "              spirv.BranchConditional %megt_" << pfx << ", ^rec_" << pfx << ", ^ree_"
      << pfx << "\n"
      << "            ^rec_" << pfx << ":\n"
      << "              spirv.Store \"Function\" %v_rng, %rem1_" << pfx << " : i32\n"
      << "              spirv.Branch ^reh_" << pfx << "\n"
      << "            ^ree_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^reend_" << pfx << "\n"
      << "          ^reend_" << pfx << ":\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          " << out_e << " = spirv.Load \"Function\" %v_rng : i32\n";
}

}  // namespace b207

// =============================================================================
// Kernels 1 & 2: metaflux_general_maxpool3d_2x2x2s2_{fwd,bwd} (modes 23/24)
// =============================================================================
std::string build_b207_maxpool3d_2x2x2s2_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV2F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV4F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV4I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n";
  if (!is_bwd) {
    out << "  spirv.GlobalVariable @arg0_v2f bind(0, 0) : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) : " << sbV4I32 << "\n"
        << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n";
  } else {
    out << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << sbV4I32 << "\n"
        << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg1_v2f bind(0, 1) {non_writable} : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << sbV4I32 << "\n";
  }
  for (int i = 3; i < 9; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  if (!is_bwd) {
    out << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_maxidx = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_maxbits = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_kd = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_kh = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_bk = spirv.Variable : !spirv.ptr<i32, Function>\n";
  } else {
    out << "    %v_dd = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_bk = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_w4f = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_w4u = spirv.Variable : !spirv.ptr<i32, Function>\n";
  }
  out << "    %c_m1 = spirv.Constant -1 : i32\n"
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
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_ninf_bits = spirv.Constant -8388608 : i32\n"
      << "    %neginf_f = spirv.Bitcast %c_ninf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %z_i16 = spirv.Constant 0 : i16\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n";
  if (!is_bwd) {
    out << "    %b0_v2f = spirv.mlir.addressof @arg0_v2f : " << sbV2F32 << "\n"
        << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n"
        << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
        << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << sbV4I32 << "\n"
        << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
        << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n"
        << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << sbV4F32 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n";
  } else {
    out << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << sbV4F32 << "\n"
        << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n"
        << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << sbV4I32 << "\n"
        << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
        << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
        << "    %b1_v2f = spirv.mlir.addressof @arg1_v2f : " << sbV2F32 << "\n"
        << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n"
        << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << sbV4I32 << "\n";
  }
  const char* const sn[6] = {"total_items", "flags", "pack_dh", "W", "pack_odh", "oW"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (3 + i) << " = spirv.mlir.addressof @arg" << (3 + i) << " : " << sbI32
        << "\n"
        << "    %p" << (3 + i) << "_0 = spirv.AccessChain %p" << (3 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (3 + i) << "_0 : i32\n";
  }

  out << "    %D = spirv.ShiftRightLogical %pack_dh, %c16 : i32, i32\n"
      << "    %H = spirv.BitwiseAnd %pack_dh, %c_ffff : i32\n"
      << "    %oD = spirv.ShiftRightLogical %pack_odh, %c16 : i32, i32\n"
      << "    %oH = spirv.BitwiseAnd %pack_odh, %c_ffff : i32\n"
      << "    %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    %d_nz = spirv.INotEqual %D, %c0 : i32\n"
      << "    %h_nz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %w_nz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %od_nz = spirv.INotEqual %oD, %c0 : i32\n"
      << "    %oh_nz = spirv.INotEqual %oH, %c0 : i32\n"
      << "    %ow_nz = spirv.INotEqual %oW, %c0 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %d_nz, %h_nz : i1\n"
      << "    %ok1 = spirv.LogicalAnd %w_nz, %od_nz : i1\n"
      << "    %ok2 = spirv.LogicalAnd %oh_nz, %ow_nz : i1\n"
      << "    %ok3 = spirv.LogicalAnd %ok0, %ok1 : i1\n"
      << "    %ok4 = spirv.LogicalAnd %ok3, %ok2 : i1\n"
      << "    %go = spirv.LogicalAnd %in_b, %ok4 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go, ^go_all, ^end_all\n"
      << "    ^go_all:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %vec_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %vec_b = spirv.BitwiseAnd %vec_sh, %c1 : i32\n"
      << "      %is_vec = spirv.INotEqual %vec_b, %c0 : i32\n"
      << "      %pd_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %pad_d = spirv.BitwiseAnd %pd_sh, %c1 : i32\n"
      << "      %ph_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %pad_h = spirv.BitwiseAnd %ph_sh, %c1 : i32\n"
      << "      %pw_sh = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "      %pad_w = spirv.BitwiseAnd %pw_sh, %c1 : i32\n"
      << "      %pad_or0 = spirv.BitwiseOr %pad_d, %pad_h : i32\n"
      << "      %pad_or = spirv.BitwiseOr %pad_or0, %pad_w : i32\n"
      << "      %pad_zero = spirv.IEqual %pad_or, %c0 : i32\n"
      << "      %w4_sh = spirv.ShiftRightLogical %flags, %c11 : i32, i32\n"
      << "      %w4_b = spirv.BitwiseAnd %w4_sh, %c1 : i32\n"
      << "      %is_w4 = spirv.INotEqual %w4_b, %c0 : i32\n"
      << "      %HW = spirv.IMul %H, %W : i32\n"
      << "      %DHW = spirv.IMul %D, %HW : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n"
      << "      %oDHW = spirv.IMul %oD, %oHW : i32\n";

  if (!is_bwd) {
    auto emit_mp3_fwd_one_scalar = [&](const std::string& pfx, int dt_mode,
                                       const std::string& ip_ssa, const std::string& od_ssa,
                                       const std::string& oh_ssa, const std::string& ow_ssa,
                                       const std::string& oidx_ssa) {
      out << "          %db0_" << pfx << " = spirv.ShiftLeftLogical " << od_ssa
          << ", %c1 : i32, i32\n"
          << "          %db_" << pfx << " = spirv.ISub %db0_" << pfx << ", %pad_d : i32\n"
          << "          %hb0_" << pfx << " = spirv.ShiftLeftLogical " << oh_ssa
          << ", %c1 : i32, i32\n"
          << "          %hb_" << pfx << " = spirv.ISub %hb0_" << pfx << ", %pad_h : i32\n"
          << "          %wb0_" << pfx << " = spirv.ShiftLeftLogical " << ow_ssa
          << ", %c1 : i32, i32\n"
          << "          %wb_" << pfx << " = spirv.ISub %wb0_" << pfx << ", %pad_w : i32\n"
          << "          %wb1_" << pfx << " = spirv.IAdd %wb_" << pfx << ", %c1 : i32\n"
          << "          %w0k_" << pfx << " = spirv.ULessThan %wb_" << pfx << ", %W : i32\n"
          << "          %w1k_" << pfx << " = spirv.ULessThan %wb1_" << pfx << ", %W : i32\n"
          << "          spirv.Store \"Function\" %v_acc, %neginf_f : f32\n"
          << "          spirv.Store \"Function\" %v_maxidx, %c_m1 : i32\n"
          << "          spirv.Store \"Function\" %v_maxbits, %c_ninf_bits : i32\n"
          << "          spirv.Store \"Function\" %v_kd, %c0 : i32\n"
          << "          spirv.mlir.loop control(DontUnroll) {\n"
          << "            spirv.Branch ^kdh_" << pfx << "\n"
          << "          ^kdh_" << pfx << ":\n"
          << "            %kd_" << pfx << " = spirv.Load \"Function\" %v_kd : i32\n"
          << "            %kdlt_" << pfx << " = spirv.ULessThan %kd_" << pfx << ", %c2 : i32\n"
          << "            spirv.BranchConditional %kdlt_" << pfx << ", ^kdb_" << pfx << ", ^kde_"
          << pfx << "\n"
          << "          ^kdb_" << pfx << ":\n"
          << "            %dc_" << pfx << " = spirv.IAdd %db_" << pfx << ", %kd_" << pfx
          << " : i32\n"
          << "            %dok_" << pfx << " = spirv.ULessThan %dc_" << pfx << ", %D : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dok_" << pfx << ", ^dgo_" << pfx << ", ^de_"
          << pfx << "\n"
          << "            ^dgo_" << pfx << ":\n"
          << "              %dhw_" << pfx << " = spirv.IMul %dc_" << pfx << ", %HW : i32\n"
          << "              spirv.Store \"Function\" %v_kh, %c0 : i32\n"
          << "              spirv.mlir.loop control(DontUnroll) {\n"
          << "                spirv.Branch ^khh_" << pfx << "\n"
          << "              ^khh_" << pfx << ":\n"
          << "                %kh_" << pfx << " = spirv.Load \"Function\" %v_kh : i32\n"
          << "                %khlt_" << pfx << " = spirv.ULessThan %kh_" << pfx << ", %c2 : i32\n"
          << "                spirv.BranchConditional %khlt_" << pfx << ", ^khb_" << pfx
          << ", ^khe_" << pfx << "\n"
          << "              ^khb_" << pfx << ":\n"
          << "                %hc_" << pfx << " = spirv.IAdd %hb_" << pfx << ", %kh_" << pfx
          << " : i32\n"
          << "                %hok_" << pfx << " = spirv.ULessThan %hc_" << pfx << ", %H : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %hok_" << pfx << ", ^hgo_" << pfx << ", ^he_"
          << pfx << "\n"
          << "                ^hgo_" << pfx << ":\n"
          << "                  %hw_" << pfx << " = spirv.IMul %hc_" << pfx << ", %W : i32\n"
          << "                  %dh_" << pfx << " = spirv.IAdd %dhw_" << pfx << ", %hw_" << pfx
          << " : i32\n"
          << "                  %ir_" << pfx << " = spirv.IAdd " << ip_ssa << ", %dh_" << pfx
          << " : i32\n";
      const std::string wks[2] = {"%w0k_" + pfx, "%w1k_" + pfx};
      const std::string wcs[2] = {"%wb_" + pfx, "%wb1_" + pfx};
      for (int kw = 0; kw < 2; ++kw) {
        const std::string tp = pfx + "_w" + std::to_string(kw);
        out << "                  spirv.mlir.selection {\n"
            << "                    spirv.BranchConditional " << wks[kw] << ", ^wl_" << tp
            << ", ^we_" << tp << "\n"
            << "                  ^wl_" << tp << ":\n"
            << "                    %el_" << tp << " = spirv.IAdd %ir_" << pfx << ", " << wcs[kw]
            << " : i32\n";
        if (dt_mode == 0) {
          out << "                    %lp_" << tp << " = spirv.AccessChain %b2_f32[%c0, %el_" << tp
              << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
              << "                    %vl_" << tp << " = spirv.Load \"StorageBuffer\" %lp_" << tp
              << " : f32\n";
        } else {
          out << "                    %lp_" << tp << " = spirv.AccessChain %b2_i16[%c0, %el_" << tp
              << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
              << "                    %l16_" << tp << " = spirv.Load \"StorageBuffer\" %lp_" << tp
              << " : i16\n"
              << "                    %lu_" << tp << " = spirv.UConvert %l16_" << tp
              << " : i16 to i32\n";
          b207::emit_to_f32_u16(out, tp, dt_mode, "%lu_" + tp, "%vl_" + tp);
        }
        out << "                    %cm_" << tp << " = spirv.Load \"Function\" %v_acc : f32\n"
            << "                    %ci_" << tp << " = spirv.Load \"Function\" %v_maxidx : i32\n"
            << "                    %fst_" << tp << " = spirv.SLessThan %ci_" << tp
            << ", %c0 : i32\n"
            << "                    %gt_" << tp << " = spirv.FOrdGreaterThan %vl_" << tp << ", %cm_"
            << tp << " : f32\n"
            << "                    %vn_" << tp << " = spirv.FUnordNotEqual %vl_" << tp << ", %vl_"
            << tp << " : f32\n"
            << "                    %mo_" << tp << " = spirv.FOrdEqual %cm_" << tp << ", %cm_" << tp
            << " : f32\n"
            << "                    %fn_" << tp << " = spirv.LogicalAnd %vn_" << tp << ", %mo_"
            << tp << " : i1\n"
            << "                    %b0_" << tp << " = spirv.LogicalOr %fst_" << tp << ", %gt_"
            << tp << " : i1\n"
            << "                    %bt_" << tp << " = spirv.LogicalOr %b0_" << tp << ", %fn_" << tp
            << " : i1\n"
            << "                    %ix_" << tp << " = spirv.IAdd %dh_" << pfx << ", " << wcs[kw]
            << " : i32\n"
            << "                    %nv_" << tp << " = spirv.Select %bt_" << tp << ", %vl_" << tp
            << ", %cm_" << tp << " : i1, f32\n"
            << "                    %ni_" << tp << " = spirv.Select %bt_" << tp << ", %ix_" << tp
            << ", %ci_" << tp << " : i1, i32\n"
            << "                    spirv.Store \"Function\" %v_acc, %nv_" << tp << " : f32\n"
            << "                    spirv.Store \"Function\" %v_maxidx, %ni_" << tp << " : i32\n";
        if (dt_mode != 0) {
          out << "                    %cr_" << tp << " = spirv.Load \"Function\" %v_maxbits : i32\n"
              << "                    %nr_" << tp << " = spirv.Select %bt_" << tp << ", %lu_" << tp
              << ", %cr_" << tp << " : i1, i32\n"
              << "                    spirv.Store \"Function\" %v_maxbits, %nr_" << tp << " : i32\n";
        }
        out << "                    spirv.Branch ^we_" << tp << "\n"
            << "                  ^we_" << tp << ":\n"
            << "                    spirv.mlir.merge\n"
            << "                  }\n";
      }
      out << "                  spirv.Branch ^he_" << pfx << "\n"
          << "                ^he_" << pfx << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^khc_" << pfx << "\n"
          << "              ^khc_" << pfx << ":\n"
          << "                %khn_" << pfx << " = spirv.IAdd %kh_" << pfx << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_kh, %khn_" << pfx << " : i32\n"
          << "                spirv.Branch ^khh_" << pfx << "\n"
          << "              ^khe_" << pfx << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^de_" << pfx << "\n"
          << "            ^de_" << pfx << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^kdc_" << pfx << "\n"
          << "          ^kdc_" << pfx << ":\n"
          << "            %kdn_" << pfx << " = spirv.IAdd %kd_" << pfx << ", %c1 : i32\n"
          << "            spirv.Store \"Function\" %v_kd, %kdn_" << pfx << " : i32\n"
          << "            spirv.Branch ^kdh_" << pfx << "\n"
          << "          ^kde_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %fi_" << pfx << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      if (dt_mode == 0) {
        out << "          %fm_" << pfx << " = spirv.Load \"Function\" %v_acc : f32\n"
            << "          %sp_" << pfx << " = spirv.AccessChain %b0_f32[%c0, " << oidx_ssa
            << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %sp_" << pfx << ", %fm_" << pfx << " : f32\n";
      } else {
        out << "          %fr_" << pfx << " = spirv.Load \"Function\" %v_maxbits : i32\n"
            << "          %hasv_" << pfx << " = spirv.SGreaterThanEqual %fi_" << pfx
            << ", %c0 : i32\n"
            << "          %ninf16_" << pfx << " = spirv.Constant "
            << ((dt_mode == 1) ? 0xFF80 : 0xFC00) << " : i32\n"
            << "          %ob_" << pfx << " = spirv.Select %hasv_" << pfx << ", %fr_" << pfx
            << ", %ninf16_" << pfx << " : i1, i32\n"
            << "          %o16_" << pfx << " = spirv.UConvert %ob_" << pfx << " : i32 to i16\n"
            << "          %sp_" << pfx << " = spirv.AccessChain %b0_i16[%c0, " << oidx_ssa
            << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %sp_" << pfx << ", %o16_" << pfx
            << " : i16\n";
      }
      out << "          %fhi_" << pfx << " = spirv.ShiftRightArithmetic %fi_" << pfx
          << ", %c31 : i32, i32\n"
          << "          %iv_" << pfx << " = spirv.CompositeConstruct %fi_" << pfx << ", %fhi_" << pfx
          << " : (i32, i32) -> vector<2xi32>\n"
          << "          %ipo_" << pfx << " = spirv.AccessChain %b1_v2i[%c0, " << oidx_ssa
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "          spirv.Store \"StorageBuffer\" %ipo_" << pfx << ", %iv_" << pfx
          << " : vector<2xi32>\n";
    };

    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %is_vec, ^mp3f_vec, ^mp3f_leg\n"
        << "      ^mp3f_vec:\n"
        << "        %fvsh = spirv.Select %dt_f32, %c1, %c2 : i1, i32\n"
        << "        %ftpr = spirv.ShiftRightLogical %oW, %fvsh : i32, i32\n"
        << "        %ftpr_ok = spirv.INotEqual %ftpr, %c0 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %ftpr_ok, ^mfv_go, ^mfv_end\n"
        << "        ^mfv_go:\n"
        << "          %fvt = spirv.UMod %gidx, %ftpr : i32\n"
        << "          %fvt0 = spirv.UDiv %gidx, %ftpr : i32\n"
        << "          %fvoh = spirv.UMod %fvt0, %oH : i32\n"
        << "          %fvt1 = spirv.UDiv %fvt0, %oH : i32\n"
        << "          %fvod = spirv.UMod %fvt1, %oD : i32\n"
        << "          %fvnc = spirv.UDiv %fvt1, %oD : i32\n"
        << "          %fvip = spirv.IMul %fvnc, %DHW : i32\n"
        << "          %fvow0 = spirv.ShiftLeftLogical %fvt, %fvsh : i32, i32\n"
        << "          %fvw0 = spirv.ShiftLeftLogical %fvow0, %c1 : i32, i32\n"
        << "          %fvd0 = spirv.ShiftLeftLogical %fvod, %c1 : i32, i32\n"
        << "          %fvd1 = spirv.IAdd %fvd0, %c1 : i32\n"
        << "          %fvd1_ok = spirv.ULessThan %fvd1, %D : i32\n"
        << "          %fvh0 = spirv.ShiftLeftLogical %fvoh, %c1 : i32, i32\n"
        << "          %fvh1 = spirv.IAdd %fvh0, %c1 : i32\n"
        << "          %fvh1_ok = spirv.ULessThan %fvh1, %H : i32\n"
        << "          %fv_dh_ok = spirv.LogicalAnd %fvd1_ok, %fvh1_ok : i1\n"
        << "          %fv_pdh = spirv.LogicalAnd %pad_zero, %fv_dh_ok : i1\n"
        << "          %fvob = spirv.ShiftLeftLogical %gidx, %fvsh : i32, i32\n"
        << "          %fvw_m7 = spirv.BitwiseAnd %W, %c7 : i32\n"
        << "          %fvw_al8 = spirv.IEqual %fvw_m7, %c0 : i32\n"
        << "          %fvw_m3 = spirv.BitwiseAnd %W, %c3 : i32\n"
        << "          %fvw_al4 = spirv.IEqual %fvw_m3, %c0 : i32\n";
    auto emit_mp3f_vec_dt = [&](const std::string& dtag, int dt_mode) {
      const int vw_out = (dt_mode == 0) ? 2 : 4;
      const int vw_in = 2 * vw_out;
      const char* const al_cond = (dt_mode == 0) ? "%fvw_al4" : "%fvw_al8";
      out << "          %fspan_" << dtag << " = spirv.IAdd %fvw0, %c" << vw_in << " : i32\n"
          << "          %fspok_" << dtag << " = spirv.ULessThanEqual %fspan_" << dtag
          << ", %W : i32\n"
          << "          %ff0_" << dtag << " = spirv.LogicalAnd %fv_pdh, %fspok_" << dtag << " : i1\n"
          << "          %ffast_" << dtag << " = spirv.LogicalAnd %ff0_" << dtag << ", " << al_cond
          << " : i1\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %ffast_" << dtag << ", ^mff_" << dtag << ", ^mfb_"
          << dtag << "\n"
          << "          ^mff_" << dtag << ":\n"
          << "            %d0hw_" << dtag << " = spirv.IMul %fvd0, %HW : i32\n"
          << "            %h0w_" << dtag << " = spirv.IMul %fvh0, %W : i32\n"
          << "            %dh00_" << dtag << " = spirv.IAdd %d0hw_" << dtag << ", %h0w_" << dtag
          << " : i32\n"
          << "            %idx00_" << dtag << " = spirv.IAdd %dh00_" << dtag << ", %fvw0 : i32\n"
          << "            %idx01_" << dtag << " = spirv.IAdd %idx00_" << dtag << ", %W : i32\n"
          << "            %idx10_" << dtag << " = spirv.IAdd %idx00_" << dtag << ", %HW : i32\n"
          << "            %idx11_" << dtag << " = spirv.IAdd %idx10_" << dtag << ", %W : i32\n"
          << "            %r00_" << dtag << " = spirv.IAdd %fvip, %idx00_" << dtag << " : i32\n";
      if (dt_mode == 0) {
        // f32: 16B v4f loads, slice d0 then slice d1 -> peak VGPRs <= 32, 16 SG/SIMD!
        out << "            %rv00_" << dtag << " = spirv.ShiftRightLogical %r00_" << dtag
            << ", %c2 : i32, i32\n"
            << "            %wvs_" << dtag << " = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
            << "            %hwvs_" << dtag << " = spirv.ShiftRightLogical %HW, %c2 : i32, i32\n"
            << "            %rv01_" << dtag << " = spirv.IAdd %rv00_" << dtag << ", %wvs_" << dtag
            << " : i32\n"
            << "            %rv10_" << dtag << " = spirv.IAdd %rv00_" << dtag << ", %hwvs_" << dtag
            << " : i32\n"
            << "            %rv11_" << dtag << " = spirv.IAdd %rv10_" << dtag << ", %wvs_" << dtag
            << " : i32\n"
            << "            %p00_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %rv00_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            %p01_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %rv01_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            %x00_" << dtag << " = spirv.Load \"StorageBuffer\" %p00_" << dtag
            << " : vector<4xf32>\n"
            << "            %x01_" << dtag << " = spirv.Load \"StorageBuffer\" %p01_" << dtag
            << " : vector<4xf32>\n";
        std::string cv[2], ci[2], cr;
        for (int k = 0; k < 2; ++k) {
          const std::string kt = dtag + "_d0k" + std::to_string(k);
          out << "            %a0_" << kt << " = spirv.CompositeExtract %x00_" << dtag << "["
              << (2 * k) << " : i32] : vector<4xf32>\n"
              << "            %a1_" << kt << " = spirv.CompositeExtract %x00_" << dtag << "["
              << (2 * k + 1) << " : i32] : vector<4xf32>\n"
              << "            %b0_" << kt << " = spirv.CompositeExtract %x01_" << dtag << "["
              << (2 * k) << " : i32] : vector<4xf32>\n"
              << "            %b1_" << kt << " = spirv.CompositeExtract %x01_" << dtag << "["
              << (2 * k + 1) << " : i32] : vector<4xf32>\n"
              << "            %ia0_" << kt << " = spirv.IAdd %idx00_" << dtag << ", %c" << (2 * k)
              << " : i32\n"
              << "            %ia1_" << kt << " = spirv.IAdd %idx00_" << dtag << ", %c"
              << (2 * k + 1) << " : i32\n"
              << "            %ib0_" << kt << " = spirv.IAdd %idx01_" << dtag << ", %c" << (2 * k)
              << " : i32\n"
              << "            %ib1_" << kt << " = spirv.IAdd %idx01_" << dtag << ", %c"
              << (2 * k + 1) << " : i32\n";
          cv[k] = "%a0_" + kt;
          ci[k] = "%ia0_" + kt;
          b207::emit_cmp_max_step(out, kt + "_1", "%a1_" + kt, "%ia1_" + kt, "", cv[k], ci[k], cr,
                                  false);
          b207::emit_cmp_max_step(out, kt + "_2", "%b0_" + kt, "%ib0_" + kt, "", cv[k], ci[k], cr,
                                  false);
          b207::emit_cmp_max_step(out, kt + "_3", "%b1_" + kt, "%ib1_" + kt, "", cv[k], ci[k], cr,
                                  false);
        }
        out << "            %p10_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %rv10_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            %p11_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %rv11_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            %x10_" << dtag << " = spirv.Load \"StorageBuffer\" %p10_" << dtag
            << " : vector<4xf32>\n"
            << "            %x11_" << dtag << " = spirv.Load \"StorageBuffer\" %p11_" << dtag
            << " : vector<4xf32>\n";
        for (int k = 0; k < 2; ++k) {
          const std::string kt = dtag + "_d1k" + std::to_string(k);
          out << "            %c0_" << kt << " = spirv.CompositeExtract %x10_" << dtag << "["
              << (2 * k) << " : i32] : vector<4xf32>\n"
              << "            %c1_" << kt << " = spirv.CompositeExtract %x10_" << dtag << "["
              << (2 * k + 1) << " : i32] : vector<4xf32>\n"
              << "            %d0_" << kt << " = spirv.CompositeExtract %x11_" << dtag << "["
              << (2 * k) << " : i32] : vector<4xf32>\n"
              << "            %d1_" << kt << " = spirv.CompositeExtract %x11_" << dtag << "["
              << (2 * k + 1) << " : i32] : vector<4xf32>\n"
              << "            %ic0_" << kt << " = spirv.IAdd %idx10_" << dtag << ", %c" << (2 * k)
              << " : i32\n"
              << "            %ic1_" << kt << " = spirv.IAdd %idx10_" << dtag << ", %c"
              << (2 * k + 1) << " : i32\n"
              << "            %id0_" << kt << " = spirv.IAdd %idx11_" << dtag << ", %c" << (2 * k)
              << " : i32\n"
              << "            %id1_" << kt << " = spirv.IAdd %idx11_" << dtag << ", %c"
              << (2 * k + 1) << " : i32\n";
          b207::emit_cmp_max_step(out, kt + "_4", "%c0_" + kt, "%ic0_" + kt, "", cv[k], ci[k], cr,
                                  false);
          b207::emit_cmp_max_step(out, kt + "_5", "%c1_" + kt, "%ic1_" + kt, "", cv[k], ci[k], cr,
                                  false);
          b207::emit_cmp_max_step(out, kt + "_6", "%d0_" + kt, "%id0_" + kt, "", cv[k], ci[k], cr,
                                  false);
          b207::emit_cmp_max_step(out, kt + "_7", "%d1_" + kt, "%id1_" + kt, "", cv[k], ci[k], cr,
                                  false);
        }
        out << "            %ov_" << dtag << " = spirv.CompositeConstruct " << cv[0] << ", "
            << cv[1] << " : (f32, f32) -> vector<2xf32>\n"
            << "            %dp_" << dtag << " = spirv.AccessChain %b0_v2f[%c0, %gidx] : "
            << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<2xf32>\n"
            << "            %ih0_" << dtag << " = spirv.ShiftRightArithmetic " << ci[0]
            << ", %c31 : i32, i32\n"
            << "            %ih1_" << dtag << " = spirv.ShiftRightArithmetic " << ci[1]
            << ", %c31 : i32, i32\n"
            << "            %iv_" << dtag << " = spirv.CompositeConstruct " << ci[0] << ", %ih0_"
            << dtag << ", " << ci[1] << ", %ih1_" << dtag
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "            %ip_" << dtag << " = spirv.AccessChain %b1_v4i[%c0, %gidx] : "
            << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %ip_" << dtag << ", %iv_" << dtag
            << " : vector<4xi32>\n";
      } else {
        // 16b (bf16/f16): DontUnroll 2-pass 8B v2i loop (2 outputs/pass, slice d0 then d1)
        // preserves raw winning 16-bit bits & keeps VGPR <= 32 -> 16 SG/SIMD!
        out << "            %rv00_" << dtag << " = spirv.ShiftRightLogical %r00_" << dtag
            << ", %c2 : i32, i32\n"
            << "            %wvs_" << dtag << " = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
            << "            %hwvs_" << dtag << " = spirv.ShiftRightLogical %HW, %c2 : i32, i32\n"
            << "            %rv01_" << dtag << " = spirv.IAdd %rv00_" << dtag << ", %wvs_" << dtag
            << " : i32\n"
            << "            %rv10_" << dtag << " = spirv.IAdd %rv00_" << dtag << ", %hwvs_" << dtag
            << " : i32\n"
            << "            %rv11_" << dtag << " = spirv.IAdd %rv10_" << dtag << ", %wvs_" << dtag
            << " : i32\n"
            << "            spirv.Store \"Function\" %v_bk, %c0 : i32\n"
            << "            spirv.Store \"Function\" %v_maxbits, %c0 : i32\n"
            << "            spirv.Store \"Function\" %v_maxidx, %c0 : i32\n"
            << "            spirv.mlir.loop control(DontUnroll) {\n"
            << "              spirv.Branch ^mpplh_" << dtag << "\n"
            << "            ^mpplh_" << dtag << ":\n"
            << "              %pp_" << dtag << " = spirv.Load \"Function\" %v_bk : i32\n"
            << "              %plt_" << dtag << " = spirv.ULessThan %pp_" << dtag << ", %c2 : i32\n"
            << "              spirv.BranchConditional %plt_" << dtag << ", ^mpplb_" << dtag
            << ", ^mpple_" << dtag << "\n"
            << "            ^mpplb_" << dtag << ":\n"
            << "              %rv00p_" << dtag << " = spirv.IAdd %rv00_" << dtag << ", %pp_" << dtag
            << " : i32\n"
            << "              %rv01p_" << dtag << " = spirv.IAdd %rv01_" << dtag << ", %pp_" << dtag
            << " : i32\n"
            << "              %p00_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rv00p_" << dtag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "              %p01_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rv01p_" << dtag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "              %x00_" << dtag << " = spirv.Load \"StorageBuffer\" %p00_" << dtag
            << " : vector<2xi32>\n"
            << "              %x01_" << dtag << " = spirv.Load \"StorageBuffer\" %p01_" << dtag
            << " : vector<2xi32>\n"
            << "              %csh_" << dtag << " = spirv.ShiftLeftLogical %pp_" << dtag
            << ", %c2 : i32, i32\n"
            << "              %bi00_" << dtag << " = spirv.IAdd %idx00_" << dtag << ", %csh_" << dtag
            << " : i32\n"
            << "              %bi01_" << dtag << " = spirv.IAdd %idx01_" << dtag << ", %csh_" << dtag
            << " : i32\n"
            << "              %bi10_" << dtag << " = spirv.IAdd %idx10_" << dtag << ", %csh_" << dtag
            << " : i32\n"
            << "              %bi11_" << dtag << " = spirv.IAdd %idx11_" << dtag << ", %csh_" << dtag
            << " : i32\n";
        std::string cv[2], ci[2], cr[2];
        for (int q = 0; q < 2; ++q) {
          const std::string wt = dtag + "_d0q" + std::to_string(q);
          out << "              %u0_" << wt << " = spirv.CompositeExtract %x00_" << dtag << "[" << q
              << " : i32] : vector<2xi32>\n"
              << "              %u1_" << wt << " = spirv.CompositeExtract %x01_" << dtag << "[" << q
              << " : i32] : vector<2xi32>\n"
              << "              %ra0_" << wt << " = spirv.BitwiseAnd %u0_" << wt
              << ", %c_ffff : i32\n"
              << "              %ra1_" << wt << " = spirv.ShiftRightLogical %u0_" << wt
              << ", %c16 : i32, i32\n"
              << "              %rb0_" << wt << " = spirv.BitwiseAnd %u1_" << wt
              << ", %c_ffff : i32\n"
              << "              %rb1_" << wt << " = spirv.ShiftRightLogical %u1_" << wt
              << ", %c16 : i32, i32\n";
          b207::emit_to_f32_u16(out, wt + "_a0", dt_mode, "%ra0_" + wt, "%fa0_" + wt);
          b207::emit_to_f32_u16(out, wt + "_a1", dt_mode, "%ra1_" + wt, "%fa1_" + wt);
          b207::emit_to_f32_u16(out, wt + "_b0", dt_mode, "%rb0_" + wt, "%fb0_" + wt);
          b207::emit_to_f32_u16(out, wt + "_b1", dt_mode, "%rb1_" + wt, "%fb1_" + wt);
          out << "              %ia0_" << wt << " = spirv.IAdd %bi00_" << dtag << ", %c" << (2 * q)
              << " : i32\n"
              << "              %ia1_" << wt << " = spirv.IAdd %bi00_" << dtag << ", %c"
              << (2 * q + 1) << " : i32\n"
              << "              %ib0_" << wt << " = spirv.IAdd %bi01_" << dtag << ", %c" << (2 * q)
              << " : i32\n"
              << "              %ib1_" << wt << " = spirv.IAdd %bi01_" << dtag << ", %c"
              << (2 * q + 1) << " : i32\n";
          cv[q] = "%fa0_" + wt;
          ci[q] = "%ia0_" + wt;
          cr[q] = "%ra0_" + wt;
          b207::emit_cmp_max_step(out, wt + "_1", "%fa1_" + wt, "%ia1_" + wt, "%ra1_" + wt, cv[q],
                                  ci[q], cr[q], true);
          b207::emit_cmp_max_step(out, wt + "_2", "%fb0_" + wt, "%ib0_" + wt, "%rb0_" + wt, cv[q],
                                  ci[q], cr[q], true);
          b207::emit_cmp_max_step(out, wt + "_3", "%fb1_" + wt, "%ib1_" + wt, "%rb1_" + wt, cv[q],
                                  ci[q], cr[q], true);
        }
        out << "              %rv10p_" << dtag << " = spirv.IAdd %rv10_" << dtag << ", %pp_" << dtag
            << " : i32\n"
            << "              %rv11p_" << dtag << " = spirv.IAdd %rv11_" << dtag << ", %pp_" << dtag
            << " : i32\n"
            << "              %p10_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rv10p_" << dtag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "              %p11_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rv11p_" << dtag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "              %x10_" << dtag << " = spirv.Load \"StorageBuffer\" %p10_" << dtag
            << " : vector<2xi32>\n"
            << "              %x11_" << dtag << " = spirv.Load \"StorageBuffer\" %p11_" << dtag
            << " : vector<2xi32>\n";
        for (int q = 0; q < 2; ++q) {
          const std::string wt = dtag + "_d1q" + std::to_string(q);
          out << "              %u0_" << wt << " = spirv.CompositeExtract %x10_" << dtag << "[" << q
              << " : i32] : vector<2xi32>\n"
              << "              %u1_" << wt << " = spirv.CompositeExtract %x11_" << dtag << "[" << q
              << " : i32] : vector<2xi32>\n"
              << "              %rc0_" << wt << " = spirv.BitwiseAnd %u0_" << wt
              << ", %c_ffff : i32\n"
              << "              %rc1_" << wt << " = spirv.ShiftRightLogical %u0_" << wt
              << ", %c16 : i32, i32\n"
              << "              %rd0_" << wt << " = spirv.BitwiseAnd %u1_" << wt
              << ", %c_ffff : i32\n"
              << "              %rd1_" << wt << " = spirv.ShiftRightLogical %u1_" << wt
              << ", %c16 : i32, i32\n";
          b207::emit_to_f32_u16(out, wt + "_c0", dt_mode, "%rc0_" + wt, "%fc0_" + wt);
          b207::emit_to_f32_u16(out, wt + "_c1", dt_mode, "%rc1_" + wt, "%fc1_" + wt);
          b207::emit_to_f32_u16(out, wt + "_d0", dt_mode, "%rd0_" + wt, "%fd0_" + wt);
          b207::emit_to_f32_u16(out, wt + "_d1", dt_mode, "%rd1_" + wt, "%fd1_" + wt);
          out << "              %ic0_" << wt << " = spirv.IAdd %bi10_" << dtag << ", %c" << (2 * q)
              << " : i32\n"
              << "              %ic1_" << wt << " = spirv.IAdd %bi10_" << dtag << ", %c"
              << (2 * q + 1) << " : i32\n"
              << "              %id0_" << wt << " = spirv.IAdd %bi11_" << dtag << ", %c" << (2 * q)
              << " : i32\n"
              << "              %id1_" << wt << " = spirv.IAdd %bi11_" << dtag << ", %c"
              << (2 * q + 1) << " : i32\n";
          b207::emit_cmp_max_step(out, wt + "_4", "%fc0_" + wt, "%ic0_" + wt, "%rc0_" + wt, cv[q],
                                  ci[q], cr[q], true);
          b207::emit_cmp_max_step(out, wt + "_5", "%fc1_" + wt, "%ic1_" + wt, "%rc1_" + wt, cv[q],
                                  ci[q], cr[q], true);
          b207::emit_cmp_max_step(out, wt + "_6", "%fd0_" + wt, "%id0_" + wt, "%rd0_" + wt, cv[q],
                                  ci[q], cr[q], true);
          b207::emit_cmp_max_step(out, wt + "_7", "%fd1_" + wt, "%id1_" + wt, "%rd1_" + wt, cv[q],
                                  ci[q], cr[q], true);
        }
        out << "              %ig0_" << dtag << " = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
            << "              %igp_" << dtag << " = spirv.IAdd %ig0_" << dtag << ", %pp_" << dtag
            << " : i32\n"
            << "              %ih0_" << dtag << " = spirv.ShiftRightArithmetic " << ci[0]
            << ", %c31 : i32, i32\n"
            << "              %ih1_" << dtag << " = spirv.ShiftRightArithmetic " << ci[1]
            << ", %c31 : i32, i32\n"
            << "              %iv_" << dtag << " = spirv.CompositeConstruct " << ci[0] << ", %ih0_"
            << dtag << ", " << ci[1] << ", %ih1_" << dtag
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "              %ip_" << dtag << " = spirv.AccessChain %b1_v4i[%c0, %igp_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "              spirv.Store \"StorageBuffer\" %ip_" << dtag << ", %iv_" << dtag
            << " : vector<4xi32>\n"
            << "              %ph_" << dtag << " = spirv.ShiftLeftLogical " << cr[1]
            << ", %c16 : i32, i32\n"
            << "              %pk_" << dtag << " = spirv.BitwiseOr " << cr[0] << ", %ph_" << dtag
            << " : i32\n"
            << "              %isp0_" << dtag << " = spirv.IEqual %pp_" << dtag << ", %c0 : i32\n"
            << "              %old0_" << dtag << " = spirv.Load \"Function\" %v_maxbits : i32\n"
            << "              %npk0_" << dtag << " = spirv.Select %isp0_" << dtag << ", %pk_"
            << dtag << ", %old0_" << dtag << " : i1, i32\n"
            << "              spirv.Store \"Function\" %v_maxbits, %npk0_" << dtag << " : i32\n"
            << "              spirv.Store \"Function\" %v_maxidx, %pk_" << dtag << " : i32\n"
            << "              spirv.Branch ^mpplc_" << dtag << "\n"
            << "            ^mpplc_" << dtag << ":\n"
            << "              %ppn_" << dtag << " = spirv.IAdd %pp_" << dtag << ", %c1 : i32\n"
            << "              spirv.Store \"Function\" %v_bk, %ppn_" << dtag << " : i32\n"
            << "              spirv.Branch ^mpplh_" << dtag << "\n"
            << "            ^mpple_" << dtag << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            %fpk0_" << dtag << " = spirv.Load \"Function\" %v_maxbits : i32\n"
            << "            %fpk1_" << dtag << " = spirv.Load \"Function\" %v_maxidx : i32\n"
            << "            %ov_" << dtag << " = spirv.CompositeConstruct %fpk0_" << dtag
            << ", %fpk1_" << dtag << " : (i32, i32) -> vector<2xi32>\n"
            << "            %dp_" << dtag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
            << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<2xi32>\n";
      }
      out << "            spirv.Branch ^mfdn_" << dtag << "\n"
          << "          ^mfb_" << dtag << ":\n"
          << "            spirv.Store \"Function\" %v_bk, %c0 : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^mblh_" << dtag << "\n"
          << "            ^mblh_" << dtag << ":\n"
          << "              %bk_" << dtag << " = spirv.Load \"Function\" %v_bk : i32\n"
          << "              %bkl_" << dtag << " = spirv.ULessThan %bk_" << dtag << ", %c" << vw_out
          << " : i32\n"
          << "              spirv.BranchConditional %bkl_" << dtag << ", ^mblb_" << dtag
          << ", ^mble_" << dtag << "\n"
          << "            ^mblb_" << dtag << ":\n"
          << "              %owk_" << dtag << " = spirv.IAdd %fvow0, %bk_" << dtag << " : i32\n"
          << "              %oik_" << dtag << " = spirv.IAdd %fvob, %bk_" << dtag << " : i32\n"
          << "              %owok_" << dtag << " = spirv.ULessThan %owk_" << dtag << ", %oW : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %owok_" << dtag << ", ^mk_" << dtag
          << ", ^mke_" << dtag << "\n"
          << "              ^mk_" << dtag << ":\n";
      emit_mp3_fwd_one_scalar(dtag + "_bl", dt_mode, "%fvip", "%fvod", "%fvoh", "%owk_" + dtag,
                              "%oik_" + dtag);
      out << "                spirv.Branch ^mke_" << dtag << "\n"
          << "              ^mke_" << dtag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^mblc_" << dtag << "\n"
          << "            ^mblc_" << dtag << ":\n"
          << "              %bkn_" << dtag << " = spirv.IAdd %bk_" << dtag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_bk, %bkn_" << dtag << " : i32\n"
          << "              spirv.Branch ^mblh_" << dtag << "\n"
          << "            ^mble_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^mfdn_" << dtag << "\n"
          << "          ^mfdn_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^mfv_f32, ^mfv_16\n"
        << "          ^mfv_f32:\n";
    emit_mp3f_vec_dt("mfv32", 0);
    out << "            spirv.Branch ^mfv_d\n"
        << "          ^mfv_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^mfv_bf, ^mfv_f16\n"
        << "            ^mfv_bf:\n";
    emit_mp3f_vec_dt("mfvbf", 1);
    out << "              spirv.Branch ^mfv_16d\n"
        << "            ^mfv_f16:\n";
    emit_mp3f_vec_dt("mfv16", 2);
    out << "              spirv.Branch ^mfv_16d\n"
        << "            ^mfv_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^mfv_d\n"
        << "          ^mfv_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^mfv_end\n"
        << "        ^mfv_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mp3f_done\n"
        << "      ^mp3f_leg:\n"
        << "        %ow = spirv.UMod %gidx, %oW : i32\n"
        << "        %t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "        %oh = spirv.UMod %t0, %oH : i32\n"
        << "        %t1 = spirv.UDiv %t0, %oH : i32\n"
        << "        %od = spirv.UMod %t1, %oD : i32\n"
        << "        %nc = spirv.UDiv %t1, %oD : i32\n"
        << "        %ip = spirv.IMul %nc, %DHW : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^dt_f32, ^dt_16\n"
        << "        ^dt_f32:\n";
    emit_mp3_fwd_one_scalar("lf32", 0, "%ip", "%od", "%oh", "%ow", "%gidx");
    out << "          spirv.Branch ^dt_d\n"
        << "        ^dt_16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^dt_bf, ^dt_f16\n"
        << "          ^dt_bf:\n";
    emit_mp3_fwd_one_scalar("lbf", 1, "%ip", "%od", "%oh", "%ow", "%gidx");
    out << "            spirv.Branch ^dt_16d\n"
        << "          ^dt_f16:\n";
    emit_mp3_fwd_one_scalar("lf16", 2, "%ip", "%od", "%oh", "%ow", "%gidx");
    out << "            spirv.Branch ^dt_16d\n"
        << "          ^dt_16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^dt_d\n"
        << "        ^dt_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mp3f_done\n"
        << "      ^mp3f_done:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  } else {
    // MaxPool3d 2x2x2 s=2 bwd: windows are 100% disjoint for ALL pad_d/h/w in {0, 1}!
    // Every input voxel (id, ih, iw) belongs to at most ONE output (od, oh, ow) = ((id+pd)>>1, ...).
    auto emit_mp3_bwd_one_scalar = [&](const std::string& pfx, bool is_f32,
                                       const std::string& ip_ssa, const std::string& op_ssa,
                                       const std::string& id_ssa, const std::string& ih_ssa,
                                       const std::string& iw_ssa) {
      out << "          %dp_" << pfx << " = spirv.IAdd " << id_ssa << ", %pad_d : i32\n"
          << "          %hp_" << pfx << " = spirv.IAdd " << ih_ssa << ", %pad_h : i32\n"
          << "          %wp_" << pfx << " = spirv.IAdd " << iw_ssa << ", %pad_w : i32\n"
          << "          %od_" << pfx << " = spirv.ShiftRightLogical %dp_" << pfx
          << ", %c1 : i32, i32\n"
          << "          %oh_" << pfx << " = spirv.ShiftRightLogical %hp_" << pfx
          << ", %c1 : i32, i32\n"
          << "          %ow_" << pfx << " = spirv.ShiftRightLogical %wp_" << pfx
          << ", %c1 : i32, i32\n"
          << "          %dr_" << pfx << " = spirv.IMul " << id_ssa << ", %HW : i32\n"
          << "          %hr_" << pfx << " = spirv.IMul " << ih_ssa << ", %W : i32\n"
          << "          %dhr_" << pfx << " = spirv.IAdd %dr_" << pfx << ", %hr_" << pfx << " : i32\n"
          << "          %tgt_" << pfx << " = spirv.IAdd %dhr_" << pfx << ", " << iw_ssa << " : i32\n"
          << "          %di_" << pfx << " = spirv.IAdd " << ip_ssa << ", %tgt_" << pfx << " : i32\n"
          << "          %odk_" << pfx << " = spirv.ULessThan %od_" << pfx << ", %oD : i32\n"
          << "          %ohk_" << pfx << " = spirv.ULessThan %oh_" << pfx << ", %oH : i32\n"
          << "          %owk_" << pfx << " = spirv.ULessThan %ow_" << pfx << ", %oW : i32\n"
          << "          %ok0_" << pfx << " = spirv.LogicalAnd %odk_" << pfx << ", %ohk_" << pfx
          << " : i1\n"
          << "          %ok_" << pfx << " = spirv.LogicalAnd %ok0_" << pfx << ", %owk_" << pfx
          << " : i1\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %ok_" << pfx << ", ^hit_" << pfx << ", ^miss_"
          << pfx << "\n"
          << "          ^hit_" << pfx << ":\n"
          << "            %odr_" << pfx << " = spirv.IMul %od_" << pfx << ", %oHW : i32\n"
          << "            %ohr_" << pfx << " = spirv.IMul %oh_" << pfx << ", %oW : i32\n"
          << "            %ob0_" << pfx << " = spirv.IAdd " << op_ssa << ", %odr_" << pfx
          << " : i32\n"
          << "            %ob1_" << pfx << " = spirv.IAdd %ob0_" << pfx << ", %ohr_" << pfx
          << " : i32\n"
          << "            %oi_" << pfx << " = spirv.IAdd %ob1_" << pfx << ", %ow_" << pfx
          << " : i32\n"
          << "            %ip_" << pfx << " = spirv.AccessChain %b2_v2i[%c0, %oi_" << pfx
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %iv_" << pfx << " = spirv.Load \"StorageBuffer\" %ip_" << pfx
          << " : vector<2xi32>\n"
          << "            %ilo_" << pfx << " = spirv.CompositeExtract %iv_" << pfx
          << "[0 : i32] : vector<2xi32>\n"
          << "            %ihi_" << pfx << " = spirv.CompositeExtract %iv_" << pfx
          << "[1 : i32] : vector<2xi32>\n"
          << "            %ixr_" << pfx << " = spirv.BitwiseXor %ilo_" << pfx << ", %tgt_" << pfx
          << " : i32\n"
          << "            %ior_" << pfx << " = spirv.BitwiseOr %ixr_" << pfx << ", %ihi_" << pfx
          << " : i32\n"
          << "            %mt_" << pfx << " = spirv.IEqual %ior_" << pfx << ", %c0 : i32\n";
      if (is_f32) {
        out << "            %gp_" << pfx << " = spirv.AccessChain %b1_f32[%c0, %oi_" << pfx
            << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
            << "            %gv_" << pfx << " = spirv.Load \"StorageBuffer\" %gp_" << pfx
            << " : f32\n"
            << "            %ov_" << pfx << " = spirv.Select %mt_" << pfx << ", %gv_" << pfx
            << ", %z_f : i1, f32\n"
            << "            %dpw_" << pfx << " = spirv.AccessChain %b0_f32[%c0, %di_" << pfx
            << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dpw_" << pfx << ", %ov_" << pfx
            << " : f32\n";
      } else {
        out << "            %gp_" << pfx << " = spirv.AccessChain %b1_i16[%c0, %oi_" << pfx
            << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            %gv_" << pfx << " = spirv.Load \"StorageBuffer\" %gp_" << pfx
            << " : i16\n"
            << "            %ov_" << pfx << " = spirv.Select %mt_" << pfx << ", %gv_" << pfx
            << ", %z_i16 : i1, i16\n"
            << "            %dpw_" << pfx << " = spirv.AccessChain %b0_i16[%c0, %di_" << pfx
            << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dpw_" << pfx << ", %ov_" << pfx
            << " : i16\n";
      }
      out << "            spirv.Branch ^done_" << pfx << "\n"
          << "          ^miss_" << pfx << ":\n";
      if (is_f32) {
        out << "            %dpz_" << pfx << " = spirv.AccessChain %b0_f32[%c0, %di_" << pfx
            << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dpz_" << pfx << ", %z_f : f32\n";
      } else {
        out << "            %dpz_" << pfx << " = spirv.AccessChain %b0_i16[%c0, %di_" << pfx
            << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dpz_" << pfx << ", %z_i16 : i16\n";
      }
      out << "            spirv.Branch ^done_" << pfx << "\n"
          << "          ^done_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };

    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %is_vec, ^mp3b_vec, ^mp3b_leg\n"
        << "      ^mp3b_vec:\n"
        << "        %vsh = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
        << "        %tpr = spirv.ShiftRightLogical %W, %vsh : i32, i32\n"
        << "        %tpr_ok = spirv.INotEqual %tpr, %c0 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %tpr_ok, ^mbv_go, ^mbv_end\n"
        << "        ^mbv_go:\n"
        << "          %vt = spirv.UMod %gidx, %tpr : i32\n"
        << "          %vt0 = spirv.UDiv %gidx, %tpr : i32\n"
        << "          %voh = spirv.UMod %vt0, %oH : i32\n"
        << "          %vt1 = spirv.UDiv %vt0, %oH : i32\n"
        << "          %vod = spirv.UMod %vt1, %oD : i32\n"
        << "          %vnc = spirv.UDiv %vt1, %oD : i32\n"
        << "          %vid0 = spirv.ShiftLeftLogical %vod, %c1 : i32, i32\n"
        << "          %vih0 = spirv.ShiftLeftLogical %voh, %c1 : i32, i32\n"
        << "          %vih1 = spirv.IAdd %vih0, %c1 : i32\n"
        << "          %vid0_ok = spirv.ULessThan %vid0, %D : i32\n"
        << "          %vih0_ok = spirv.ULessThan %vih0, %H : i32\n"
        << "          %vih1_ok = spirv.ULessThan %vih1, %H : i32\n"
        << "          %vw0 = spirv.ShiftLeftLogical %vt, %vsh : i32, i32\n"
        << "          %vqw = spirv.ISub %vsh, %c1 : i32\n"
        << "          %vow0 = spirv.ShiftLeftLogical %vt, %vqw : i32, i32\n"
        << "          %vip = spirv.IMul %vnc, %DHW : i32\n"
        << "          %vop = spirv.IMul %vnc, %oDHW : i32\n"
        << "          %vodr = spirv.IMul %vod, %oHW : i32\n"
        << "          %vohr = spirv.IMul %voh, %oW : i32\n"
        << "          %vob0 = spirv.IAdd %vop, %vodr : i32\n"
        << "          %vob = spirv.IAdd %vob0, %vohr : i32\n"
        << "          %vow2 = spirv.ShiftLeftLogical %oW, %c1 : i32, i32\n"
        << "          %vow_cov = spirv.UGreaterThanEqual %vow2, %W : i32\n"
        << "          %vow_m3 = spirv.BitwiseAnd %oW, %c3 : i32\n"
        << "          %vow_al4 = spirv.IEqual %vow_m3, %c0 : i32\n"
        << "          %vow_m1 = spirv.BitwiseAnd %oW, %c1 : i32\n"
        << "          %vow_al2 = spirv.IEqual %vow_m1, %c0 : i32\n"
        << "          %vw_m7 = spirv.BitwiseAnd %W, %c7 : i32\n"
        << "          %vw_al8 = spirv.IEqual %vw_m7, %c0 : i32\n"
        << "          %vw_m3 = spirv.BitwiseAnd %W, %c3 : i32\n"
        << "          %vw_al4 = spirv.IEqual %vw_m3, %c0 : i32\n";
    auto emit_mp3b_vec_dt = [&](const std::string& dtag, bool is_f32) {
      const int vw = is_f32 ? 4 : 8;
      const int vw_sh = is_f32 ? 2 : 3;
      const char* const wal = is_f32 ? "%vw_al4" : "%vw_al8";
      const char* const owal = is_f32 ? "%vow_al2" : "%vow_al4";
      out << "          %bspan_" << dtag << " = spirv.IAdd %vw0, %c" << vw << " : i32\n"
          << "          %bspok_" << dtag << " = spirv.ULessThanEqual %bspan_" << dtag
          << ", %W : i32\n"
          << "          %bf0_" << dtag << " = spirv.LogicalAnd %pad_zero, %vid0_ok : i1\n"
          << "          %bf1_" << dtag << " = spirv.LogicalAnd %bf0_" << dtag << ", %vih0_ok : i1\n"
          << "          %bf2_" << dtag << " = spirv.LogicalAnd %bf1_" << dtag << ", %bspok_" << dtag
          << " : i1\n"
          << "          %bf3_" << dtag << " = spirv.LogicalAnd %bf2_" << dtag << ", " << wal
          << " : i1\n"
          << "          %bf4_" << dtag << " = spirv.LogicalAnd %bf3_" << dtag << ", " << owal
          << " : i1\n"
          << "          %bfast_" << dtag << " = spirv.LogicalAnd %bf4_" << dtag
          << ", %vow_cov : i1\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %bfast_" << dtag << ", ^mbf_" << dtag << ", ^mbb_"
          << dtag << "\n"
          << "          ^mbf_" << dtag << ":\n"
          << "            %oe_" << dtag << " = spirv.IAdd %vob, %vow0 : i32\n"
          << "            %wvs_" << dtag << " = spirv.ShiftRightLogical %W, %c" << vw_sh
          << " : i32, i32\n"
          << "            %hwvs_" << dtag << " = spirv.ShiftRightLogical %HW, %c" << vw_sh
          << " : i32, i32\n"
          << "            %d0hw_" << dtag << " = spirv.IMul %vid0, %HW : i32\n"
          << "            %h0w_" << dtag << " = spirv.IMul %vih0, %W : i32\n"
          << "            %dh00_" << dtag << " = spirv.IAdd %d0hw_" << dtag << ", %h0w_" << dtag
          << " : i32\n"
          << "            %tgt00_" << dtag << " = spirv.IAdd %dh00_" << dtag << ", %vw0 : i32\n"
          << "            %di00_" << dtag << " = spirv.IAdd %vip, %tgt00_" << dtag << " : i32\n"
          << "            %dv00_" << dtag << " = spirv.ShiftRightLogical %di00_" << dtag << ", %c"
          << vw_sh << " : i32, i32\n";
      if (is_f32) {
        // Load 1 v2f (2 grad_out) + 1 v4i (2 i64 indices) ONCE for the entire 2x2x4 brick!
        out << "            %ov2_" << dtag << " = spirv.ShiftRightLogical %oe_" << dtag
            << ", %c1 : i32, i32\n"
            << "            %gp_" << dtag << " = spirv.AccessChain %b1_v2f[%c0, %ov2_" << dtag
            << "] : " << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
            << "            %gv_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag
            << " : vector<2xf32>\n"
            << "            %g0_" << dtag << " = spirv.CompositeExtract %gv_" << dtag
            << "[0 : i32] : vector<2xf32>\n"
            << "            %g1_" << dtag << " = spirv.CompositeExtract %gv_" << dtag
            << "[1 : i32] : vector<2xf32>\n"
            << "            %ip_" << dtag << " = spirv.AccessChain %b2_v4i[%c0, %ov2_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %ixv_" << dtag << " = spirv.Load \"StorageBuffer\" %ip_" << dtag
            << " : vector<4xi32>\n"
            << "            %lo0_" << dtag << " = spirv.CompositeExtract %ixv_" << dtag
            << "[0 : i32] : vector<4xi32>\n"
            << "            %hi0_" << dtag << " = spirv.CompositeExtract %ixv_" << dtag
            << "[1 : i32] : vector<4xi32>\n"
            << "            %lo1_" << dtag << " = spirv.CompositeExtract %ixv_" << dtag
            << "[2 : i32] : vector<4xi32>\n"
            << "            %hi1_" << dtag << " = spirv.CompositeExtract %ixv_" << dtag
            << "[3 : i32] : vector<4xi32>\n"
            << "            %hz0_" << dtag << " = spirv.IEqual %hi0_" << dtag << ", %c0 : i32\n"
            << "            %hz1_" << dtag << " = spirv.IEqual %hi1_" << dtag << ", %c0 : i32\n"
            << "            spirv.Store \"Function\" %v_dd, %c0 : i32\n"
            << "            spirv.mlir.loop control(DontUnroll) {\n"
            << "              spirv.Branch ^ddh_" << dtag << "\n"
            << "            ^ddh_" << dtag << ":\n"
            << "              %dd_" << dtag << " = spirv.Load \"Function\" %v_dd : i32\n"
            << "              %ddlt_" << dtag << " = spirv.ULessThan %dd_" << dtag << ", %c2 : i32\n"
            << "              spirv.BranchConditional %ddlt_" << dtag << ", ^ddb_" << dtag
            << ", ^dde_" << dtag << "\n"
            << "            ^ddb_" << dtag << ":\n"
            << "              %idd_" << dtag << " = spirv.IAdd %vid0, %dd_" << dtag << " : i32\n"
            << "              %idd_ok_" << dtag << " = spirv.ULessThan %idd_" << dtag
            << ", %D : i32\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %idd_ok_" << dtag << ", ^ddg_" << dtag
            << ", ^ddx_" << dtag << "\n"
            << "              ^ddg_" << dtag << ":\n"
            << "                %isd1_" << dtag << " = spirv.INotEqual %dd_" << dtag
            << ", %c0 : i32\n"
            << "                %doff_" << dtag << " = spirv.Select %isd1_" << dtag
            << ", %HW, %c0 : i1, i32\n"
            << "                %dvoff_" << dtag << " = spirv.Select %isd1_" << dtag << ", %hwvs_"
            << dtag << ", %c0 : i1, i32\n"
            << "                %tb0_" << dtag << " = spirv.IAdd %tgt00_" << dtag << ", %doff_"
            << dtag << " : i32\n"
            << "                %dv0_" << dtag << " = spirv.IAdd %dv00_" << dtag << ", %dvoff_"
            << dtag << " : i32\n"
            << "                %dv1_" << dtag << " = spirv.IAdd %dv0_" << dtag << ", %wvs_" << dtag
            << " : i32\n"
            << "                %d0_0_" << dtag << " = spirv.ISub %lo0_" << dtag << ", %tb0_" << dtag
            << " : i32\n"
            << "                %d0_1_" << dtag << " = spirv.ISub %lo1_" << dtag << ", %tb0_" << dtag
            << " : i32\n"
            << "                %e00_" << dtag << " = spirv.IEqual %d0_0_" << dtag << ", %c0 : i32\n"
            << "                %e01_" << dtag << " = spirv.IEqual %d0_0_" << dtag << ", %c1 : i32\n"
            << "                %e02_" << dtag << " = spirv.IEqual %d0_1_" << dtag << ", %c2 : i32\n"
            << "                %e03_" << dtag << " = spirv.IEqual %d0_1_" << dtag << ", %c3 : i32\n"
            << "                %m00_" << dtag << " = spirv.LogicalAnd %e00_" << dtag << ", %hz0_"
            << dtag << " : i1\n"
            << "                %m01_" << dtag << " = spirv.LogicalAnd %e01_" << dtag << ", %hz0_"
            << dtag << " : i1\n"
            << "                %m02_" << dtag << " = spirv.LogicalAnd %e02_" << dtag << ", %hz1_"
            << dtag << " : i1\n"
            << "                %m03_" << dtag << " = spirv.LogicalAnd %e03_" << dtag << ", %hz1_"
            << dtag << " : i1\n"
            << "                %r00v_" << dtag << " = spirv.Select %m00_" << dtag << ", %g0_" << dtag
            << ", %z_f : i1, f32\n"
            << "                %r01v_" << dtag << " = spirv.Select %m01_" << dtag << ", %g0_" << dtag
            << ", %z_f : i1, f32\n"
            << "                %r02v_" << dtag << " = spirv.Select %m02_" << dtag << ", %g1_" << dtag
            << ", %z_f : i1, f32\n"
            << "                %r03v_" << dtag << " = spirv.Select %m03_" << dtag << ", %g1_" << dtag
            << ", %z_f : i1, f32\n"
            << "                %ov0_" << dtag << " = spirv.CompositeConstruct %r00v_" << dtag
            << ", %r01v_" << dtag << ", %r02v_" << dtag << ", %r03v_" << dtag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                %dp0_" << dtag << " = spirv.AccessChain %b0_v4f[%c0, %dv0_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %dp0_" << dtag << ", %ov0_" << dtag
            << " : vector<4xf32>\n"
            << "                spirv.mlir.selection {\n"
            << "                  spirv.BranchConditional %vih1_ok, ^mb1_" << dtag << ", ^mb1e_"
            << dtag << "\n"
            << "                ^mb1_" << dtag << ":\n"
            << "                  %d1_0_" << dtag << " = spirv.ISub %d0_0_" << dtag << ", %W : i32\n"
            << "                  %d1_1_" << dtag << " = spirv.ISub %d0_1_" << dtag << ", %W : i32\n"
            << "                  %e10_" << dtag << " = spirv.IEqual %d1_0_" << dtag
            << ", %c0 : i32\n"
            << "                  %e11_" << dtag << " = spirv.IEqual %d1_0_" << dtag
            << ", %c1 : i32\n"
            << "                  %e12_" << dtag << " = spirv.IEqual %d1_1_" << dtag
            << ", %c2 : i32\n"
            << "                  %e13_" << dtag << " = spirv.IEqual %d1_1_" << dtag
            << ", %c3 : i32\n"
            << "                  %m10_" << dtag << " = spirv.LogicalAnd %e10_" << dtag << ", %hz0_"
            << dtag << " : i1\n"
            << "                  %m11_" << dtag << " = spirv.LogicalAnd %e11_" << dtag << ", %hz0_"
            << dtag << " : i1\n"
            << "                  %m12_" << dtag << " = spirv.LogicalAnd %e12_" << dtag << ", %hz1_"
            << dtag << " : i1\n"
            << "                  %m13_" << dtag << " = spirv.LogicalAnd %e13_" << dtag << ", %hz1_"
            << dtag << " : i1\n"
            << "                  %r10v_" << dtag << " = spirv.Select %m10_" << dtag << ", %g0_"
            << dtag << ", %z_f : i1, f32\n"
            << "                  %r11v_" << dtag << " = spirv.Select %m11_" << dtag << ", %g0_"
            << dtag << ", %z_f : i1, f32\n"
            << "                  %r12v_" << dtag << " = spirv.Select %m12_" << dtag << ", %g1_"
            << dtag << ", %z_f : i1, f32\n"
            << "                  %r13v_" << dtag << " = spirv.Select %m13_" << dtag << ", %g1_"
            << dtag << ", %z_f : i1, f32\n"
            << "                  %ov1_" << dtag << " = spirv.CompositeConstruct %r10v_" << dtag
            << ", %r11v_" << dtag << ", %r12v_" << dtag << ", %r13v_" << dtag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                  %dp1_" << dtag << " = spirv.AccessChain %b0_v4f[%c0, %dv1_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                  spirv.Store \"StorageBuffer\" %dp1_" << dtag << ", %ov1_" << dtag
            << " : vector<4xf32>\n"
            << "                  spirv.Branch ^mb1e_" << dtag << "\n"
            << "                ^mb1e_" << dtag << ":\n"
            << "                  spirv.mlir.merge\n"
            << "                }\n"
            << "                spirv.Branch ^ddx_" << dtag << "\n"
            << "              ^ddx_" << dtag << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^ddc_" << dtag << "\n"
            << "            ^ddc_" << dtag << ":\n"
            << "              %ddn_" << dtag << " = spirv.IAdd %dd_" << dtag << ", %c1 : i32\n"
            << "              spirv.Store \"Function\" %v_dd, %ddn_" << dtag << " : i32\n"
            << "              spirv.Branch ^ddh_" << dtag << "\n"
            << "            ^dde_" << dtag << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      } else {
        // 16b unified (bf16/f16): 1 v2i grad_out load + 2 v4i index loads -> up to 4 v4i stores!
        out << "            %ov4_" << dtag << " = spirv.ShiftRightLogical %oe_" << dtag
            << ", %c2 : i32, i32\n"
            << "            %gp_" << dtag << " = spirv.AccessChain %b1_v2i[%c0, %ov4_" << dtag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            %gv_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag
            << " : vector<2xi32>\n"
            << "            %gw0_" << dtag << " = spirv.CompositeExtract %gv_" << dtag
            << "[0 : i32] : vector<2xi32>\n"
            << "            %gw1_" << dtag << " = spirv.CompositeExtract %gv_" << dtag
            << "[1 : i32] : vector<2xi32>\n"
            << "            %g0_" << dtag << " = spirv.BitwiseAnd %gw0_" << dtag
            << ", %c_ffff : i32\n"
            << "            %g1_" << dtag << " = spirv.ShiftRightLogical %gw0_" << dtag
            << ", %c16 : i32, i32\n"
            << "            %g2_" << dtag << " = spirv.BitwiseAnd %gw1_" << dtag
            << ", %c_ffff : i32\n"
            << "            %g3_" << dtag << " = spirv.ShiftRightLogical %gw1_" << dtag
            << ", %c16 : i32, i32\n"
            << "            %ixb0_" << dtag << " = spirv.ShiftLeftLogical %ov4_" << dtag
            << ", %c1 : i32, i32\n"
            << "            %ixb1_" << dtag << " = spirv.IAdd %ixb0_" << dtag << ", %c1 : i32\n"
            << "            %ip0_" << dtag << " = spirv.AccessChain %b2_v4i[%c0, %ixb0_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %ip1_" << dtag << " = spirv.AccessChain %b2_v4i[%c0, %ixb1_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %ixv0_" << dtag << " = spirv.Load \"StorageBuffer\" %ip0_" << dtag
            << " : vector<4xi32>\n"
            << "            %ixv1_" << dtag << " = spirv.Load \"StorageBuffer\" %ip1_" << dtag
            << " : vector<4xi32>\n";
        for (int k = 0; k < 4; ++k) {
          const std::string ks = std::to_string(k);
          const std::string xv = (k < 2) ? ("%ixv0_" + dtag) : ("%ixv1_" + dtag);
          const int q = k & 1;
          out << "            %lo" << ks << "_" << dtag << " = spirv.CompositeExtract " << xv << "["
              << (2 * q) << " : i32] : vector<4xi32>\n"
              << "            %hi" << ks << "_" << dtag << " = spirv.CompositeExtract " << xv << "["
              << (2 * q + 1) << " : i32] : vector<4xi32>\n"
              << "            %hz" << ks << "_" << dtag << " = spirv.IEqual %hi" << ks << "_"
              << dtag << ", %c0 : i32\n";
        }
        out << "            spirv.Store \"Function\" %v_dd, %c0 : i32\n"
            << "            spirv.mlir.loop control(DontUnroll) {\n"
            << "              spirv.Branch ^ddh_" << dtag << "\n"
            << "            ^ddh_" << dtag << ":\n"
            << "              %dd_" << dtag << " = spirv.Load \"Function\" %v_dd : i32\n"
            << "              %ddlt_" << dtag << " = spirv.ULessThan %dd_" << dtag << ", %c2 : i32\n"
            << "              spirv.BranchConditional %ddlt_" << dtag << ", ^ddb_" << dtag
            << ", ^dde_" << dtag << "\n"
            << "            ^ddb_" << dtag << ":\n"
            << "              %idd_" << dtag << " = spirv.IAdd %vid0, %dd_" << dtag << " : i32\n"
            << "              %idd_ok_" << dtag << " = spirv.ULessThan %idd_" << dtag
            << ", %D : i32\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %idd_ok_" << dtag << ", ^ddg_" << dtag
            << ", ^ddx_" << dtag << "\n"
            << "              ^ddg_" << dtag << ":\n"
            << "                %isd1_" << dtag << " = spirv.INotEqual %dd_" << dtag
            << ", %c0 : i32\n"
            << "                %doff_" << dtag << " = spirv.Select %isd1_" << dtag
            << ", %HW, %c0 : i1, i32\n"
            << "                %dvoff_" << dtag << " = spirv.Select %isd1_" << dtag << ", %hwvs_"
            << dtag << ", %c0 : i1, i32\n"
            << "                %tb0_" << dtag << " = spirv.IAdd %tgt00_" << dtag << ", %doff_"
            << dtag << " : i32\n"
            << "                %dv0_" << dtag << " = spirv.IAdd %dv00_" << dtag << ", %dvoff_"
            << dtag << " : i32\n"
            << "                %dv1_" << dtag << " = spirv.IAdd %dv0_" << dtag << ", %wvs_" << dtag
            << " : i32\n";
        std::string r0w[4], r1w[4];
        for (int k = 0; k < 4; ++k) {
          const std::string ks = std::to_string(k);
          const std::string qt = dtag + "_k" + ks;
          out << "                %d0_" << qt << " = spirv.ISub %lo" << ks << "_" << dtag
              << ", %tb0_" << dtag << " : i32\n"
              << "                %e0l_" << qt << " = spirv.IEqual %d0_" << qt << ", %c" << (2 * k)
              << " : i32\n"
              << "                %e0h_" << qt << " = spirv.IEqual %d0_" << qt << ", %c"
              << (2 * k + 1) << " : i32\n"
              << "                %m0l_" << qt << " = spirv.LogicalAnd %e0l_" << qt << ", %hz" << ks
              << "_" << dtag << " : i1\n"
              << "                %m0h_" << qt << " = spirv.LogicalAnd %e0h_" << qt << ", %hz" << ks
              << "_" << dtag << " : i1\n"
              << "                %r0l_" << qt << " = spirv.Select %m0l_" << qt << ", %g" << ks
              << "_" << dtag << ", %c0 : i1, i32\n"
              << "                %r0h_" << qt << " = spirv.Select %m0h_" << qt << ", %g" << ks
              << "_" << dtag << ", %c0 : i1, i32\n"
              << "                %r0s_" << qt << " = spirv.ShiftLeftLogical %r0h_" << qt
              << ", %c16 : i32, i32\n"
              << "                %r0w_" << qt << " = spirv.BitwiseOr %r0l_" << qt << ", %r0s_"
              << qt << " : i32\n";
          r0w[k] = "%r0w_" + qt;
        }
        out << "                %ov0_" << dtag << " = spirv.CompositeConstruct " << r0w[0] << ", "
            << r0w[1] << ", " << r0w[2] << ", " << r0w[3]
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "                %dp0_" << dtag << " = spirv.AccessChain %b0_v4i[%c0, %dv0_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %dp0_" << dtag << ", %ov0_" << dtag
            << " : vector<4xi32>\n"
            << "                spirv.mlir.selection {\n"
            << "                  spirv.BranchConditional %vih1_ok, ^mb1_" << dtag << ", ^mb1e_"
            << dtag << "\n"
            << "                ^mb1_" << dtag << ":\n";
        for (int k = 0; k < 4; ++k) {
          const std::string ks = std::to_string(k);
          const std::string qt = dtag + "_k" + ks;
          out << "                  %d1_" << qt << " = spirv.ISub %d0_" << qt << ", %W : i32\n"
              << "                  %e1l_" << qt << " = spirv.IEqual %d1_" << qt << ", %c"
              << (2 * k) << " : i32\n"
              << "                  %e1h_" << qt << " = spirv.IEqual %d1_" << qt << ", %c"
              << (2 * k + 1) << " : i32\n"
              << "                  %m1l_" << qt << " = spirv.LogicalAnd %e1l_" << qt << ", %hz"
              << ks << "_" << dtag << " : i1\n"
              << "                  %m1h_" << qt << " = spirv.LogicalAnd %e1h_" << qt << ", %hz"
              << ks << "_" << dtag << " : i1\n"
              << "                  %r1l_" << qt << " = spirv.Select %m1l_" << qt << ", %g" << ks
              << "_" << dtag << ", %c0 : i1, i32\n"
              << "                  %r1h_" << qt << " = spirv.Select %m1h_" << qt << ", %g" << ks
              << "_" << dtag << ", %c0 : i1, i32\n"
              << "                  %r1s_" << qt << " = spirv.ShiftLeftLogical %r1h_" << qt
              << ", %c16 : i32, i32\n"
              << "                  %r1w_" << qt << " = spirv.BitwiseOr %r1l_" << qt << ", %r1s_"
              << qt << " : i32\n";
          r1w[k] = "%r1w_" + qt;
        }
        out << "                  %ov1_" << dtag << " = spirv.CompositeConstruct " << r1w[0] << ", "
            << r1w[1] << ", " << r1w[2] << ", " << r1w[3]
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "                  %dp1_" << dtag << " = spirv.AccessChain %b0_v4i[%c0, %dv1_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "                  spirv.Store \"StorageBuffer\" %dp1_" << dtag << ", %ov1_" << dtag
            << " : vector<4xi32>\n"
            << "                  spirv.Branch ^mb1e_" << dtag << "\n"
            << "                ^mb1e_" << dtag << ":\n"
            << "                  spirv.mlir.merge\n"
            << "                }\n"
            << "                spirv.Branch ^ddx_" << dtag << "\n"
            << "              ^ddx_" << dtag << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^ddc_" << dtag << "\n"
            << "            ^ddc_" << dtag << ":\n"
            << "              %ddn_" << dtag << " = spirv.IAdd %dd_" << dtag << ", %c1 : i32\n"
            << "              spirv.Store \"Function\" %v_dd, %ddn_" << dtag << " : i32\n"
            << "              spirv.Branch ^ddh_" << dtag << "\n"
            << "            ^dde_" << dtag << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      }
      out << "            spirv.Branch ^mbdn_" << dtag << "\n"
          << "          ^mbb_" << dtag << ":\n"
          << "            spirv.Store \"Function\" %v_dd, %c0 : i32\n"
          << "            spirv.mlir.loop control(DontUnroll) {\n"
          << "              spirv.Branch ^fbdh_" << dtag << "\n"
          << "            ^fbdh_" << dtag << ":\n"
          << "              %fdd_" << dtag << " = spirv.Load \"Function\" %v_dd : i32\n"
          << "              %fddl_" << dtag << " = spirv.ULessThan %fdd_" << dtag << ", %c2 : i32\n"
          << "              spirv.BranchConditional %fddl_" << dtag << ", ^fbdb_" << dtag
          << ", ^fbde_" << dtag << "\n"
          << "            ^fbdb_" << dtag << ":\n"
          << "              %fid_" << dtag << " = spirv.IAdd %vid0, %fdd_" << dtag << " : i32\n"
          << "              %fid_ok_" << dtag << " = spirv.ULessThan %fid_" << dtag
          << ", %D : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %fid_ok_" << dtag << ", ^fidg_" << dtag
          << ", ^fide_" << dtag << "\n"
          << "              ^fidg_" << dtag << ":\n"
          << "                spirv.Store \"Function\" %v_bk, %c0 : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^bblh_" << dtag << "\n"
          << "                ^bblh_" << dtag << ":\n"
          << "                  %bk_" << dtag << " = spirv.Load \"Function\" %v_bk : i32\n"
          << "                  %bkl_" << dtag << " = spirv.ULessThan %bk_" << dtag << ", %c" << vw
          << " : i32\n"
          << "                  spirv.BranchConditional %bkl_" << dtag << ", ^bblb_" << dtag
          << ", ^bble_" << dtag << "\n"
          << "                ^bblb_" << dtag << ":\n"
          << "                  %wk_" << dtag << " = spirv.IAdd %vw0, %bk_" << dtag << " : i32\n"
          << "                  %wok_" << dtag << " = spirv.ULessThan %wk_" << dtag
          << ", %W : i32\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %wok_" << dtag << ", ^mw_" << dtag
          << ", ^mwe_" << dtag << "\n"
          << "                  ^mw_" << dtag << ":\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %vih0_ok, ^mr0_" << dtag << ", ^mr0e_"
          << dtag << "\n"
          << "                    ^mr0_" << dtag << ":\n";
      emit_mp3_bwd_one_scalar(dtag + "_b0", is_f32, "%vip", "%vop", "%fid_" + dtag, "%vih0",
                              "%wk_" + dtag);
      out << "                      spirv.Branch ^mr0e_" << dtag << "\n"
          << "                    ^mr0e_" << dtag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %vih1_ok, ^mr1_" << dtag << ", ^mr1e_"
          << dtag << "\n"
          << "                    ^mr1_" << dtag << ":\n";
      emit_mp3_bwd_one_scalar(dtag + "_b1", is_f32, "%vip", "%vop", "%fid_" + dtag, "%vih1",
                              "%wk_" + dtag);
      out << "                      spirv.Branch ^mr1e_" << dtag << "\n"
          << "                    ^mr1e_" << dtag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.Branch ^mwe_" << dtag << "\n"
          << "                  ^mwe_" << dtag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^bblc_" << dtag << "\n"
          << "                ^bblc_" << dtag << ":\n"
          << "                  %bkn_" << dtag << " = spirv.IAdd %bk_" << dtag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_bk, %bkn_" << dtag << " : i32\n"
          << "                  spirv.Branch ^bblh_" << dtag << "\n"
          << "                ^bble_" << dtag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^fide_" << dtag << "\n"
          << "              ^fide_" << dtag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^fbdc_" << dtag << "\n"
          << "            ^fbdc_" << dtag << ":\n"
          << "              %fddn_" << dtag << " = spirv.IAdd %fdd_" << dtag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_dd, %fddn_" << dtag << " : i32\n"
          << "              spirv.Branch ^fbdh_" << dtag << "\n"
          << "            ^fbde_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^mbdn_" << dtag << "\n"
          << "          ^mbdn_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^mvdt_f32, ^mvdt_16\n"
        << "          ^mvdt_f32:\n";
    emit_mp3b_vec_dt("mvf32", true);
    out << "            spirv.Branch ^mvdt_d\n"
        << "          ^mvdt_16:\n";
    emit_mp3b_vec_dt("mv16", false);
    out << "            spirv.Branch ^mvdt_d\n"
        << "          ^mvdt_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^mbv_end\n"
        << "        ^mbv_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mp3b_done\n"
        << "      ^mp3b_leg:\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %is_w4, ^mp3b_w4, ^mp3b_sc\n"
        // Fast Path 2 (bwd bit11=0x800): W%4==0 for ANY pad_d/h/w in {0,1} & ANY oD/oH/oW!
        // Hoists (nc, id, ih, od, oh, orow) once per 4 voxels + coalesced 16B/8B store!
        << "        ^mp3b_w4:\n"
        << "          %w4q = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "          %w4q_ok = spirv.INotEqual %w4q, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %w4q_ok, ^mw4g, ^mw4e\n"
        << "          ^mw4g:\n"
        << "            %w4t = spirv.UMod %gidx, %w4q : i32\n"
        << "            %w4t0 = spirv.UDiv %gidx, %w4q : i32\n"
        << "            %w4ih = spirv.UMod %w4t0, %H : i32\n"
        << "            %w4t1 = spirv.UDiv %w4t0, %H : i32\n"
        << "            %w4id = spirv.UMod %w4t1, %D : i32\n"
        << "            %w4nc = spirv.UDiv %w4t1, %D : i32\n"
        << "            %w4iw0 = spirv.ShiftLeftLogical %w4t, %c2 : i32, i32\n"
        << "            %w4dp = spirv.IAdd %w4id, %pad_d : i32\n"
        << "            %w4hp = spirv.IAdd %w4ih, %pad_h : i32\n"
        << "            %w4od = spirv.ShiftRightLogical %w4dp, %c1 : i32, i32\n"
        << "            %w4oh = spirv.ShiftRightLogical %w4hp, %c1 : i32, i32\n"
        << "            %w4odk = spirv.ULessThan %w4od, %oD : i32\n"
        << "            %w4ohk = spirv.ULessThan %w4oh, %oH : i32\n"
        << "            %w4dhk = spirv.LogicalAnd %w4odk, %w4ohk : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %w4dhk, ^mw4_hit, ^mw4_z\n"
        << "            ^mw4_hit:\n"
        << "              %w4op = spirv.IMul %w4nc, %oDHW : i32\n"
        << "              %w4odr = spirv.IMul %w4od, %oHW : i32\n"
        << "              %w4ohr = spirv.IMul %w4oh, %oW : i32\n"
        << "              %w4or0 = spirv.IAdd %w4op, %w4odr : i32\n"
        << "              %w4or = spirv.IAdd %w4or0, %w4ohr : i32\n"
        << "              %w4dr = spirv.IMul %w4id, %HW : i32\n"
        << "              %w4hr = spirv.IMul %w4ih, %W : i32\n"
        << "              %w4dhr = spirv.IAdd %w4dr, %w4hr : i32\n"
        << "              %w4tgt0 = spirv.IAdd %w4dhr, %w4iw0 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^mw4_f32, ^mw4_16\n"
        << "              ^mw4_f32:\n";
    std::string mf4[4];
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "                %mw4_iw" << ks << " = spirv.IAdd %w4iw0, %c" << ks << " : i32\n"
          << "                %mw4_wp" << ks << " = spirv.IAdd %mw4_iw" << ks << ", %pad_w : i32\n"
          << "                %mw4_ow" << ks << " = spirv.ShiftRightLogical %mw4_wp" << ks
          << ", %c1 : i32, i32\n"
          << "                %mw4_ok" << ks << " = spirv.ULessThan %mw4_ow" << ks << ", %oW : i32\n"
          << "                spirv.Store \"Function\" %v_w4f, %z_f : f32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %mw4_ok" << ks << ", ^mw4f_g" << ks
          << ", ^mw4f_e" << ks << "\n"
          << "                ^mw4f_g" << ks << ":\n"
          << "                  %mw4_oi" << ks << " = spirv.IAdd %w4or, %mw4_ow" << ks << " : i32\n"
          << "                  %mw4_ip" << ks << " = spirv.AccessChain %b2_v2i[%c0, %mw4_oi" << ks
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  %mw4_iv" << ks << " = spirv.Load \"StorageBuffer\" %mw4_ip" << ks
          << " : vector<2xi32>\n"
          << "                  %mw4_lo" << ks << " = spirv.CompositeExtract %mw4_iv" << ks
          << "[0 : i32] : vector<2xi32>\n"
          << "                  %mw4_hi" << ks << " = spirv.CompositeExtract %mw4_iv" << ks
          << "[1 : i32] : vector<2xi32>\n"
          << "                  %mw4_tg" << ks << " = spirv.IAdd %w4tgt0, %c" << ks << " : i32\n"
          << "                  %mw4_xr" << ks << " = spirv.BitwiseXor %mw4_lo" << ks << ", %mw4_tg"
          << ks << " : i32\n"
          << "                  %mw4_or" << ks << " = spirv.BitwiseOr %mw4_xr" << ks << ", %mw4_hi"
          << ks << " : i32\n"
          << "                  %mw4_mt" << ks << " = spirv.IEqual %mw4_or" << ks << ", %c0 : i32\n"
          << "                  %mw4_gp" << ks << " = spirv.AccessChain %b1_f32[%c0, %mw4_oi" << ks
          << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "                  %mw4_gv" << ks << " = spirv.Load \"StorageBuffer\" %mw4_gp" << ks
          << " : f32\n"
          << "                  %mw4_rv" << ks << " = spirv.Select %mw4_mt" << ks << ", %mw4_gv"
          << ks << ", %z_f : i1, f32\n"
          << "                  spirv.Store \"Function\" %v_w4f, %mw4_rv" << ks << " : f32\n"
          << "                  spirv.Branch ^mw4f_e" << ks << "\n"
          << "                ^mw4f_e" << ks << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %mw4_fv" << ks << " = spirv.Load \"Function\" %v_w4f : f32\n";
      mf4[k] = "%mw4_fv" + ks;
    }
    out << "                %mw4_ovf = spirv.CompositeConstruct " << mf4[0] << ", " << mf4[1] << ", "
        << mf4[2] << ", " << mf4[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                %mw4_dpf = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %mw4_dpf, %mw4_ovf : vector<4xf32>\n"
        << "                spirv.Branch ^mw4_dt_d\n"
        << "              ^mw4_16:\n";
    std::string mh4[4];
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "                %mh4_iw" << ks << " = spirv.IAdd %w4iw0, %c" << ks << " : i32\n"
          << "                %mh4_wp" << ks << " = spirv.IAdd %mh4_iw" << ks << ", %pad_w : i32\n"
          << "                %mh4_ow" << ks << " = spirv.ShiftRightLogical %mh4_wp" << ks
          << ", %c1 : i32, i32\n"
          << "                %mh4_ok" << ks << " = spirv.ULessThan %mh4_ow" << ks << ", %oW : i32\n"
          << "                spirv.Store \"Function\" %v_w4u, %c0 : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %mh4_ok" << ks << ", ^mw4h_g" << ks
          << ", ^mw4h_e" << ks << "\n"
          << "                ^mw4h_g" << ks << ":\n"
          << "                  %mh4_oi" << ks << " = spirv.IAdd %w4or, %mh4_ow" << ks << " : i32\n"
          << "                  %mh4_ip" << ks << " = spirv.AccessChain %b2_v2i[%c0, %mh4_oi" << ks
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  %mh4_iv" << ks << " = spirv.Load \"StorageBuffer\" %mh4_ip" << ks
          << " : vector<2xi32>\n"
          << "                  %mh4_lo" << ks << " = spirv.CompositeExtract %mh4_iv" << ks
          << "[0 : i32] : vector<2xi32>\n"
          << "                  %mh4_hi" << ks << " = spirv.CompositeExtract %mh4_iv" << ks
          << "[1 : i32] : vector<2xi32>\n"
          << "                  %mh4_tg" << ks << " = spirv.IAdd %w4tgt0, %c" << ks << " : i32\n"
          << "                  %mh4_xr" << ks << " = spirv.BitwiseXor %mh4_lo" << ks << ", %mh4_tg"
          << ks << " : i32\n"
          << "                  %mh4_or" << ks << " = spirv.BitwiseOr %mh4_xr" << ks << ", %mh4_hi"
          << ks << " : i32\n"
          << "                  %mh4_mt" << ks << " = spirv.IEqual %mh4_or" << ks << ", %c0 : i32\n"
          << "                  %mh4_gp" << ks << " = spirv.AccessChain %b1_i16[%c0, %mh4_oi" << ks
          << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                  %mh4_gv" << ks << " = spirv.Load \"StorageBuffer\" %mh4_gp" << ks
          << " : i16\n"
          << "                  %mh4_gu" << ks << " = spirv.UConvert %mh4_gv" << ks
          << " : i16 to i32\n"
          << "                  %mh4_rv" << ks << " = spirv.Select %mh4_mt" << ks << ", %mh4_gu"
          << ks << ", %c0 : i1, i32\n"
          << "                  spirv.Store \"Function\" %v_w4u, %mh4_rv" << ks << " : i32\n"
          << "                  spirv.Branch ^mw4h_e" << ks << "\n"
          << "                ^mw4h_e" << ks << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %mh4_hv" << ks << " = spirv.Load \"Function\" %v_w4u : i32\n";
      mh4[k] = "%mh4_hv" + ks;
    }
    out << "                %mh4_s1 = spirv.ShiftLeftLogical " << mh4[1] << ", %c16 : i32, i32\n"
        << "                %mh4_pk0 = spirv.BitwiseOr " << mh4[0] << ", %mh4_s1 : i32\n"
        << "                %mh4_s3 = spirv.ShiftLeftLogical " << mh4[3] << ", %c16 : i32, i32\n"
        << "                %mh4_pk1 = spirv.BitwiseOr " << mh4[2] << ", %mh4_s3 : i32\n"
        << "                %mh4_ov = spirv.CompositeConstruct %mh4_pk0, %mh4_pk1 : (i32, i32) -> vector<2xi32>\n"
        << "                %mh4_dp = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %mh4_dp, %mh4_ov : vector<2xi32>\n"
        << "                spirv.Branch ^mw4_dt_d\n"
        << "              ^mw4_dt_d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^mw4_hz_d\n"
        << "            ^mw4_z:\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^mw4_zf, ^mw4_zh\n"
        << "              ^mw4_zf:\n"
        << "                %mw4_zvf = spirv.CompositeConstruct %z_f, %z_f, %z_f, %z_f : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                %mw4_zpf = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %mw4_zpf, %mw4_zvf : vector<4xf32>\n"
        << "                spirv.Branch ^mw4_zd\n"
        << "              ^mw4_zh:\n"
        << "                %mw4_zvh = spirv.CompositeConstruct %c0, %c0 : (i32, i32) -> vector<2xi32>\n"
        << "                %mw4_zph = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %mw4_zph, %mw4_zvh : vector<2xi32>\n"
        << "                spirv.Branch ^mw4_zd\n"
        << "              ^mw4_zd:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^mw4_hz_d\n"
        << "            ^mw4_hz_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^mw4e\n"
        << "          ^mw4e:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^mp3b_leg_d\n"
        << "        ^mp3b_sc:\n"
        << "          %iw = spirv.UMod %gidx, %W : i32\n"
        << "          %t0 = spirv.UDiv %gidx, %W : i32\n"
        << "          %ih = spirv.UMod %t0, %H : i32\n"
        << "          %t1 = spirv.UDiv %t0, %H : i32\n"
        << "          %id = spirv.UMod %t1, %D : i32\n"
        << "          %nc = spirv.UDiv %t1, %D : i32\n"
        << "          %ip = spirv.IMul %nc, %DHW : i32\n"
        << "          %op = spirv.IMul %nc, %oDHW : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^ldt_f32, ^ldt_16\n"
        << "          ^ldt_f32:\n";
    emit_mp3_bwd_one_scalar("lf32", true, "%ip", "%op", "%id", "%ih", "%iw");
    out << "            spirv.Branch ^ldt_d\n"
        << "          ^ldt_16:\n";
    emit_mp3_bwd_one_scalar("l16", false, "%ip", "%op", "%id", "%ih", "%iw");
    out << "            spirv.Branch ^ldt_d\n"
        << "          ^ldt_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^mp3b_leg_d\n"
        << "        ^mp3b_leg_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mp3b_done\n"
        << "      ^mp3b_done:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  }

  out << "      spirv.Branch ^end_all\n"
      << "    ^end_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, "
      << (is_bwd
              ? "@arg0_v4f, @arg0_v2i, @arg0_v4i, @arg1_f32, @arg1_i16, @arg1_v2f, @arg1_v2i, @arg2_v2i, @arg2_v4i, "
              : "@arg0_v2f, @arg0_v2i, @arg1_v2i, @arg1_v4i, @arg2_f32, @arg2_i16, @arg2_v4f, @arg2_v2i, ")
      << "@arg3, @arg4, @arg5, @arg6, @arg7, @arg8\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels 3 & 4: metaflux_general_avgpool3d_2x2x2s2_{fwd,bwd} (modes 25/26)
// =============================================================================
std::string build_b207_avgpool3d_2x2x2s2_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV2F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV4F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV4I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n";
  if (is_bwd) {
    out << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << sbV4I32 << "\n"
        << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg1_v2f bind(0, 1) {non_writable} : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << sbV2I32 << "\n";
  } else {
    out << "  spirv.GlobalVariable @arg0_v2f bind(0, 0) : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << sbV4I32 << "\n";
  }
  for (int i = 2; i < 9; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_idiv = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bk = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dd = spirv.Variable : !spirv.ptr<i32, Function>\n";
  if (!is_bwd) {
    out << "    %v_kh = spirv.Variable : !spirv.ptr<i32, Function>\n";
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %eigh_f = spirv.Constant 1.250000e-01 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n";
  if (is_bwd) {
    out << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << sbV4F32 << "\n"
        << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n"
        << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << sbV4I32 << "\n"
        << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
        << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
        << "    %b1_v2f = spirv.mlir.addressof @arg1_v2f : " << sbV2F32 << "\n"
        << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n";
  } else {
    out << "    %b0_v2f = spirv.mlir.addressof @arg0_v2f : " << sbV2F32 << "\n"
        << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n"
        << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
        << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
        << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << sbV4F32 << "\n"
        << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << sbV4I32 << "\n";
  }
  const char* const sn[7] = {"total_items", "flags", "pack_dh", "W", "pack_odh", "oW", "div_ovr"};
  for (int i = 0; i < 7; ++i) {
    out << "    %p" << (2 + i) << " = spirv.mlir.addressof @arg" << (2 + i) << " : " << sbI32
        << "\n"
        << "    %p" << (2 + i) << "_0 = spirv.AccessChain %p" << (2 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (2 + i) << "_0 : i32\n";
  }

  out << "    %D = spirv.ShiftRightLogical %pack_dh, %c16 : i32, i32\n"
      << "    %H = spirv.BitwiseAnd %pack_dh, %c_ffff : i32\n"
      << "    %oD = spirv.ShiftRightLogical %pack_odh, %c16 : i32, i32\n"
      << "    %oH = spirv.BitwiseAnd %pack_odh, %c_ffff : i32\n"
      << "    %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    %d_nz = spirv.INotEqual %D, %c0 : i32\n"
      << "    %h_nz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %w_nz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %od_nz = spirv.INotEqual %oD, %c0 : i32\n"
      << "    %oh_nz = spirv.INotEqual %oH, %c0 : i32\n"
      << "    %ow_nz = spirv.INotEqual %oW, %c0 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %d_nz, %h_nz : i1\n"
      << "    %ok1 = spirv.LogicalAnd %w_nz, %od_nz : i1\n"
      << "    %ok2 = spirv.LogicalAnd %oh_nz, %ow_nz : i1\n"
      << "    %ok3 = spirv.LogicalAnd %ok0, %ok1 : i1\n"
      << "    %ok4 = spirv.LogicalAnd %ok3, %ok2 : i1\n"
      << "    %go = spirv.LogicalAnd %in_b, %ok4 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go, ^go_all, ^end_all\n"
      << "    ^go_all:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %cip_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %cip_b = spirv.BitwiseAnd %cip_sh, %c1 : i32\n"
      << "      %count_inc_pad = spirv.INotEqual %cip_b, %c0 : i32\n"
      << "      %vec_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %vec_b = spirv.BitwiseAnd %vec_sh, %c1 : i32\n"
      << "      %is_vec = spirv.INotEqual %vec_b, %c0 : i32\n"
      << "      %pd_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %pad_d = spirv.BitwiseAnd %pd_sh, %c1 : i32\n"
      << "      %ph_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %pad_h = spirv.BitwiseAnd %ph_sh, %c1 : i32\n"
      << "      %pw_sh = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "      %pad_w = spirv.BitwiseAnd %pw_sh, %c1 : i32\n"
      << "      %pad_or0 = spirv.BitwiseOr %pad_d, %pad_h : i32\n"
      << "      %pad_or = spirv.BitwiseOr %pad_or0, %pad_w : i32\n"
      << "      %pad_zero = spirv.IEqual %pad_or, %c0 : i32\n"
      << "      %w4_sh = spirv.ShiftRightLogical %flags, %c11 : i32, i32\n"
      << "      %w4_b = spirv.BitwiseAnd %w4_sh, %c1 : i32\n"
      << "      %is_w4 = spirv.INotEqual %w4_b, %c0 : i32\n"
      << "      %Dpp = spirv.IAdd %D, %pad_d : i32\n"
      << "      %Hpp = spirv.IAdd %H, %pad_h : i32\n"
      << "      %Wpp = spirv.IAdd %W, %pad_w : i32\n"
      << "      %has_div_ovr = spirv.INotEqual %div_ovr, %c0 : i32\n"
      << "      %HW = spirv.IMul %H, %W : i32\n"
      << "      %DHW = spirv.IMul %D, %HW : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n"
      << "      %oDHW = spirv.IMul %oD, %oHW : i32\n"
      << "      spirv.Store \"Function\" %v_idiv, %z_f : f32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %has_div_ovr, ^idiv_t, ^idiv_e\n"
      << "      ^idiv_t:\n"
      << "        %idiv_f = spirv.ConvertSToF %div_ovr : i32 to f32\n"
      << "        %idiv_r = spirv.FDiv %one_f, %idiv_f : f32\n"
      << "        spirv.Store \"Function\" %v_idiv, %idiv_r : f32\n"
      << "        spirv.Branch ^idiv_e\n"
      << "      ^idiv_e:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %idiv = spirv.Load \"Function\" %v_idiv : f32\n";

  if (!is_bwd) {
    auto emit_ap3_fwd_one_scalar = [&](const std::string& pfx, int dt_mode,
                                       const std::string& ip_ssa, const std::string& od_ssa,
                                       const std::string& oh_ssa, const std::string& ow_ssa,
                                       const std::string& oidx_ssa) {
      out << "          %db0_" << pfx << " = spirv.ShiftLeftLogical " << od_ssa
          << ", %c1 : i32, i32\n"
          << "          %db_" << pfx << " = spirv.ISub %db0_" << pfx << ", %pad_d : i32\n"
          << "          %hb0_" << pfx << " = spirv.ShiftLeftLogical " << oh_ssa
          << ", %c1 : i32, i32\n"
          << "          %hb_" << pfx << " = spirv.ISub %hb0_" << pfx << ", %pad_h : i32\n"
          << "          %wb0_" << pfx << " = spirv.ShiftLeftLogical " << ow_ssa
          << ", %c1 : i32, i32\n"
          << "          %wb_" << pfx << " = spirv.ISub %wb0_" << pfx << ", %pad_w : i32\n"
          << "          %wb1_" << pfx << " = spirv.IAdd %wb_" << pfx << ", %c1 : i32\n"
          << "          %w0k_" << pfx << " = spirv.ULessThan %wb_" << pfx << ", %W : i32\n"
          << "          %w1k_" << pfx << " = spirv.ULessThan %wb1_" << pfx << ", %W : i32\n";
      b207::emit_avg3d_k2_inv1d(out, pfx + "_id", od_ssa, "%D", "%pad_d", "%Dpp",
                                "%invd_" + pfx);
      b207::emit_avg3d_k2_inv1d(out, pfx + "_ih", oh_ssa, "%H", "%pad_h", "%Hpp",
                                "%invh_" + pfx);
      b207::emit_avg3d_k2_inv1d(out, pfx + "_iw", ow_ssa, "%W", "%pad_w", "%Wpp",
                                "%invw_" + pfx);
      out << "          %inv01_" << pfx << " = spirv.FMul %invd_" << pfx << ", %invh_" << pfx
          << " : f32\n"
          << "          %inv_" << pfx << " = spirv.FMul %inv01_" << pfx << ", %invw_" << pfx
          << " : f32\n"
          << "          %sc_" << pfx << " = spirv.Select %has_div_ovr, %idiv, %inv_" << pfx
          << " : i1, f32\n"
          << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "          spirv.Store \"Function\" %v_dd, %c0 : i32\n"
          << "          spirv.mlir.loop control(DontUnroll) {\n"
          << "            spirv.Branch ^kdh_" << pfx << "\n"
          << "          ^kdh_" << pfx << ":\n"
          << "            %kd_" << pfx << " = spirv.Load \"Function\" %v_dd : i32\n"
          << "            %kdlt_" << pfx << " = spirv.ULessThan %kd_" << pfx << ", %c2 : i32\n"
          << "            spirv.BranchConditional %kdlt_" << pfx << ", ^kdb_" << pfx << ", ^kde_"
          << pfx << "\n"
          << "          ^kdb_" << pfx << ":\n"
          << "            %dc_" << pfx << " = spirv.IAdd %db_" << pfx << ", %kd_" << pfx
          << " : i32\n"
          << "            %dok_" << pfx << " = spirv.ULessThan %dc_" << pfx << ", %D : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dok_" << pfx << ", ^dgo_" << pfx << ", ^de_"
          << pfx << "\n"
          << "            ^dgo_" << pfx << ":\n"
          << "              %dhw_" << pfx << " = spirv.IMul %dc_" << pfx << ", %HW : i32\n"
          << "              %id0_" << pfx << " = spirv.IAdd " << ip_ssa << ", %dhw_" << pfx
          << " : i32\n"
          << "              spirv.Store \"Function\" %v_kh, %c0 : i32\n"
          << "              spirv.mlir.loop control(DontUnroll) {\n"
          << "                spirv.Branch ^khh_" << pfx << "\n"
          << "              ^khh_" << pfx << ":\n"
          << "                %kh_" << pfx << " = spirv.Load \"Function\" %v_kh : i32\n"
          << "                %khlt_" << pfx << " = spirv.ULessThan %kh_" << pfx << ", %c2 : i32\n"
          << "                spirv.BranchConditional %khlt_" << pfx << ", ^khb_" << pfx
          << ", ^khe_" << pfx << "\n"
          << "              ^khb_" << pfx << ":\n"
          << "                %hc_" << pfx << " = spirv.IAdd %hb_" << pfx << ", %kh_" << pfx
          << " : i32\n"
          << "                %hok_" << pfx << " = spirv.ULessThan %hc_" << pfx << ", %H : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %hok_" << pfx << ", ^hgo_" << pfx << ", ^he_"
          << pfx << "\n"
          << "                ^hgo_" << pfx << ":\n"
          << "                  %hw_" << pfx << " = spirv.IMul %hc_" << pfx << ", %W : i32\n"
          << "                  %ir_" << pfx << " = spirv.IAdd %id0_" << pfx << ", %hw_" << pfx
          << " : i32\n";
      const std::string wks[2] = {"%w0k_" + pfx, "%w1k_" + pfx};
      const std::string wcs[2] = {"%wb_" + pfx, "%wb1_" + pfx};
      for (int kw = 0; kw < 2; ++kw) {
        const std::string tp = pfx + "_w" + std::to_string(kw);
        out << "                  spirv.mlir.selection {\n"
            << "                    spirv.BranchConditional " << wks[kw] << ", ^wl_" << tp
            << ", ^we_" << tp << "\n"
            << "                  ^wl_" << tp << ":\n"
            << "                    %el_" << tp << " = spirv.IAdd %ir_" << pfx << ", " << wcs[kw]
            << " : i32\n";
        emit_compact_p2_load_sc(out, tp, dt_mode, "%b1_f32", "%b1_i16", "%el_" + tp, "%vl_" + tp);
        out << "                    %a_" << tp << " = spirv.Load \"Function\" %v_acc : f32\n"
            << "                    %an_" << tp << " = spirv.FAdd %a_" << tp << ", %vl_" << tp
            << " : f32\n"
            << "                    spirv.Store \"Function\" %v_acc, %an_" << tp << " : f32\n"
            << "                    spirv.Branch ^we_" << tp << "\n"
            << "                  ^we_" << tp << ":\n"
            << "                    spirv.mlir.merge\n"
            << "                  }\n";
      }
      out << "                  spirv.Branch ^he_" << pfx << "\n"
          << "                ^he_" << pfx << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^khc_" << pfx << "\n"
          << "              ^khc_" << pfx << ":\n"
          << "                %khn_" << pfx << " = spirv.IAdd %kh_" << pfx << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_kh, %khn_" << pfx << " : i32\n"
          << "                spirv.Branch ^khh_" << pfx << "\n"
          << "              ^khe_" << pfx << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^de_" << pfx << "\n"
          << "            ^de_" << pfx << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^kdc_" << pfx << "\n"
          << "          ^kdc_" << pfx << ":\n"
          << "            %kdn_" << pfx << " = spirv.IAdd %kd_" << pfx << ", %c1 : i32\n"
          << "            spirv.Store \"Function\" %v_dd, %kdn_" << pfx << " : i32\n"
          << "            spirv.Branch ^kdh_" << pfx << "\n"
          << "          ^kde_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %sm_" << pfx << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "          %fin_" << pfx << " = spirv.FMul %sm_" << pfx << ", %sc_" << pfx
          << " : f32\n";
      emit_compact_p2_store_sc(out, "st_" + pfx, dt_mode, oidx_ssa, "%fin_" + pfx);
    };

    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %is_vec, ^ap3f_vec, ^ap3f_leg\n"
        << "      ^ap3f_vec:\n"
        << "        %af_vsh = spirv.Select %dt_f32, %c1, %c2 : i1, i32\n"
        << "        %af_tpr = spirv.ShiftRightLogical %oW, %af_vsh : i32, i32\n"
        << "        %af_tpr_ok = spirv.INotEqual %af_tpr, %c0 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %af_tpr_ok, ^afv_go, ^afv_end\n"
        << "        ^afv_go:\n"
        << "          %af_vt = spirv.UMod %gidx, %af_tpr : i32\n"
        << "          %af_vt0 = spirv.UDiv %gidx, %af_tpr : i32\n"
        << "          %af_voh = spirv.UMod %af_vt0, %oH : i32\n"
        << "          %af_vt1 = spirv.UDiv %af_vt0, %oH : i32\n"
        << "          %af_vod = spirv.UMod %af_vt1, %oD : i32\n"
        << "          %af_vnc = spirv.UDiv %af_vt1, %oD : i32\n"
        << "          %af_vip = spirv.IMul %af_vnc, %DHW : i32\n"
        << "          %af_vow0 = spirv.ShiftLeftLogical %af_vt, %af_vsh : i32, i32\n"
        << "          %af_vw0 = spirv.ShiftLeftLogical %af_vow0, %c1 : i32, i32\n"
        << "          %af_vd0 = spirv.ShiftLeftLogical %af_vod, %c1 : i32, i32\n"
        << "          %af_vd1 = spirv.IAdd %af_vd0, %c1 : i32\n"
        << "          %af_vd1_ok = spirv.ULessThan %af_vd1, %D : i32\n"
        << "          %af_vh0 = spirv.ShiftLeftLogical %af_voh, %c1 : i32, i32\n"
        << "          %af_vh1 = spirv.IAdd %af_vh0, %c1 : i32\n"
        << "          %af_vh1_ok = spirv.ULessThan %af_vh1, %H : i32\n"
        << "          %af_dh_ok = spirv.LogicalAnd %af_vd1_ok, %af_vh1_ok : i1\n"
        << "          %af_pdh = spirv.LogicalAnd %pad_zero, %af_dh_ok : i1\n"
        << "          %af_vob = spirv.ShiftLeftLogical %gidx, %af_vsh : i32, i32\n"
        << "          %af_wm7 = spirv.BitwiseAnd %W, %c7 : i32\n"
        << "          %af_wal8 = spirv.IEqual %af_wm7, %c0 : i32\n"
        << "          %af_wm3 = spirv.BitwiseAnd %W, %c3 : i32\n"
        << "          %af_wal4 = spirv.IEqual %af_wm3, %c0 : i32\n"
        << "          %af_sc = spirv.Select %has_div_ovr, %idiv, %eigh_f : i1, f32\n";
    auto emit_ap3f_vec_dt = [&](const std::string& dtag, int dt_mode) {
      const int vw_out = (dt_mode == 0) ? 2 : 4;
      const int vw_in = 2 * vw_out;
      const int in_vsh = (dt_mode == 0) ? 2 : 3;
      const char* const al_cond = (dt_mode == 0) ? "%af_wal4" : "%af_wal8";
      out << "          %fspan_" << dtag << " = spirv.IAdd %af_vw0, %c" << vw_in << " : i32\n"
          << "          %fspok_" << dtag << " = spirv.ULessThanEqual %fspan_" << dtag
          << ", %W : i32\n"
          << "          %ff0_" << dtag << " = spirv.LogicalAnd %af_pdh, %fspok_" << dtag
          << " : i1\n"
          << "          %ffast_" << dtag << " = spirv.LogicalAnd %ff0_" << dtag << ", " << al_cond
          << " : i1\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %ffast_" << dtag << ", ^aff_" << dtag << ", ^afb_"
          << dtag << "\n"
          << "          ^aff_" << dtag << ":\n"
          << "            %d0hw_" << dtag << " = spirv.IMul %af_vd0, %HW : i32\n"
          << "            %h0w_" << dtag << " = spirv.IMul %af_vh0, %W : i32\n"
          << "            %rb0_" << dtag << " = spirv.IAdd %af_vip, %d0hw_" << dtag << " : i32\n"
          << "            %rb1_" << dtag << " = spirv.IAdd %rb0_" << dtag << ", %h0w_" << dtag
          << " : i32\n"
          << "            %r00_" << dtag << " = spirv.IAdd %rb1_" << dtag << ", %af_vw0 : i32\n"
          << "            %rv00_" << dtag << " = spirv.ShiftRightLogical %r00_" << dtag << ", %c"
          << in_vsh << " : i32, i32\n"
          << "            %wvs_" << dtag << " = spirv.ShiftRightLogical %W, %c" << in_vsh
          << " : i32, i32\n"
          << "            %hwvs_" << dtag << " = spirv.ShiftRightLogical %HW, %c" << in_vsh
          << " : i32, i32\n"
          << "            %rv01_" << dtag << " = spirv.IAdd %rv00_" << dtag << ", %wvs_" << dtag
          << " : i32\n"
          << "            %rv10_" << dtag << " = spirv.IAdd %rv00_" << dtag << ", %hwvs_" << dtag
          << " : i32\n"
          << "            %rv11_" << dtag << " = spirv.IAdd %rv10_" << dtag << ", %wvs_" << dtag
          << " : i32\n";
      if (dt_mode == 0) {
        out << "            %p00_" << dtag << " = spirv.AccessChain %b1_v4f[%c0, %rv00_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            %p01_" << dtag << " = spirv.AccessChain %b1_v4f[%c0, %rv01_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            %x00_" << dtag << " = spirv.Load \"StorageBuffer\" %p00_" << dtag
            << " : vector<4xf32>\n"
            << "            %x01_" << dtag << " = spirv.Load \"StorageBuffer\" %p01_" << dtag
            << " : vector<4xf32>\n"
            << "            %sm0_" << dtag << " = spirv.FAdd %x00_" << dtag << ", %x01_" << dtag
            << " : vector<4xf32>\n"
            << "            %p10_" << dtag << " = spirv.AccessChain %b1_v4f[%c0, %rv10_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            %p11_" << dtag << " = spirv.AccessChain %b1_v4f[%c0, %rv11_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            %x10_" << dtag << " = spirv.Load \"StorageBuffer\" %p10_" << dtag
            << " : vector<4xf32>\n"
            << "            %x11_" << dtag << " = spirv.Load \"StorageBuffer\" %p11_" << dtag
            << " : vector<4xf32>\n"
            << "            %sm1_" << dtag << " = spirv.FAdd %x10_" << dtag << ", %x11_" << dtag
            << " : vector<4xf32>\n"
            << "            %sm_" << dtag << " = spirv.FAdd %sm0_" << dtag << ", %sm1_" << dtag
            << " : vector<4xf32>\n"
            << "            %s0_" << dtag << " = spirv.CompositeExtract %sm_" << dtag
            << "[0 : i32] : vector<4xf32>\n"
            << "            %s1_" << dtag << " = spirv.CompositeExtract %sm_" << dtag
            << "[1 : i32] : vector<4xf32>\n"
            << "            %s2_" << dtag << " = spirv.CompositeExtract %sm_" << dtag
            << "[2 : i32] : vector<4xf32>\n"
            << "            %s3_" << dtag << " = spirv.CompositeExtract %sm_" << dtag
            << "[3 : i32] : vector<4xf32>\n"
            << "            %t0_" << dtag << " = spirv.FAdd %s0_" << dtag << ", %s1_" << dtag
            << " : f32\n"
            << "            %t1_" << dtag << " = spirv.FAdd %s2_" << dtag << ", %s3_" << dtag
            << " : f32\n"
            << "            %q0_" << dtag << " = spirv.FMul %t0_" << dtag << ", %af_sc : f32\n"
            << "            %q1_" << dtag << " = spirv.FMul %t1_" << dtag << ", %af_sc : f32\n"
            << "            %ov_" << dtag << " = spirv.CompositeConstruct %q0_" << dtag << ", %q1_"
            << dtag << " : (f32, f32) -> vector<2xf32>\n"
            << "            %dp_" << dtag << " = spirv.AccessChain %b0_v2f[%c0, %gidx] : "
            << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<2xf32>\n";
      } else {
        // Slice d0 then slice d1 (2x v4i loads per slice -> 4 f32 sums -> pack v2i, <= 28 VGPRs!)
        out << "            %p00_" << dtag << " = spirv.AccessChain %b1_v4i[%c0, %rv00_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %p01_" << dtag << " = spirv.AccessChain %b1_v4i[%c0, %rv01_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %x00_" << dtag << " = spirv.Load \"StorageBuffer\" %p00_" << dtag
            << " : vector<4xi32>\n"
            << "            %x01_" << dtag << " = spirv.Load \"StorageBuffer\" %p01_" << dtag
            << " : vector<4xi32>\n";
        std::string s0[4], qv[4];
        for (int w = 0; w < 4; ++w) {
          const std::string wt = dtag + "_a" + std::to_string(w);
          out << "            %u0_" << wt << " = spirv.CompositeExtract %x00_" << dtag << "[" << w
              << " : i32] : vector<4xi32>\n"
              << "            %u1_" << wt << " = spirv.CompositeExtract %x01_" << dtag << "[" << w
              << " : i32] : vector<4xi32>\n";
          b206::emit_unpack_word_16(out, wt + "0", dt_mode, "%u0_" + wt, "%a0_" + wt, "%a1_" + wt);
          b206::emit_unpack_word_16(out, wt + "1", dt_mode, "%u1_" + wt, "%b0_" + wt, "%b1_" + wt);
          out << "            %sa_" << wt << " = spirv.FAdd %a0_" << wt << ", %a1_" << wt
              << " : f32\n"
              << "            %sb_" << wt << " = spirv.FAdd %b0_" << wt << ", %b1_" << wt
              << " : f32\n"
              << "            %s0_" << wt << " = spirv.FAdd %sa_" << wt << ", %sb_" << wt
              << " : f32\n";
          s0[w] = "%s0_" + wt;
        }
        out << "            %p10_" << dtag << " = spirv.AccessChain %b1_v4i[%c0, %rv10_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %p11_" << dtag << " = spirv.AccessChain %b1_v4i[%c0, %rv11_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %x10_" << dtag << " = spirv.Load \"StorageBuffer\" %p10_" << dtag
            << " : vector<4xi32>\n"
            << "            %x11_" << dtag << " = spirv.Load \"StorageBuffer\" %p11_" << dtag
            << " : vector<4xi32>\n";
        for (int w = 0; w < 4; ++w) {
          const std::string wt = dtag + "_b" + std::to_string(w);
          out << "            %u0_" << wt << " = spirv.CompositeExtract %x10_" << dtag << "[" << w
              << " : i32] : vector<4xi32>\n"
              << "            %u1_" << wt << " = spirv.CompositeExtract %x11_" << dtag << "[" << w
              << " : i32] : vector<4xi32>\n";
          b206::emit_unpack_word_16(out, wt + "0", dt_mode, "%u0_" + wt, "%c0_" + wt, "%c1_" + wt);
          b206::emit_unpack_word_16(out, wt + "1", dt_mode, "%u1_" + wt, "%d0_" + wt, "%d1_" + wt);
          out << "            %sc_" << wt << " = spirv.FAdd %c0_" << wt << ", %c1_" << wt
              << " : f32\n"
              << "            %sd_" << wt << " = spirv.FAdd %d0_" << wt << ", %d1_" << wt
              << " : f32\n"
              << "            %s1_" << wt << " = spirv.FAdd %sc_" << wt << ", %sd_" << wt
              << " : f32\n"
              << "            %sm_" << wt << " = spirv.FAdd " << s0[w] << ", %s1_" << wt
              << " : f32\n"
              << "            %qv_" << wt << " = spirv.FMul %sm_" << wt << ", %af_sc : f32\n";
          qv[w] = "%qv_" + wt;
        }
        b206::emit_pack2_16(out, dtag + "_p0", dt_mode, qv[0], qv[1], "%pk0_" + dtag);
        b206::emit_pack2_16(out, dtag + "_p1", dt_mode, qv[2], qv[3], "%pk1_" + dtag);
        out << "            %ov_" << dtag << " = spirv.CompositeConstruct %pk0_" << dtag
            << ", %pk1_" << dtag << " : (i32, i32) -> vector<2xi32>\n"
            << "            %dp_" << dtag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
            << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<2xi32>\n";
      }
      out << "            spirv.Branch ^afdn_" << dtag << "\n"
          << "          ^afb_" << dtag << ":\n"
          << "            spirv.Store \"Function\" %v_bk, %c0 : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^ablh_" << dtag << "\n"
          << "            ^ablh_" << dtag << ":\n"
          << "              %bk_" << dtag << " = spirv.Load \"Function\" %v_bk : i32\n"
          << "              %bkl_" << dtag << " = spirv.ULessThan %bk_" << dtag << ", %c" << vw_out
          << " : i32\n"
          << "              spirv.BranchConditional %bkl_" << dtag << ", ^ablb_" << dtag
          << ", ^able_" << dtag << "\n"
          << "            ^ablb_" << dtag << ":\n"
          << "              %owk_" << dtag << " = spirv.IAdd %af_vow0, %bk_" << dtag << " : i32\n"
          << "              %oik_" << dtag << " = spirv.IAdd %af_vob, %bk_" << dtag << " : i32\n"
          << "              %owok_" << dtag << " = spirv.ULessThan %owk_" << dtag << ", %oW : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %owok_" << dtag << ", ^ak_" << dtag
          << ", ^ake_" << dtag << "\n"
          << "              ^ak_" << dtag << ":\n";
      emit_ap3_fwd_one_scalar(dtag + "_bl", dt_mode, "%af_vip", "%af_vod", "%af_voh",
                              "%owk_" + dtag, "%oik_" + dtag);
      out << "                spirv.Branch ^ake_" << dtag << "\n"
          << "              ^ake_" << dtag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^ablc_" << dtag << "\n"
          << "            ^ablc_" << dtag << ":\n"
          << "              %bkn_" << dtag << " = spirv.IAdd %bk_" << dtag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_bk, %bkn_" << dtag << " : i32\n"
          << "              spirv.Branch ^ablh_" << dtag << "\n"
          << "            ^able_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^afdn_" << dtag << "\n"
          << "          ^afdn_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^afv_f32, ^afv_16\n"
        << "          ^afv_f32:\n";
    emit_ap3f_vec_dt("afv32", 0);
    out << "            spirv.Branch ^afv_d\n"
        << "          ^afv_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^afv_bf, ^afv_f16\n"
        << "            ^afv_bf:\n";
    emit_ap3f_vec_dt("afvbf", 1);
    out << "              spirv.Branch ^afv_16d\n"
        << "            ^afv_f16:\n";
    emit_ap3f_vec_dt("afv16", 2);
    out << "              spirv.Branch ^afv_16d\n"
        << "            ^afv_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^afv_d\n"
        << "          ^afv_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^afv_end\n"
        << "        ^afv_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^ap3f_done\n"
        << "      ^ap3f_leg:\n"
        << "        %ow = spirv.UMod %gidx, %oW : i32\n"
        << "        %t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "        %oh = spirv.UMod %t0, %oH : i32\n"
        << "        %t1 = spirv.UDiv %t0, %oH : i32\n"
        << "        %od = spirv.UMod %t1, %oD : i32\n"
        << "        %nc = spirv.UDiv %t1, %oD : i32\n"
        << "        %ip = spirv.IMul %nc, %DHW : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^dt_f32, ^dt_16\n"
        << "        ^dt_f32:\n";
    emit_ap3_fwd_one_scalar("lf32", 0, "%ip", "%od", "%oh", "%ow", "%gidx");
    out << "          spirv.Branch ^dt_d\n"
        << "        ^dt_16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^dt_bf, ^dt_f16\n"
        << "          ^dt_bf:\n";
    emit_ap3_fwd_one_scalar("lbf", 1, "%ip", "%od", "%oh", "%ow", "%gidx");
    out << "            spirv.Branch ^dt_16d\n"
        << "          ^dt_f16:\n";
    emit_ap3_fwd_one_scalar("lf16", 2, "%ip", "%od", "%oh", "%ow", "%gidx");
    out << "            spirv.Branch ^dt_16d\n"
        << "          ^dt_16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^dt_d\n"
        << "        ^dt_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^ap3f_done\n"
        << "      ^ap3f_done:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  } else {
    // AvgPool3d 2x2x2 s=2 bwd: disjoint windows for ALL pad in {0, 1} -> 0 loops, 0 atomics!
    auto emit_ap3_bwd_one_scalar = [&](const std::string& pfx, int dt_mode,
                                       const std::string& ip_ssa, const std::string& op_ssa,
                                       const std::string& id_ssa, const std::string& ih_ssa,
                                       const std::string& iw_ssa) {
      out << "          %dp_" << pfx << " = spirv.IAdd " << id_ssa << ", %pad_d : i32\n"
          << "          %hp_" << pfx << " = spirv.IAdd " << ih_ssa << ", %pad_h : i32\n"
          << "          %wp_" << pfx << " = spirv.IAdd " << iw_ssa << ", %pad_w : i32\n"
          << "          %od_" << pfx << " = spirv.ShiftRightLogical %dp_" << pfx
          << ", %c1 : i32, i32\n"
          << "          %oh_" << pfx << " = spirv.ShiftRightLogical %hp_" << pfx
          << ", %c1 : i32, i32\n"
          << "          %ow_" << pfx << " = spirv.ShiftRightLogical %wp_" << pfx
          << ", %c1 : i32, i32\n"
          << "          %dr_" << pfx << " = spirv.IMul " << id_ssa << ", %HW : i32\n"
          << "          %hr_" << pfx << " = spirv.IMul " << ih_ssa << ", %W : i32\n"
          << "          %dhr_" << pfx << " = spirv.IAdd %dr_" << pfx << ", %hr_" << pfx << " : i32\n"
          << "          %di0_" << pfx << " = spirv.IAdd " << ip_ssa << ", %dhr_" << pfx << " : i32\n"
          << "          %di_" << pfx << " = spirv.IAdd %di0_" << pfx << ", " << iw_ssa << " : i32\n"
          << "          %odk_" << pfx << " = spirv.ULessThan %od_" << pfx << ", %oD : i32\n"
          << "          %ohk_" << pfx << " = spirv.ULessThan %oh_" << pfx << ", %oH : i32\n"
          << "          %owk_" << pfx << " = spirv.ULessThan %ow_" << pfx << ", %oW : i32\n"
          << "          %ok0_" << pfx << " = spirv.LogicalAnd %odk_" << pfx << ", %ohk_" << pfx
          << " : i1\n"
          << "          %ok_" << pfx << " = spirv.LogicalAnd %ok0_" << pfx << ", %owk_" << pfx
          << " : i1\n"
          << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %ok_" << pfx << ", ^hit_" << pfx << ", ^miss_"
          << pfx << "\n"
          << "          ^hit_" << pfx << ":\n"
          << "            %odr_" << pfx << " = spirv.IMul %od_" << pfx << ", %oHW : i32\n"
          << "            %ohr_" << pfx << " = spirv.IMul %oh_" << pfx << ", %oW : i32\n"
          << "            %ob0_" << pfx << " = spirv.IAdd " << op_ssa << ", %odr_" << pfx
          << " : i32\n"
          << "            %ob1_" << pfx << " = spirv.IAdd %ob0_" << pfx << ", %ohr_" << pfx
          << " : i32\n"
          << "            %oi_" << pfx << " = spirv.IAdd %ob1_" << pfx << ", %ow_" << pfx
          << " : i32\n";
      emit_compact_p2_load_sc(out, pfx, dt_mode, "%b1_f32", "%b1_i16", "%oi_" + pfx, "%go_" + pfx);
      b207::emit_avg3d_k2_inv1d(out, pfx + "_id", "%od_" + pfx, "%D", "%pad_d", "%Dpp",
                                "%invd_" + pfx);
      b207::emit_avg3d_k2_inv1d(out, pfx + "_ih", "%oh_" + pfx, "%H", "%pad_h", "%Hpp",
                                "%invh_" + pfx);
      b207::emit_avg3d_k2_inv1d(out, pfx + "_iw", "%ow_" + pfx, "%W", "%pad_w", "%Wpp",
                                "%invw_" + pfx);
      out << "            %inv01_" << pfx << " = spirv.FMul %invd_" << pfx << ", %invh_" << pfx
          << " : f32\n"
          << "            %inv_" << pfx << " = spirv.FMul %inv01_" << pfx << ", %invw_" << pfx
          << " : f32\n"
          << "            %sc_" << pfx << " = spirv.Select %has_div_ovr, %idiv, %inv_" << pfx
          << " : i1, f32\n"
          << "            %qv_" << pfx << " = spirv.FMul %go_" << pfx << ", %sc_" << pfx
          << " : f32\n"
          << "            spirv.Store \"Function\" %v_acc, %qv_" << pfx << " : f32\n"
          << "            spirv.Branch ^miss_" << pfx << "\n"
          << "          ^miss_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %fin_" << pfx << " = spirv.Load \"Function\" %v_acc : f32\n";
      emit_compact_p2_store_sc(out, "st_" + pfx, dt_mode, "%di_" + pfx, "%fin_" + pfx);
    };

    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %is_vec, ^ap3b_vec, ^ap3b_leg\n"
        << "      ^ap3b_vec:\n"
        << "        %vsh = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
        << "        %tpr = spirv.ShiftRightLogical %W, %vsh : i32, i32\n"
        << "        %tpr_ok = spirv.INotEqual %tpr, %c0 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %tpr_ok, ^abv_go, ^abv_end\n"
        << "        ^abv_go:\n"
        << "          %vt = spirv.UMod %gidx, %tpr : i32\n"
        << "          %vt0 = spirv.UDiv %gidx, %tpr : i32\n"
        << "          %voh = spirv.UMod %vt0, %oH : i32\n"
        << "          %vt1 = spirv.UDiv %vt0, %oH : i32\n"
        << "          %vod = spirv.UMod %vt1, %oD : i32\n"
        << "          %vnc = spirv.UDiv %vt1, %oD : i32\n"
        << "          %vid0 = spirv.ShiftLeftLogical %vod, %c1 : i32, i32\n"
        << "          %vid1 = spirv.IAdd %vid0, %c1 : i32\n"
        << "          %vid0_ok = spirv.ULessThan %vid0, %D : i32\n"
        << "          %vid1_ok = spirv.ULessThan %vid1, %D : i32\n"
        << "          %vih0 = spirv.ShiftLeftLogical %voh, %c1 : i32, i32\n"
        << "          %vih1 = spirv.IAdd %vih0, %c1 : i32\n"
        << "          %vih0_ok = spirv.ULessThan %vih0, %H : i32\n"
        << "          %vih1_ok = spirv.ULessThan %vih1, %H : i32\n"
        << "          %vw0 = spirv.ShiftLeftLogical %vt, %vsh : i32, i32\n"
        << "          %vqw = spirv.ISub %vsh, %c1 : i32\n"
        << "          %vow0 = spirv.ShiftLeftLogical %vt, %vqw : i32, i32\n"
        << "          %vip = spirv.IMul %vnc, %DHW : i32\n"
        << "          %vop = spirv.IMul %vnc, %oDHW : i32\n"
        << "          %vodr = spirv.IMul %vod, %oHW : i32\n"
        << "          %vohr = spirv.IMul %voh, %oW : i32\n"
        << "          %vob0 = spirv.IAdd %vop, %vodr : i32\n"
        << "          %vob = spirv.IAdd %vob0, %vohr : i32\n"
        << "          %vow2 = spirv.ShiftLeftLogical %oW, %c1 : i32, i32\n"
        << "          %vow_cov = spirv.UGreaterThanEqual %vow2, %W : i32\n"
        << "          %vow_m3 = spirv.BitwiseAnd %oW, %c3 : i32\n"
        << "          %vow_al4 = spirv.IEqual %vow_m3, %c0 : i32\n"
        << "          %vow_m1 = spirv.BitwiseAnd %oW, %c1 : i32\n"
        << "          %vow_al2 = spirv.IEqual %vow_m1, %c0 : i32\n"
        << "          %vw_m7 = spirv.BitwiseAnd %W, %c7 : i32\n"
        << "          %vw_al8 = spirv.IEqual %vw_m7, %c0 : i32\n"
        << "          %vw_m3 = spirv.BitwiseAnd %W, %c3 : i32\n"
        << "          %vw_al4 = spirv.IEqual %vw_m3, %c0 : i32\n"
        << "          %dinv = spirv.Select %vid1_ok, %half_f, %one_f : i1, f32\n"
        << "          %hinv = spirv.Select %vih1_ok, %half_f, %one_f : i1, f32\n"
        << "          %dhinv = spirv.FMul %dinv, %hinv : f32\n"
        << "          %rinv = spirv.FMul %dhinv, %half_f : f32\n"
        << "          %rsc = spirv.Select %has_div_ovr, %idiv, %rinv : i1, f32\n";
    auto emit_ap3b_vec_dt = [&](const std::string& dtag, int dt_mode) {
      const int vw = (dt_mode == 0) ? 4 : 8;
      const int vw_sh = (dt_mode == 0) ? 2 : 3;
      const char* const wal = (dt_mode == 0) ? "%vw_al4" : "%vw_al8";
      const char* const owal = (dt_mode == 0) ? "%vow_al2" : "%vow_al4";
      out << "          %bspan_" << dtag << " = spirv.IAdd %vw0, %c" << vw << " : i32\n"
          << "          %bspok_" << dtag << " = spirv.ULessThanEqual %bspan_" << dtag
          << ", %W : i32\n"
          << "          %bf0_" << dtag << " = spirv.LogicalAnd %pad_zero, %vid0_ok : i1\n"
          << "          %bf1_" << dtag << " = spirv.LogicalAnd %bf0_" << dtag << ", %vih0_ok : i1\n"
          << "          %bf2_" << dtag << " = spirv.LogicalAnd %bf1_" << dtag << ", %bspok_" << dtag
          << " : i1\n"
          << "          %bf3_" << dtag << " = spirv.LogicalAnd %bf2_" << dtag << ", " << wal
          << " : i1\n"
          << "          %bf4_" << dtag << " = spirv.LogicalAnd %bf3_" << dtag << ", " << owal
          << " : i1\n"
          << "          %bfast_" << dtag << " = spirv.LogicalAnd %bf4_" << dtag
          << ", %vow_cov : i1\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %bfast_" << dtag << ", ^abf_" << dtag << ", ^abb_"
          << dtag << "\n"
          << "          ^abf_" << dtag << ":\n"
          << "            %oe_" << dtag << " = spirv.IAdd %vob, %vow0 : i32\n"
          << "            %wvs_" << dtag << " = spirv.ShiftRightLogical %W, %c" << vw_sh
          << " : i32, i32\n"
          << "            %hwvs_" << dtag << " = spirv.ShiftRightLogical %HW, %c" << vw_sh
          << " : i32, i32\n"
          << "            %d0hw_" << dtag << " = spirv.IMul %vid0, %HW : i32\n"
          << "            %h0w_" << dtag << " = spirv.IMul %vih0, %W : i32\n"
          << "            %dh00_" << dtag << " = spirv.IAdd %d0hw_" << dtag << ", %h0w_" << dtag
          << " : i32\n"
          << "            %di0a_" << dtag << " = spirv.IAdd %vip, %dh00_" << dtag << " : i32\n"
          << "            %di00_" << dtag << " = spirv.IAdd %di0a_" << dtag << ", %vw0 : i32\n"
          << "            %dv00_" << dtag << " = spirv.ShiftRightLogical %di00_" << dtag << ", %c"
          << vw_sh << " : i32, i32\n"
          << "            %dv01_" << dtag << " = spirv.IAdd %dv00_" << dtag << ", %wvs_" << dtag
          << " : i32\n"
          << "            %dv10_" << dtag << " = spirv.IAdd %dv00_" << dtag << ", %hwvs_" << dtag
          << " : i32\n"
          << "            %dv11_" << dtag << " = spirv.IAdd %dv10_" << dtag << ", %wvs_" << dtag
          << " : i32\n";
      if (dt_mode == 0) {
        out << "            %ov2_" << dtag << " = spirv.ShiftRightLogical %oe_" << dtag
            << ", %c1 : i32, i32\n"
            << "            %gp_" << dtag << " = spirv.AccessChain %b1_v2f[%c0, %ov2_" << dtag
            << "] : " << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
            << "            %gv_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag
            << " : vector<2xf32>\n"
            << "            %g0_" << dtag << " = spirv.CompositeExtract %gv_" << dtag
            << "[0 : i32] : vector<2xf32>\n"
            << "            %g1_" << dtag << " = spirv.CompositeExtract %gv_" << dtag
            << "[1 : i32] : vector<2xf32>\n"
            << "            %q0_" << dtag << " = spirv.FMul %g0_" << dtag << ", %rsc : f32\n"
            << "            %q1_" << dtag << " = spirv.FMul %g1_" << dtag << ", %rsc : f32\n"
            << "            %ov_" << dtag << " = spirv.CompositeConstruct %q0_" << dtag << ", %q0_"
            << dtag << ", %q1_" << dtag << ", %q1_" << dtag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "            %dp00_" << dtag << " = spirv.AccessChain %b0_v4f[%c0, %dv00_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp00_" << dtag << ", %ov_" << dtag
            << " : vector<4xf32>\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %vih1_ok, ^ah01_" << dtag << ", ^ah01e_"
            << dtag << "\n"
            << "            ^ah01_" << dtag << ":\n"
            << "              %dp01_" << dtag << " = spirv.AccessChain %b0_v4f[%c0, %dv01_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "              spirv.Store \"StorageBuffer\" %dp01_" << dtag << ", %ov_" << dtag
            << " : vector<4xf32>\n"
            << "              spirv.Branch ^ah01e_" << dtag << "\n"
            << "            ^ah01e_" << dtag << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %vid1_ok, ^ad1_" << dtag << ", ^ad1e_" << dtag
            << "\n"
            << "            ^ad1_" << dtag << ":\n"
            << "              %dp10_" << dtag << " = spirv.AccessChain %b0_v4f[%c0, %dv10_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "              spirv.Store \"StorageBuffer\" %dp10_" << dtag << ", %ov_" << dtag
            << " : vector<4xf32>\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %vih1_ok, ^ah11_" << dtag << ", ^ah11e_"
            << dtag << "\n"
            << "              ^ah11_" << dtag << ":\n"
            << "                %dp11_" << dtag << " = spirv.AccessChain %b0_v4f[%c0, %dv11_"
            << dtag << "] : " << sbV4F32
            << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %dp11_" << dtag << ", %ov_" << dtag
            << " : vector<4xf32>\n"
            << "                spirv.Branch ^ah11e_" << dtag << "\n"
            << "              ^ah11e_" << dtag << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^ad1e_" << dtag << "\n"
            << "            ^ad1e_" << dtag << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      } else {
        out << "            %ov4_" << dtag << " = spirv.ShiftRightLogical %oe_" << dtag
            << ", %c2 : i32, i32\n"
            << "            %gp_" << dtag << " = spirv.AccessChain %b1_v2i[%c0, %ov4_" << dtag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            %gv_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag
            << " : vector<2xi32>\n"
            << "            %gw0_" << dtag << " = spirv.CompositeExtract %gv_" << dtag
            << "[0 : i32] : vector<2xi32>\n"
            << "            %gw1_" << dtag << " = spirv.CompositeExtract %gv_" << dtag
            << "[1 : i32] : vector<2xi32>\n";
        std::string gfs[4];
        b206::emit_unpack_word_16(out, dtag + "_u0", dt_mode, "%gw0_" + dtag, "%gf0_" + dtag,
                                  "%gf1_" + dtag);
        b206::emit_unpack_word_16(out, dtag + "_u1", dt_mode, "%gw1_" + dtag, "%gf2_" + dtag,
                                  "%gf3_" + dtag);
        gfs[0] = "%gf0_" + dtag;
        gfs[1] = "%gf1_" + dtag;
        gfs[2] = "%gf2_" + dtag;
        gfs[3] = "%gf3_" + dtag;
        std::string pks[4];
        for (int k = 0; k < 4; ++k) {
          const std::string ks = std::to_string(k);
          out << "            %qv_" << dtag << "_" << ks << " = spirv.FMul " << gfs[k]
              << ", %rsc : f32\n";
          pks[k] = "%pk_" + dtag + "_" + ks;
          b206::emit_pack2_16(out, dtag + "_pk" + ks, dt_mode, "%qv_" + dtag + "_" + ks,
                              "%qv_" + dtag + "_" + ks, pks[k]);
        }
        out << "            %ov_" << dtag << " = spirv.CompositeConstruct " << pks[0] << ", "
            << pks[1] << ", " << pks[2] << ", " << pks[3]
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "            %dp00_" << dtag << " = spirv.AccessChain %b0_v4i[%c0, %dv00_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp00_" << dtag << ", %ov_" << dtag
            << " : vector<4xi32>\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %vih1_ok, ^ah01_" << dtag << ", ^ah01e_"
            << dtag << "\n"
            << "            ^ah01_" << dtag << ":\n"
            << "              %dp01_" << dtag << " = spirv.AccessChain %b0_v4i[%c0, %dv01_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "              spirv.Store \"StorageBuffer\" %dp01_" << dtag << ", %ov_" << dtag
            << " : vector<4xi32>\n"
            << "              spirv.Branch ^ah01e_" << dtag << "\n"
            << "            ^ah01e_" << dtag << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %vid1_ok, ^ad1_" << dtag << ", ^ad1e_" << dtag
            << "\n"
            << "            ^ad1_" << dtag << ":\n"
            << "              %dp10_" << dtag << " = spirv.AccessChain %b0_v4i[%c0, %dv10_" << dtag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "              spirv.Store \"StorageBuffer\" %dp10_" << dtag << ", %ov_" << dtag
            << " : vector<4xi32>\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %vih1_ok, ^ah11_" << dtag << ", ^ah11e_"
            << dtag << "\n"
            << "              ^ah11_" << dtag << ":\n"
            << "                %dp11_" << dtag << " = spirv.AccessChain %b0_v4i[%c0, %dv11_"
            << dtag << "] : " << sbV4I32
            << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %dp11_" << dtag << ", %ov_" << dtag
            << " : vector<4xi32>\n"
            << "                spirv.Branch ^ah11e_" << dtag << "\n"
            << "              ^ah11e_" << dtag << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^ad1e_" << dtag << "\n"
            << "            ^ad1e_" << dtag << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      }
      out << "            spirv.Branch ^abdn_" << dtag << "\n"
          << "          ^abb_" << dtag << ":\n"
          << "            spirv.Store \"Function\" %v_dd, %c0 : i32\n"
          << "            spirv.mlir.loop control(DontUnroll) {\n"
          << "              spirv.Branch ^fbdh_" << dtag << "\n"
          << "            ^fbdh_" << dtag << ":\n"
          << "              %fdd_" << dtag << " = spirv.Load \"Function\" %v_dd : i32\n"
          << "              %fddl_" << dtag << " = spirv.ULessThan %fdd_" << dtag << ", %c2 : i32\n"
          << "              spirv.BranchConditional %fddl_" << dtag << ", ^fbdb_" << dtag
          << ", ^fbde_" << dtag << "\n"
          << "            ^fbdb_" << dtag << ":\n"
          << "              %fid_" << dtag << " = spirv.IAdd %vid0, %fdd_" << dtag << " : i32\n"
          << "              %fid_ok_" << dtag << " = spirv.ULessThan %fid_" << dtag
          << ", %D : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %fid_ok_" << dtag << ", ^fidg_" << dtag
          << ", ^fide_" << dtag << "\n"
          << "              ^fidg_" << dtag << ":\n"
          << "                spirv.Store \"Function\" %v_bk, %c0 : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^bblh_" << dtag << "\n"
          << "                ^bblh_" << dtag << ":\n"
          << "                  %bk_" << dtag << " = spirv.Load \"Function\" %v_bk : i32\n"
          << "                  %bkl_" << dtag << " = spirv.ULessThan %bk_" << dtag << ", %c" << vw
          << " : i32\n"
          << "                  spirv.BranchConditional %bkl_" << dtag << ", ^bblb_" << dtag
          << ", ^bble_" << dtag << "\n"
          << "                ^bblb_" << dtag << ":\n"
          << "                  %wk_" << dtag << " = spirv.IAdd %vw0, %bk_" << dtag << " : i32\n"
          << "                  %wok_" << dtag << " = spirv.ULessThan %wk_" << dtag
          << ", %W : i32\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %wok_" << dtag << ", ^aw_" << dtag
          << ", ^awe_" << dtag << "\n"
          << "                  ^aw_" << dtag << ":\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %vih0_ok, ^ar0_" << dtag << ", ^ar0e_"
          << dtag << "\n"
          << "                    ^ar0_" << dtag << ":\n";
      emit_ap3_bwd_one_scalar(dtag + "_b0", dt_mode, "%vip", "%vop", "%fid_" + dtag, "%vih0",
                              "%wk_" + dtag);
      out << "                      spirv.Branch ^ar0e_" << dtag << "\n"
          << "                    ^ar0e_" << dtag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %vih1_ok, ^ar1_" << dtag << ", ^ar1e_"
          << dtag << "\n"
          << "                    ^ar1_" << dtag << ":\n";
      emit_ap3_bwd_one_scalar(dtag + "_b1", dt_mode, "%vip", "%vop", "%fid_" + dtag, "%vih1",
                              "%wk_" + dtag);
      out << "                      spirv.Branch ^ar1e_" << dtag << "\n"
          << "                    ^ar1e_" << dtag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.Branch ^awe_" << dtag << "\n"
          << "                  ^awe_" << dtag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^bblc_" << dtag << "\n"
          << "                ^bblc_" << dtag << ":\n"
          << "                  %bkn_" << dtag << " = spirv.IAdd %bk_" << dtag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_bk, %bkn_" << dtag << " : i32\n"
          << "                  spirv.Branch ^bblh_" << dtag << "\n"
          << "                ^bble_" << dtag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^fide_" << dtag << "\n"
          << "              ^fide_" << dtag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^fbdc_" << dtag << "\n"
          << "            ^fbdc_" << dtag << ":\n"
          << "              %fddn_" << dtag << " = spirv.IAdd %fdd_" << dtag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_dd, %fddn_" << dtag << " : i32\n"
          << "              spirv.Branch ^fbdh_" << dtag << "\n"
          << "            ^fbde_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^abdn_" << dtag << "\n"
          << "          ^abdn_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^abv_f32, ^abv_16\n"
        << "          ^abv_f32:\n";
    emit_ap3b_vec_dt("abv32", 0);
    out << "            spirv.Branch ^abv_d\n"
        << "          ^abv_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^abv_bf, ^abv_f16\n"
        << "            ^abv_bf:\n";
    emit_ap3b_vec_dt("abvbf", 1);
    out << "              spirv.Branch ^abv_16d\n"
        << "            ^abv_f16:\n";
    emit_ap3b_vec_dt("abv16", 2);
    out << "              spirv.Branch ^abv_16d\n"
        << "            ^abv_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^abv_d\n"
        << "          ^abv_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^abv_end\n"
        << "        ^abv_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^ap3b_done\n"
        << "      ^ap3b_leg:\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %is_w4, ^ap3b_w4, ^ap3b_sc\n"
        // Fast Path 2 (bwd bit11=0x800): W%4==0 for ANY pad_d/h/w in {0,1}, cip, div_ovr & oD/oH/oW!
        << "        ^ap3b_w4:\n"
        << "          %w4q = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "          %w4q_ok = spirv.INotEqual %w4q, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %w4q_ok, ^aw4g, ^aw4e\n"
        << "          ^aw4g:\n"
        << "            %w4t = spirv.UMod %gidx, %w4q : i32\n"
        << "            %w4t0 = spirv.UDiv %gidx, %w4q : i32\n"
        << "            %w4ih = spirv.UMod %w4t0, %H : i32\n"
        << "            %w4t1 = spirv.UDiv %w4t0, %H : i32\n"
        << "            %w4id = spirv.UMod %w4t1, %D : i32\n"
        << "            %w4nc = spirv.UDiv %w4t1, %D : i32\n"
        << "            %w4iw0 = spirv.ShiftLeftLogical %w4t, %c2 : i32, i32\n"
        << "            %w4dp = spirv.IAdd %w4id, %pad_d : i32\n"
        << "            %w4hp = spirv.IAdd %w4ih, %pad_h : i32\n"
        << "            %w4od = spirv.ShiftRightLogical %w4dp, %c1 : i32, i32\n"
        << "            %w4oh = spirv.ShiftRightLogical %w4hp, %c1 : i32, i32\n"
        << "            %w4odk = spirv.ULessThan %w4od, %oD : i32\n"
        << "            %w4ohk = spirv.ULessThan %w4oh, %oH : i32\n"
        << "            %w4dhk = spirv.LogicalAnd %w4odk, %w4ohk : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %w4dhk, ^aw4_hit, ^aw4_z\n"
        << "            ^aw4_hit:\n"
        << "              %w4op = spirv.IMul %w4nc, %oDHW : i32\n"
        << "              %w4odr = spirv.IMul %w4od, %oHW : i32\n"
        << "              %w4ohr = spirv.IMul %w4oh, %oW : i32\n"
        << "              %w4or0 = spirv.IAdd %w4op, %w4odr : i32\n"
        << "              %w4or = spirv.IAdd %w4or0, %w4ohr : i32\n";
    b207::emit_avg3d_k2_inv1d(out, "aw4id", "%w4od", "%D", "%pad_d", "%Dpp", "%aw4_invd");
    b207::emit_avg3d_k2_inv1d(out, "aw4ih", "%w4oh", "%H", "%pad_h", "%Hpp", "%aw4_invh");
    out << "              %aw4_invdh = spirv.FMul %aw4_invd, %aw4_invh : f32\n";
    auto emit_ap3_w4_dt = [&](const std::string& dtag, int dm) {
      std::string qv[4];
      for (int k = 0; k < 4; ++k) {
        const std::string kt = dtag + "_k" + std::to_string(k);
        out << "                %iw_" << kt << " = spirv.IAdd %w4iw0, %c" << k << " : i32\n"
            << "                %wp_" << kt << " = spirv.IAdd %iw_" << kt << ", %pad_w : i32\n"
            << "                %ow_" << kt << " = spirv.ShiftRightLogical %wp_" << kt
            << ", %c1 : i32, i32\n"
            << "                %ok_" << kt << " = spirv.ULessThan %ow_" << kt << ", %oW : i32\n"
            << "                spirv.Store \"Function\" %v_acc, %z_f : f32\n"
            << "                spirv.mlir.selection {\n"
            << "                  spirv.BranchConditional %ok_" << kt << ", ^aw4k_" << kt
            << ", ^aw4ke_" << kt << "\n"
            << "                ^aw4k_" << kt << ":\n"
            << "                  %oi_" << kt << " = spirv.IAdd %w4or, %ow_" << kt << " : i32\n";
        emit_compact_p2_load_sc(out, kt, dm, "%b1_f32", "%b1_i16", "%oi_" + kt, "%go_" + kt);
        b207::emit_avg3d_k2_inv1d(out, kt + "_iw", "%ow_" + kt, "%W", "%pad_w", "%Wpp",
                                  "%invw_" + kt);
        out << "                  %inv_" << kt << " = spirv.FMul %aw4_invdh, %invw_" << kt
            << " : f32\n"
            << "                  %sc_" << kt << " = spirv.Select %has_div_ovr, %idiv, %inv_" << kt
            << " : i1, f32\n"
            << "                  %q_" << kt << " = spirv.FMul %go_" << kt << ", %sc_" << kt
            << " : f32\n"
            << "                  spirv.Store \"Function\" %v_acc, %q_" << kt << " : f32\n"
            << "                  spirv.Branch ^aw4ke_" << kt << "\n"
            << "                ^aw4ke_" << kt << ":\n"
            << "                  spirv.mlir.merge\n"
            << "                }\n"
            << "                %fv_" << kt << " = spirv.Load \"Function\" %v_acc : f32\n";
        qv[k] = "%fv_" + kt;
      }
      if (dm == 0) {
        out << "                %ov_" << dtag << " = spirv.CompositeConstruct " << qv[0] << ", "
            << qv[1] << ", " << qv[2] << ", " << qv[3]
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                %dp_" << dtag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : "
            << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<4xf32>\n";
      } else {
        b206::emit_pack2_16(out, dtag + "_p0", dm, qv[0], qv[1], "%pk0_" + dtag);
        b206::emit_pack2_16(out, dtag + "_p1", dm, qv[2], qv[3], "%pk1_" + dtag);
        out << "                %ov_" << dtag << " = spirv.CompositeConstruct %pk0_" << dtag
            << ", %pk1_" << dtag << " : (i32, i32) -> vector<2xi32>\n"
            << "                %dp_" << dtag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
            << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<2xi32>\n";
      }
    };
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^aw4_f32, ^aw4_16\n"
        << "              ^aw4_f32:\n";
    emit_ap3_w4_dt("aw4f32", 0);
    out << "                spirv.Branch ^aw4_dt_d\n"
        << "              ^aw4_16:\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_bf, ^aw4_bf, ^aw4_f16\n"
        << "                ^aw4_bf:\n";
    emit_ap3_w4_dt("aw4bf", 1);
    out << "                  spirv.Branch ^aw4_16d\n"
        << "                ^aw4_f16:\n";
    emit_ap3_w4_dt("aw4f16", 2);
    out << "                  spirv.Branch ^aw4_16d\n"
        << "                ^aw4_16d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^aw4_dt_d\n"
        << "              ^aw4_dt_d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^aw4_hz_d\n"
        << "            ^aw4_z:\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^aw4_zf, ^aw4_zh\n"
        << "              ^aw4_zf:\n"
        << "                %aw4_zvf = spirv.CompositeConstruct %z_f, %z_f, %z_f, %z_f : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                %aw4_zpf = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %aw4_zpf, %aw4_zvf : vector<4xf32>\n"
        << "                spirv.Branch ^aw4_zd\n"
        << "              ^aw4_zh:\n"
        << "                %aw4_zvh = spirv.CompositeConstruct %c0, %c0 : (i32, i32) -> vector<2xi32>\n"
        << "                %aw4_zph = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %aw4_zph, %aw4_zvh : vector<2xi32>\n"
        << "                spirv.Branch ^aw4_zd\n"
        << "              ^aw4_zd:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^aw4_hz_d\n"
        << "            ^aw4_hz_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^aw4e\n"
        << "          ^aw4e:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^ap3b_leg_d\n"
        << "        ^ap3b_sc:\n"
        << "          %iw = spirv.UMod %gidx, %W : i32\n"
        << "          %t0 = spirv.UDiv %gidx, %W : i32\n"
        << "          %ih = spirv.UMod %t0, %H : i32\n"
        << "          %t1 = spirv.UDiv %t0, %H : i32\n"
        << "          %id = spirv.UMod %t1, %D : i32\n"
        << "          %nc = spirv.UDiv %t1, %D : i32\n"
        << "          %ip = spirv.IMul %nc, %DHW : i32\n"
        << "          %op = spirv.IMul %nc, %oDHW : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^ldt_f32, ^ldt_16\n"
        << "          ^ldt_f32:\n";
    emit_ap3_bwd_one_scalar("lf32", 0, "%ip", "%op", "%id", "%ih", "%iw");
    out << "            spirv.Branch ^ldt_d\n"
        << "          ^ldt_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^ldt_bf, ^ldt_f16\n"
        << "            ^ldt_bf:\n";
    emit_ap3_bwd_one_scalar("lbf", 1, "%ip", "%op", "%id", "%ih", "%iw");
    out << "              spirv.Branch ^ldt_16d\n"
        << "            ^ldt_f16:\n";
    emit_ap3_bwd_one_scalar("lf16", 2, "%ip", "%op", "%id", "%ih", "%iw");
    out << "              spirv.Branch ^ldt_16d\n"
        << "            ^ldt_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ldt_d\n"
        << "          ^ldt_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^ap3b_leg_d\n"
        << "        ^ap3b_leg_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^ap3b_done\n"
        << "      ^ap3b_done:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  }

  out << "      spirv.Branch ^end_all\n"
      << "    ^end_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, "
      << (is_bwd ? "@arg0_v4f, @arg0_v2i, @arg0_v4i, @arg1_f32, @arg1_i16, @arg1_v2f, @arg1_v2i, "
                 : "@arg0_v2f, @arg0_v2i, @arg1_f32, @arg1_i16, @arg1_v4f, @arg1_v4i, ")
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7, @arg8\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels 5 & 6: metaflux_general_upsample_nearest3d_{fwd,bwd} (modes 27/28)
// =============================================================================
std::string build_b207_upsample_nearest3d_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV4F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV4I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n";
  if (!is_bwd) {
    out << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << sbV4I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_" << (is_bwd ? "v4i" : "v2i")
      << " bind(0, 1) {non_writable} : " << (is_bwd ? sbV4I32 : sbV2I32) << "\n";
  for (int i = 2; i < 11; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  if (is_bwd) {
    out << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_rng = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_bk = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_r0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_r1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_r2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_r3 = spirv.Variable : !spirv.ptr<f32, Function>\n";
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %ntwo_f = spirv.Constant -2.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << sbV4F32 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n";
  if (!is_bwd) {
    out << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << sbV4I32 << "\n";
  }
  out << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << sbV4F32 << "\n"
      << "    %b1_" << (is_bwd ? "v4i" : "v2i") << " = spirv.mlir.addressof @arg1_"
      << (is_bwd ? "v4i" : "v2i") << " : " << (is_bwd ? sbV4I32 : sbV2I32) << "\n";
  const char* const sn[9] = {
      "total_items", "flags", "pack_dh", "W", "pack_odh", "oW", "sc_db", "sc_hb", "sc_wb"};
  for (int i = 0; i < 9; ++i) {
    out << "    %p" << (2 + i) << " = spirv.mlir.addressof @arg" << (2 + i) << " : " << sbI32
        << "\n"
        << "    %p" << (2 + i) << "_0 = spirv.AccessChain %p" << (2 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (2 + i) << "_0 : i32\n";
  }

  out << "    %D = spirv.ShiftRightLogical %pack_dh, %c16 : i32, i32\n"
      << "    %H = spirv.BitwiseAnd %pack_dh, %c_ffff : i32\n"
      << "    %oD = spirv.ShiftRightLogical %pack_odh, %c16 : i32, i32\n"
      << "    %oH = spirv.BitwiseAnd %pack_odh, %c_ffff : i32\n"
      << "    %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    %d_nz = spirv.INotEqual %D, %c0 : i32\n"
      << "    %h_nz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %w_nz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %od_nz = spirv.INotEqual %oD, %c0 : i32\n"
      << "    %oh_nz = spirv.INotEqual %oH, %c0 : i32\n"
      << "    %ow_nz = spirv.INotEqual %oW, %c0 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %d_nz, %h_nz : i1\n"
      << "    %ok1 = spirv.LogicalAnd %w_nz, %od_nz : i1\n"
      << "    %ok2 = spirv.LogicalAnd %oh_nz, %ow_nz : i1\n"
      << "    %ok3 = spirv.LogicalAnd %ok0, %ok1 : i1\n"
      << "    %ok4 = spirv.LogicalAnd %ok3, %ok2 : i1\n"
      << "    %go = spirv.LogicalAnd %in_b, %ok4 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go, ^go_all, ^end_all\n"
      << "    ^go_all:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %vec_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %vec_b = spirv.BitwiseAnd %vec_sh, %c1 : i32\n"
      << "      %is_vec = spirv.INotEqual %vec_b, %c0 : i32\n"
      << "      %v4o_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %v4o_b = spirv.BitwiseAnd %v4o_sh, %c1 : i32\n"
      << "      %is_v4o = spirv.INotEqual %v4o_b, %c0 : i32\n"
      << "      %nne_sh = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "      %nne_b = spirv.BitwiseAnd %nne_sh, %c1 : i32\n"
      << "      %is_nn_exact = spirv.INotEqual %nne_b, %c0 : i32\n"
      << "      %HW = spirv.IMul %H, %W : i32\n"
      << "      %DHW = spirv.IMul %D, %HW : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n"
      << "      %oDHW = spirv.IMul %oD, %oHW : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_vec, ^vec2x, ^nonvec\n"
      // =====================================================================
      // Fast Path 1: Exact 2x (oD==2D, oH==2H, oW==2W, W%4==0, scales==0)
      // Works identically for BOTH 'nearest' and 'nearest-exact'!
      // =====================================================================
      << "      ^vec2x:\n"
      << "        %wq = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
      << "        %wq_ok = spirv.INotEqual %wq, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %wq_ok, ^v_go, ^v_end\n"
      << "        ^v_go:\n"
      << "          %vt = spirv.UMod %gidx, %wq : i32\n"
      << "          %vt0 = spirv.UDiv %gidx, %wq : i32\n"
      << "          %vih = spirv.UMod %vt0, %H : i32\n"
      << "          %vt1 = spirv.UDiv %vt0, %H : i32\n"
      << "          %vid = spirv.UMod %vt1, %D : i32\n"
      << "          %vnc = spirv.UDiv %vt1, %D : i32\n"
      << "          %vod0 = spirv.ShiftLeftLogical %vid, %c1 : i32, i32\n"
      << "          %voh0 = spirv.ShiftLeftLogical %vih, %c1 : i32, i32\n"
      << "          %vo_d0 = spirv.IMul %vnc, %oD : i32\n"
      << "          %vo_d1 = spirv.IAdd %vo_d0, %vod0 : i32\n"
      << "          %vo_h0 = spirv.IMul %vo_d1, %oH : i32\n"
      << "          %vo_h1 = spirv.IAdd %vo_h0, %voh0 : i32\n"
      << "          %vo_r0 = spirv.IMul %vo_h1, %wq : i32\n"
      << "          %vo00 = spirv.IAdd %vo_r0, %vt : i32\n"
      << "          %vo_ps = spirv.IMul %oH, %wq : i32\n"
      << "          %vo01 = spirv.IAdd %vo00, %wq : i32\n"
      << "          %vo10 = spirv.IAdd %vo00, %vo_ps : i32\n"
      << "          %vo11 = spirv.IAdd %vo10, %wq : i32\n";

  if (!is_bwd) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^vf_f32, ^vf_16\n"
        << "          ^vf_f32:\n"
        << "            %vp = spirv.AccessChain %b1_v4f[%c0, %gidx] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "            %vx = spirv.Load \"StorageBuffer\" %vp : vector<4xf32>\n"
        << "            %x0 = spirv.CompositeExtract %vx[0 : i32] : vector<4xf32>\n"
        << "            %x1 = spirv.CompositeExtract %vx[1 : i32] : vector<4xf32>\n"
        << "            %x2 = spirv.CompositeExtract %vx[2 : i32] : vector<4xf32>\n"
        << "            %x3 = spirv.CompositeExtract %vx[3 : i32] : vector<4xf32>\n"
        << "            %d0 = spirv.CompositeConstruct %x0, %x0, %x1, %x1 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            %d1 = spirv.CompositeConstruct %x2, %x2, %x3, %x3 : (f32, f32, f32, f32) -> vector<4xf32>\n";
    const char* const vos[4] = {"%vo00", "%vo01", "%vo10", "%vo11"};
    for (int r = 0; r < 4; ++r) {
      const std::string rs = std::to_string(r);
      out << "            %ra_" << rs << " = spirv.ShiftLeftLogical " << vos[r]
          << ", %c1 : i32, i32\n"
          << "            %rb_" << rs << " = spirv.IAdd %ra_" << rs << ", %c1 : i32\n"
          << "            %pa_" << rs << " = spirv.AccessChain %b0_v4f[%c0, %ra_" << rs << "] : "
          << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            %pb_" << rs << " = spirv.AccessChain %b0_v4f[%c0, %rb_" << rs << "] : "
          << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %pa_" << rs << ", %d0 : vector<4xf32>\n"
          << "            spirv.Store \"StorageBuffer\" %pb_" << rs << ", %d1 : vector<4xf32>\n";
    }
    out << "            spirv.Branch ^vf_d\n"
        << "          ^vf_16:\n"
        // Pure raw 16-bit bit-duplication: identical for bf16 & f16, 0 float ops!
        << "            %vph = spirv.AccessChain %b1_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %vxh = spirv.Load \"StorageBuffer\" %vph : vector<2xi32>\n"
        << "            %w0 = spirv.CompositeExtract %vxh[0 : i32] : vector<2xi32>\n"
        << "            %w1 = spirv.CompositeExtract %vxh[1 : i32] : vector<2xi32>\n"
        << "            %l0 = spirv.BitwiseAnd %w0, %c_ffff : i32\n"
        << "            %l0s = spirv.ShiftLeftLogical %l0, %c16 : i32, i32\n"
        << "            %q0 = spirv.BitwiseOr %l0, %l0s : i32\n"
        << "            %h0 = spirv.ShiftRightLogical %w0, %c16 : i32, i32\n"
        << "            %h0s = spirv.ShiftLeftLogical %h0, %c16 : i32, i32\n"
        << "            %q1 = spirv.BitwiseOr %h0, %h0s : i32\n"
        << "            %l1 = spirv.BitwiseAnd %w1, %c_ffff : i32\n"
        << "            %l1s = spirv.ShiftLeftLogical %l1, %c16 : i32, i32\n"
        << "            %q2 = spirv.BitwiseOr %l1, %l1s : i32\n"
        << "            %h1 = spirv.ShiftRightLogical %w1, %c16 : i32, i32\n"
        << "            %h1s = spirv.ShiftLeftLogical %h1, %c16 : i32, i32\n"
        << "            %q3 = spirv.BitwiseOr %h1, %h1s : i32\n"
        << "            %ov = spirv.CompositeConstruct %q0, %q1, %q2, %q3 : (i32, i32, i32, i32) -> vector<4xi32>\n";
    for (int r = 0; r < 4; ++r) {
      const std::string rs = std::to_string(r);
      out << "            %ph_" << rs << " = spirv.AccessChain %b0_v4i[%c0, " << vos[r]
          << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %ph_" << rs << ", %ov : vector<4xi32>\n";
    }
    out << "            spirv.Branch ^vf_d\n"
        << "          ^vf_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  } else {
    // 2x bwd: sum 2x2x8 brick -> 4 inputs, row-by-row accumulation to keep VGPR <= 28!
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^vb_f32, ^vb_16\n"
        << "          ^vb_f32:\n";
    const char* const vos[4] = {"%vo00", "%vo01", "%vo10", "%vo11"};
    std::string sa_cur, sb_cur;
    for (int r = 0; r < 4; ++r) {
      const std::string rs = std::to_string(r);
      out << "            %ra_" << rs << " = spirv.ShiftLeftLogical " << vos[r]
          << ", %c1 : i32, i32\n"
          << "            %rb_" << rs << " = spirv.IAdd %ra_" << rs << ", %c1 : i32\n"
          << "            %pa_" << rs << " = spirv.AccessChain %b1_v4f[%c0, %ra_" << rs << "] : "
          << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            %pb_" << rs << " = spirv.AccessChain %b1_v4f[%c0, %rb_" << rs << "] : "
          << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            %la_" << rs << " = spirv.Load \"StorageBuffer\" %pa_" << rs
          << " : vector<4xf32>\n"
          << "            %lb_" << rs << " = spirv.Load \"StorageBuffer\" %pb_" << rs
          << " : vector<4xf32>\n";
      if (r == 0) {
        sa_cur = "%la_0";
        sb_cur = "%lb_0";
      } else {
        out << "            %sa_" << rs << " = spirv.FAdd " << sa_cur << ", %la_" << rs
            << " : vector<4xf32>\n"
            << "            %sb_" << rs << " = spirv.FAdd " << sb_cur << ", %lb_" << rs
            << " : vector<4xf32>\n";
        sa_cur = "%sa_" + rs;
        sb_cur = "%sb_" + rs;
      }
    }
    out << "            %sa0 = spirv.CompositeExtract " << sa_cur << "[0 : i32] : vector<4xf32>\n"
        << "            %sa1 = spirv.CompositeExtract " << sa_cur << "[1 : i32] : vector<4xf32>\n"
        << "            %sa2 = spirv.CompositeExtract " << sa_cur << "[2 : i32] : vector<4xf32>\n"
        << "            %sa3 = spirv.CompositeExtract " << sa_cur << "[3 : i32] : vector<4xf32>\n"
        << "            %sb0 = spirv.CompositeExtract " << sb_cur << "[0 : i32] : vector<4xf32>\n"
        << "            %sb1 = spirv.CompositeExtract " << sb_cur << "[1 : i32] : vector<4xf32>\n"
        << "            %sb2 = spirv.CompositeExtract " << sb_cur << "[2 : i32] : vector<4xf32>\n"
        << "            %sb3 = spirv.CompositeExtract " << sb_cur << "[3 : i32] : vector<4xf32>\n"
        << "            %o0 = spirv.FAdd %sa0, %sa1 : f32\n"
        << "            %o1 = spirv.FAdd %sa2, %sa3 : f32\n"
        << "            %o2 = spirv.FAdd %sb0, %sb1 : f32\n"
        << "            %o3 = spirv.FAdd %sb2, %sb3 : f32\n"
        << "            %ov = spirv.CompositeConstruct %o0, %o1, %o2, %o3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            %dp = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %dp, %ov : vector<4xf32>\n"
        << "            spirv.Branch ^vb_d\n"
        << "          ^vb_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^vb_bf, ^vb_f16\n";
    for (int dm = 1; dm <= 2; ++dm) {
      const std::string tag = (dm == 1) ? "n3bbf" : "n3b16";
      out << "            ^" << (dm == 1 ? "vb_bf" : "vb_f16") << ":\n";
      std::string acc[4];
      for (int r = 0; r < 4; ++r) {
        const std::string rt = tag + "_r" + std::to_string(r);
        out << "              %p_" << rt << " = spirv.AccessChain %b1_v4i[%c0, " << vos[r]
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "              %x_" << rt << " = spirv.Load \"StorageBuffer\" %p_" << rt
            << " : vector<4xi32>\n";
        for (int w = 0; w < 4; ++w) {
          const std::string wt = rt + "_w" + std::to_string(w);
          out << "              %u_" << wt << " = spirv.CompositeExtract %x_" << rt << "[" << w
              << " : i32] : vector<4xi32>\n";
          b206::emit_unpack_word_16(out, wt, dm, "%u_" + wt, "%a0_" + wt, "%a1_" + wt);
          out << "              %ps_" << wt << " = spirv.FAdd %a0_" << wt << ", %a1_" << wt
              << " : f32\n";
          if (r == 0) {
            acc[w] = "%ps_" + wt;
          } else {
            out << "              %ac_" << wt << " = spirv.FAdd " << acc[w] << ", %ps_" << wt
                << " : f32\n";
            acc[w] = "%ac_" + wt;
          }
        }
      }
      b206::emit_pack2_16(out, tag + "_p0", dm, acc[0], acc[1], "%pk0_" + tag);
      b206::emit_pack2_16(out, tag + "_p1", dm, acc[2], acc[3], "%pk1_" + tag);
      out << "              %ov_" << tag << " = spirv.CompositeConstruct %pk0_" << tag << ", %pk1_"
          << tag << " : (i32, i32) -> vector<2xi32>\n"
          << "              %dp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
          << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %dp_" << tag << ", %ov_" << tag
          << " : vector<2xi32>\n"
          << "              spirv.Branch ^vb_16d\n";
    }
    out << "            ^vb_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^vb_d\n"
        << "          ^vb_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  }

  out << "          spirv.Branch ^v_end\n"
      << "        ^v_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mode_done\n"
      // =====================================================================
      // Non-2x paths: exact scales + bit8=0x100 v4o fwd + general fwd/bwd
      // =====================================================================
      << "      ^nonvec:\n"
      << "        %Df = spirv.ConvertUToF %D : i32 to f32\n"
      << "        %Hf = spirv.ConvertUToF %H : i32 to f32\n"
      << "        %Wf = spirv.ConvertUToF %W : i32 to f32\n"
      << "        %oDf = spirv.ConvertUToF %oD : i32 to f32\n"
      << "        %oHf = spirv.ConvertUToF %oH : i32 to f32\n"
      << "        %oWf = spirv.ConvertUToF %oW : i32 to f32\n"
      << "        %Dm1 = spirv.ISub %D, %c1 : i32\n"
      << "        %Hm1 = spirv.ISub %H, %c1 : i32\n"
      << "        %Wm1 = spirv.ISub %W, %c1 : i32\n"
      << "        %sd_raw = spirv.Bitcast %sc_db : i32 to f32\n"
      << "        %sh_raw = spirv.Bitcast %sc_hb : i32 to f32\n"
      << "        %sw_raw = spirv.Bitcast %sc_wb : i32 to f32\n"
      << "        %sd_z = spirv.IEqual %sc_db, %c0 : i32\n"
      << "        %sh_z = spirv.IEqual %sc_hb, %c0 : i32\n"
      << "        %sw_z = spirv.IEqual %sc_wb, %c0 : i32\n";
  b206::emit_exact_fdiv(out, "n3d", "%Df", "%oDf", "%sd_lin");
  b206::emit_exact_fdiv(out, "n3h", "%Hf", "%oHf", "%sh_lin");
  b206::emit_exact_fdiv(out, "n3w", "%Wf", "%oWf", "%sw_lin");
  out << "        %u_sd = spirv.Select %sd_z, %sd_lin, %sd_raw : i1, f32\n"
      << "        %u_sh = spirv.Select %sh_z, %sh_lin, %sh_raw : i1, f32\n"
      << "        %u_sw = spirv.Select %sw_z, %sw_lin, %sw_raw : i1, f32\n";

  if (!is_bwd) {
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %is_v4o, ^v4o_f, ^gen_f\n"
        // Fast Path 2 (fwd bit8=0x100): oW%4==0, hoist id & ih once per 4 outputs + vector store!
        << "        ^v4o_f:\n"
        << "          %owq = spirv.ShiftRightLogical %oW, %c2 : i32, i32\n"
        << "          %owq_ok = spirv.INotEqual %owq, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %owq_ok, ^v4g, ^v4e\n"
        << "          ^v4g:\n"
        << "            %v4t = spirv.UMod %gidx, %owq : i32\n"
        << "            %v4t0 = spirv.UDiv %gidx, %owq : i32\n"
        << "            %v4oh = spirv.UMod %v4t0, %oH : i32\n"
        << "            %v4t1 = spirv.UDiv %v4t0, %oH : i32\n"
        << "            %v4od = spirv.UMod %v4t1, %oD : i32\n"
        << "            %v4nc = spirv.UDiv %v4t1, %oD : i32\n";
    b207::emit_nn_idx(out, "v4d", "%v4od", "%u_sd", "%Dm1", "%v4_id");
    b207::emit_nn_idx(out, "v4h", "%v4oh", "%u_sh", "%Hm1", "%v4_ih");
    out << "            %v4_ip = spirv.IMul %v4nc, %DHW : i32\n"
        << "            %v4_dhw = spirv.IMul %v4_id, %HW : i32\n"
        << "            %v4_hw = spirv.IMul %v4_ih, %W : i32\n"
        << "            %v4_r0 = spirv.IAdd %v4_ip, %v4_dhw : i32\n"
        << "            %v4_rb = spirv.IAdd %v4_r0, %v4_hw : i32\n"
        << "            %v4_ow0 = spirv.ShiftLeftLogical %v4t, %c2 : i32, i32\n";
    std::string els[4];
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      if (k == 0) {
        b207::emit_nn_idx(out, "v4w0", "%v4_ow0", "%u_sw", "%Wm1", "%v4_iw0");
      } else {
        out << "            %v4_ow" << ks << " = spirv.IAdd %v4_ow0, %c" << ks << " : i32\n";
        b207::emit_nn_idx(out, "v4w" + ks, "%v4_ow" + ks, "%u_sw", "%Wm1", "%v4_iw" + ks);
      }
      out << "            %v4_el" << ks << " = spirv.IAdd %v4_rb, %v4_iw" << ks << " : i32\n";
      els[k] = "%v4_el" + ks;
    }
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^v4_f32, ^v4_16\n"
        << "            ^v4_f32:\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "              %v4lp" << ks << " = spirv.AccessChain %b1_f32[%c0, " << els[k]
          << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "              %v4lv" << ks << " = spirv.Load \"StorageBuffer\" %v4lp" << ks
          << " : f32\n";
    }
    out << "              %v4ov = spirv.CompositeConstruct %v4lv0, %v4lv1, %v4lv2, %v4lv3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "              %v4dp = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %v4dp, %v4ov : vector<4xf32>\n"
        << "              spirv.Branch ^v4_d\n"
        << "            ^v4_16:\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "              %v4hp" << ks << " = spirv.AccessChain %b1_i16[%c0, " << els[k]
          << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "              %v4hv" << ks << " = spirv.Load \"StorageBuffer\" %v4hp" << ks
          << " : i16\n"
          << "              %v4hu" << ks << " = spirv.UConvert %v4hv" << ks << " : i16 to i32\n";
    }
    out << "              %v4s1 = spirv.ShiftLeftLogical %v4hu1, %c16 : i32, i32\n"
        << "              %v4pk0 = spirv.BitwiseOr %v4hu0, %v4s1 : i32\n"
        << "              %v4s3 = spirv.ShiftLeftLogical %v4hu3, %c16 : i32, i32\n"
        << "              %v4pk1 = spirv.BitwiseOr %v4hu2, %v4s3 : i32\n"
        << "              %v4ovh = spirv.CompositeConstruct %v4pk0, %v4pk1 : (i32, i32) -> vector<2xi32>\n"
        << "              %v4dph = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %v4dph, %v4ovh : vector<2xi32>\n"
        << "              spirv.Branch ^v4_d\n"
        << "            ^v4_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^v4e\n"
        << "          ^v4e:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^nv_d\n"
        // General scalar fwd
        << "        ^gen_f:\n"
        << "          %g_ow = spirv.UMod %gidx, %oW : i32\n"
        << "          %g_t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "          %g_oh = spirv.UMod %g_t0, %oH : i32\n"
        << "          %g_t1 = spirv.UDiv %g_t0, %oH : i32\n"
        << "          %g_od = spirv.UMod %g_t1, %oD : i32\n"
        << "          %g_nc = spirv.UDiv %g_t1, %oD : i32\n";
    b207::emit_nn_idx(out, "gfd", "%g_od", "%u_sd", "%Dm1", "%g_id");
    b207::emit_nn_idx(out, "gfh", "%g_oh", "%u_sh", "%Hm1", "%g_ih");
    b207::emit_nn_idx(out, "gfw", "%g_ow", "%u_sw", "%Wm1", "%g_iw");
    out << "          %g_ip = spirv.IMul %g_nc, %DHW : i32\n"
        << "          %g_dhw = spirv.IMul %g_id, %HW : i32\n"
        << "          %g_hw = spirv.IMul %g_ih, %W : i32\n"
        << "          %g_r0 = spirv.IAdd %g_ip, %g_dhw : i32\n"
        << "          %g_r1 = spirv.IAdd %g_r0, %g_hw : i32\n"
        << "          %g_el = spirv.IAdd %g_r1, %g_iw : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^nf_f32, ^nf_16\n"
        << "          ^nf_f32:\n"
        << "            %lp32 = spirv.AccessChain %b1_f32[%c0, %g_el] : " << sbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %lv32 = spirv.Load \"StorageBuffer\" %lp32 : f32\n"
        << "            %sp32 = spirv.AccessChain %b0_f32[%c0, %gidx] : " << sbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp32, %lv32 : f32\n"
        << "            spirv.Branch ^nf_d\n"
        << "          ^nf_16:\n"
        << "            %lp16 = spirv.AccessChain %b1_i16[%c0, %g_el] : " << sbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %lv16 = spirv.Load \"StorageBuffer\" %lp16 : i16\n"
        << "            %sp16 = spirv.AccessChain %b0_i16[%c0, %gidx] : " << sbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp16, %lv16 : i16\n"
        << "            spirv.Branch ^nf_d\n"
        << "          ^nf_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^nv_d\n"
        << "        ^nv_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  } else {
    // General bwd + bit8=0x100 W%4==0 hoisted-d/h fast path:
    // Compute EXACT contiguous [ods, ode) x [ohs, ohe) x [ows, owe) once,
    // then pure branchless triple-loop sum (0 nn_idx inside the 3D loop!) with hoisted dtype!
    auto emit_n3b_triple_sum = [&](int dm, const std::string& tag, const std::string& op_ssa,
                                   const std::string& ods_s, const std::string& ode_s,
                                   const std::string& ohs_s, const std::string& ohe_s,
                                   const std::string& ows_s, const std::string& owe_s) {
      out << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "          spirv.Store \"Function\" %v_k, " << ods_s << " : i32\n"
          << "          spirv.mlir.loop {\n"
          << "            spirv.Branch ^" << tag << "_kh\n"
          << "          ^" << tag << "_kh:\n"
          << "            %od_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "            %klt_" << tag << " = spirv.ULessThan %od_" << tag << ", " << ode_s
          << " : i32\n"
          << "            spirv.BranchConditional %klt_" << tag << ", ^" << tag << "_kb, ^" << tag
          << "_ke\n"
          << "          ^" << tag << "_kb:\n"
          << "            %odp_" << tag << " = spirv.IMul %od_" << tag << ", %oHW : i32\n"
          << "            %od0_" << tag << " = spirv.IAdd " << op_ssa << ", %odp_" << tag
          << " : i32\n"
          << "            spirv.Store \"Function\" %v_i, " << ohs_s << " : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^" << tag << "_ih\n"
          << "            ^" << tag << "_ih:\n"
          << "              %oh_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "              %ilt_" << tag << " = spirv.ULessThan %oh_" << tag << ", " << ohe_s
          << " : i32\n"
          << "              spirv.BranchConditional %ilt_" << tag << ", ^" << tag << "_ib, ^" << tag
          << "_ie\n"
          << "            ^" << tag << "_ib:\n"
          << "              %ohw_" << tag << " = spirv.IMul %oh_" << tag << ", %oW : i32\n"
          << "              %or_" << tag << " = spirv.IAdd %od0_" << tag << ", %ohw_" << tag
          << " : i32\n"
          << "              spirv.Store \"Function\" %v_j, " << ows_s << " : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_jh\n"
          << "              ^" << tag << "_jh:\n"
          << "                %ow_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                %jlt_" << tag << " = spirv.ULessThan %ow_" << tag << ", " << owe_s
          << " : i32\n"
          << "                spirv.BranchConditional %jlt_" << tag << ", ^" << tag << "_jb, ^"
          << tag << "_je\n"
          << "              ^" << tag << "_jb:\n"
          << "                %oel_" << tag << " = spirv.IAdd %or_" << tag << ", %ow_" << tag
          << " : i32\n";
      emit_compact_p2_load_sc(out, tag, dm, "%b1_f32", "%b1_i16", "%oel_" + tag, "%go_" + tag);
      out << "                %a0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                %a1_" << tag << " = spirv.FAdd %a0_" << tag << ", %go_" << tag
          << " : f32\n"
          << "                spirv.Store \"Function\" %v_acc, %a1_" << tag << " : f32\n"
          << "                spirv.Branch ^" << tag << "_jc\n"
          << "              ^" << tag << "_jc:\n"
          << "                %own_" << tag << " = spirv.IAdd %ow_" << tag << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_j, %own_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_jh\n"
          << "              ^" << tag << "_je:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^" << tag << "_ic\n"
          << "            ^" << tag << "_ic:\n"
          << "              %ohn_" << tag << " = spirv.IAdd %oh_" << tag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_i, %ohn_" << tag << " : i32\n"
          << "              spirv.Branch ^" << tag << "_ih\n"
          << "            ^" << tag << "_ie:\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^" << tag << "_kc\n"
          << "          ^" << tag << "_kc:\n"
          << "            %odn_" << tag << " = spirv.IAdd %od_" << tag << ", %c1 : i32\n"
          << "            spirv.Store \"Function\" %v_k, %odn_" << tag << " : i32\n"
          << "            spirv.Branch ^" << tag << "_kh\n"
          << "          ^" << tag << "_ke:\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %is_v4o, ^v4o_b, ^gen_b\n"
        // Fast Path 2 (bwd bit8=0x100): W%4==0, hoist (nc,id,ih,[ods,ode),[ohs,ohe)) once per 4 inputs!
        << "        ^v4o_b:\n"
        << "          %bwq = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "          %bwq_ok = spirv.INotEqual %bwq, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %bwq_ok, ^v4bg, ^v4be\n"
        << "          ^v4bg:\n"
        << "            %v4t = spirv.UMod %gidx, %bwq : i32\n"
        << "            %v4t0 = spirv.UDiv %gidx, %bwq : i32\n"
        << "            %v4ih = spirv.UMod %v4t0, %H : i32\n"
        << "            %v4t1 = spirv.UDiv %v4t0, %H : i32\n"
        << "            %v4id = spirv.UMod %v4t1, %D : i32\n"
        << "            %v4nc = spirv.UDiv %v4t1, %D : i32\n"
        << "            %v4iw0 = spirv.ShiftLeftLogical %v4t, %c2 : i32, i32\n"
        << "            %v4op = spirv.IMul %v4nc, %oDHW : i32\n";
    b207::emit_nn_exact_range(out, "v4bd", "%v4id", "%u_sd", "%Dm1", "%oD", "%oDf", "%v4ods",
                              "%v4ode");
    b207::emit_nn_exact_range(out, "v4bh", "%v4ih", "%u_sh", "%Hm1", "%oH", "%oHf", "%v4ohs",
                              "%v4ohe");
    out << "            %v4dok = spirv.ULessThan %v4ods, %v4ode : i32\n"
        << "            %v4hok = spirv.ULessThan %v4ohs, %v4ohe : i32\n"
        << "            %v4dhok = spirv.LogicalAnd %v4dok, %v4hok : i1\n"
        << "            spirv.Store \"Function\" %v_r0, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_r1, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_r2, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_r3, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %v4dhok, ^v4b_run, ^v4b_sk\n"
        << "            ^v4b_run:\n"
        << "              spirv.Store \"Function\" %v_bk, %c0 : i32\n"
        << "              spirv.mlir.loop control(DontUnroll) {\n"
        << "                spirv.Branch ^v4bkh\n"
        << "              ^v4bkh:\n"
        << "                %v4bk = spirv.Load \"Function\" %v_bk : i32\n"
        << "                %v4bkl = spirv.ULessThan %v4bk, %c4 : i32\n"
        << "                spirv.BranchConditional %v4bkl, ^v4bkb, ^v4bke\n"
        << "              ^v4bkb:\n"
        << "                %v4iwk = spirv.IAdd %v4iw0, %v4bk : i32\n";
    b207::emit_nn_exact_range(out, "v4bw", "%v4iwk", "%u_sw", "%Wm1", "%oW", "%oWf", "%v4ows",
                              "%v4owe");
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_f32, ^v4b_f32, ^v4b_16\n"
        << "                ^v4b_f32:\n";
    emit_n3b_triple_sum(0, "v4b32", "%v4op", "%v4ods", "%v4ode", "%v4ohs", "%v4ohe", "%v4ows",
                        "%v4owe");
    out << "                  spirv.Branch ^v4b_dt_d\n"
        << "                ^v4b_16:\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %dt_bf, ^v4b_bf, ^v4b_f16\n"
        << "                  ^v4b_bf:\n";
    emit_n3b_triple_sum(1, "v4bbf", "%v4op", "%v4ods", "%v4ode", "%v4ohs", "%v4ohe", "%v4ows",
                        "%v4owe");
    out << "                    spirv.Branch ^v4b_16d\n"
        << "                  ^v4b_f16:\n";
    emit_n3b_triple_sum(2, "v4bf16", "%v4op", "%v4ods", "%v4ode", "%v4ohs", "%v4ohe", "%v4ows",
                        "%v4owe");
    out << "                    spirv.Branch ^v4b_16d\n"
        << "                  ^v4b_16d:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^v4b_dt_d\n"
        << "                ^v4b_dt_d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %v4av = spirv.Load \"Function\" %v_acc : f32\n"
        << "                %v4e0 = spirv.IEqual %v4bk, %c0 : i32\n"
        << "                %v4e1 = spirv.IEqual %v4bk, %c1 : i32\n"
        << "                %v4e2 = spirv.IEqual %v4bk, %c2 : i32\n"
        << "                %v4e3 = spirv.IEqual %v4bk, %c3 : i32\n"
        << "                %v4o0 = spirv.Load \"Function\" %v_r0 : f32\n"
        << "                %v4o1 = spirv.Load \"Function\" %v_r1 : f32\n"
        << "                %v4o2 = spirv.Load \"Function\" %v_r2 : f32\n"
        << "                %v4o3 = spirv.Load \"Function\" %v_r3 : f32\n"
        << "                %v4n0 = spirv.Select %v4e0, %v4av, %v4o0 : i1, f32\n"
        << "                %v4n1 = spirv.Select %v4e1, %v4av, %v4o1 : i1, f32\n"
        << "                %v4n2 = spirv.Select %v4e2, %v4av, %v4o2 : i1, f32\n"
        << "                %v4n3 = spirv.Select %v4e3, %v4av, %v4o3 : i1, f32\n"
        << "                spirv.Store \"Function\" %v_r0, %v4n0 : f32\n"
        << "                spirv.Store \"Function\" %v_r1, %v4n1 : f32\n"
        << "                spirv.Store \"Function\" %v_r2, %v4n2 : f32\n"
        << "                spirv.Store \"Function\" %v_r3, %v4n3 : f32\n"
        << "                spirv.Branch ^v4bkc\n"
        << "              ^v4bkc:\n"
        << "                %v4bkn = spirv.IAdd %v4bk, %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_bk, %v4bkn : i32\n"
        << "                spirv.Branch ^v4bkh\n"
        << "              ^v4bke:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^v4b_sk\n"
        << "            ^v4b_sk:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %v4fr0 = spirv.Load \"Function\" %v_r0 : f32\n"
        << "            %v4fr1 = spirv.Load \"Function\" %v_r1 : f32\n"
        << "            %v4fr2 = spirv.Load \"Function\" %v_r2 : f32\n"
        << "            %v4fr3 = spirv.Load \"Function\" %v_r3 : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^v4bs_f32, ^v4bs_16\n"
        << "            ^v4bs_f32:\n"
        << "              %v4bov = spirv.CompositeConstruct %v4fr0, %v4fr1, %v4fr2, %v4fr3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "              %v4bdp = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %v4bdp, %v4bov : vector<4xf32>\n"
        << "              spirv.Branch ^v4bs_d\n"
        << "            ^v4bs_16:\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^v4bs_bf, ^v4bs_f16\n"
        << "              ^v4bs_bf:\n";
    b206::emit_pack2_16(out, "v4bsbf0", 1, "%v4fr0", "%v4fr1", "%v4bpk0_bf");
    b206::emit_pack2_16(out, "v4bsbf1", 1, "%v4fr2", "%v4fr3", "%v4bpk1_bf");
    out << "                %v4bov_bf = spirv.CompositeConstruct %v4bpk0_bf, %v4bpk1_bf : (i32, i32) -> vector<2xi32>\n"
        << "                %v4bdp_bf = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %v4bdp_bf, %v4bov_bf : vector<2xi32>\n"
        << "                spirv.Branch ^v4bs_16d\n"
        << "              ^v4bs_f16:\n";
    b206::emit_pack2_16(out, "v4bs160", 2, "%v4fr0", "%v4fr1", "%v4bpk0_16");
    b206::emit_pack2_16(out, "v4bs161", 2, "%v4fr2", "%v4fr3", "%v4bpk1_16");
    out << "                %v4bov_16 = spirv.CompositeConstruct %v4bpk0_16, %v4bpk1_16 : (i32, i32) -> vector<2xi32>\n"
        << "                %v4bdp_16 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %v4bdp_16, %v4bov_16 : vector<2xi32>\n"
        << "                spirv.Branch ^v4bs_16d\n"
        << "              ^v4bs_16d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^v4bs_d\n"
        << "            ^v4bs_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^v4be\n"
        << "          ^v4be:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^nvb_d\n"
        << "        ^gen_b:\n"
        << "          %g_iw = spirv.UMod %gidx, %W : i32\n"
        << "          %g_t0 = spirv.UDiv %gidx, %W : i32\n"
        << "          %g_ih = spirv.UMod %g_t0, %H : i32\n"
        << "          %g_t1 = spirv.UDiv %g_t0, %H : i32\n"
        << "          %g_id = spirv.UMod %g_t1, %D : i32\n"
        << "          %g_nc = spirv.UDiv %g_t1, %D : i32\n"
        << "          %g_op = spirv.IMul %g_nc, %oDHW : i32\n";
    b207::emit_nn_exact_range(out, "rgd", "%g_id", "%u_sd", "%Dm1", "%oD", "%oDf", "%ods", "%ode");
    b207::emit_nn_exact_range(out, "rgh", "%g_ih", "%u_sh", "%Hm1", "%oH", "%oHf", "%ohs", "%ohe");
    b207::emit_nn_exact_range(out, "rgw", "%g_iw", "%u_sw", "%Wm1", "%oW", "%oWf", "%ows", "%owe");
    auto emit_n3b_dt = [&](int dm, const std::string& tag) {
      emit_n3b_triple_sum(dm, tag, "%g_op", "%ods", "%ode", "%ohs", "%ohe", "%ows", "%owe");
      out << "          %fin_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
      emit_compact_p2_store_sc(out, tag + "s", dm, "%gidx", "%fin_" + tag);
    };
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^nb_f32, ^nb_16\n"
        << "          ^nb_f32:\n";
    emit_n3b_dt(0, "nb32");
    out << "            spirv.Branch ^nb_d\n"
        << "          ^nb_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^nb_bf, ^nb_f16\n"
        << "            ^nb_bf:\n";
    emit_n3b_dt(1, "nbbf");
    out << "              spirv.Branch ^nb_16d\n"
        << "            ^nb_f16:\n";
    emit_n3b_dt(2, "nb16");
    out << "              spirv.Branch ^nb_16d\n"
        << "            ^nb_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^nb_d\n"
        << "          ^nb_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^nvb_d\n"
        << "        ^nvb_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }

  out << "        spirv.Branch ^mode_done\n"
      << "      ^mode_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^end_all\n"
      << "    ^end_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, @arg0_v4f, @arg0_v2i, "
      << (is_bwd ? "@arg1_f32, @arg1_i16, @arg1_v4f, @arg1_v4i, "
                 : "@arg0_v4i, @arg1_f32, @arg1_i16, @arg1_v4f, @arg1_v2i, ")
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7, @arg8, @arg9, @arg10\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
