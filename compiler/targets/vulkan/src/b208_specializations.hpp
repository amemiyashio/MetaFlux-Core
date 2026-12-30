// Batch 208 specialized SPIR-V 1.6 emitters (included inside lowering.cpp):
//   1 & 2. build_b208_adap_avgpool3d_spirv_mlir:
//          `metaflux_general_adap_avgpool3d_{fwd,bwd}`
//          (8 params = 2 SSBO + 6 PushConstant = 24 B, 0 B LDS, 0 spills, 16 SG/SIMD):
//            - Retires monolithic general-pool2d modes 31/32 for arbitrary
//              1 <= D, H, W, oD, oH, oW <= 65535, f32/bf16/f16, zero-atomic gather bwd!
//            - Fast Path 1 (`bit7 = 0x80`): Global AvgPool (`oD == 1 && oH == 1 && oW == 1`),
//              16 lanes/ch, 8 ch/WG (`grid_x = ceil(N*C / 8)`), Wave32+Wave64 safe xor 8/4/2/1
//              subgroup reduction (0 B LDS), 16B coalesced `v4f` (`DHW%4==0`) / `v4i` (`DHW%8==0`).
//            - Fast Path 2 (`bit8 = 0x100`): Exact `2x2x2` (`D==2*oD && H==2*oH && W==2*oW`),
//              0 loops, 0 FDiv (`* 0.125f`), coalesced `v2f`/`i32` pair loads & stores.
//            - Fast Path 3 (`bit9 = 0x200`, bwd): `W % 4 == 0` hoisted-d/h vectorized gather +
//              coalesced `v4f`/`v2i` store (`total_items = N*C*D*H*(W/4)`).
//            - General Path (`bit7=0, bit8=0, bit9=0`): Hoisted-dtype 3D adaptive window.
//   3 & 4. build_b208_adap_maxpool3d_spirv_mlir:
//          `metaflux_general_adap_maxpool3d_{fwd,bwd}`
//          (9 params = 3 SSBO + 6 PushConstant = 24 B, 0 B LDS, 0 spills, 16 SG/SIMD):
//            - Retires monolithic general-pool2d modes 33/34 for arbitrary
//              1 <= D, H, W, oD, oH, oW <= 65535, f32/bf16/f16, exact i64 flattened indices
//              (`id*H*W + ih*W + iw`), exact -Inf / -0.0 / first-NaN / smallest-index tie-breaking,
//              zero-atomic gather bwd with exact `hi == 0 && lo == tgt` check!
//            - Fast Path 1 (`bit7 = 0x80`): GAP (`oD==1 && oH==1 && oW==1`), 16 lanes/ch, 8 ch/WG
//              (`grid_x = ceil(N*C / 8)`), exact total-order xor 8/4/2/1 subgroup reduce (fwd) &
//              unified 16b 16B `v4i` / `v4f` zero-conversion fill (bwd).
//            - Fast Path 2 (`bit8 = 0x100`): Exact `2x2x2` (`D==2*oD && H==2*oH && W==2*oW`),
//              0 loops, coalesced `v2f`/`i32` loads/stores (unified raw 16b on bwd!).
//            - Fast Path 3 (`bit9 = 0x200`, bwd): `W % 4 == 0` hoisted-d/h 4-voxel gather +
//              coalesced `v4f`/`v2i` store (`total_items = N*C*D*H*(W/4)`).
//            - General Path: Hoisted-dtype 3D adaptive window & 0-atomic gather bwd.
//   5 & 6. build_b208_maxpool2d_3x3s1_spirv_mlir:
//          `metaflux_general_maxpool2d_3x3s1_{fwd,bwd}`
//          (7 params = 3 SSBO + 4 PushConstant = 16 B, 0 B LDS, 0 spills, 16 SG/SIMD):
//            - Retires monolithic general-pool2d MaxPool2d(k=3, stride=1, padH/padW in {0,1}, dil=1)
//              for YOLO / SPPF / Inception / Detection necks, arbitrary 1 <= N,C,H,W,oH,oW <= 65535,
//              f32/bf16/f16, exact i64 flattened indices (`ih*W + iw`), exact -Inf / -0.0 / NaN
//              first-max tie-breaking, zero-atomic gather bwd with exact `hi == 0 && lo == tgt` check!
//            - Fast Path (`bit7 = 0x80`, `oW % 4 == 0` fwd / `W % 4 == 0` bwd): Zero-LDS register
//              sliding-window processing 4 horizontal outputs/inputs per thread with coalesced
//              `v4f`/`v2i` data and `v4i` 16B index loads/stores (`100%` utilization on 20x20,
//              28x28, 56x56, 64x64, 80x80; automatic scalar fallback for padW==0 or W!=oW).
//            - General Path (`bit7 = 0`): Hoisted-dtype scalar 3x3 s=1 fwd/bwd for any H,W,oH,oW,pad.

namespace b208 {

inline void emit_pack_dup_16(std::ostringstream& out, const std::string& tag, int dt_mode,
                             const std::string& val_f, const std::string& dst_i32) {
  if (dt_mode == 1) {
    out << "            %db_" << tag << " = spirv.Bitcast " << val_f << " : f32 to i32\n"
        << "            %ds_" << tag << " = spirv.ShiftRightLogical %db_" << tag
        << ", %c16 : i32, i32\n"
        << "            %dl_" << tag << " = spirv.BitwiseAnd %ds_" << tag << ", %c1 : i32\n"
        << "            %da_" << tag << " = spirv.IAdd %dl_" << tag << ", %c_7fff : i32\n"
        << "            %dm_" << tag << " = spirv.IAdd %db_" << tag << ", %da_" << tag << " : i32\n"
        << "            %dr_" << tag << " = spirv.ShiftRightLogical %dm_" << tag
        << ", %c16 : i32, i32\n"
        << "            %dh_" << tag << " = spirv.ShiftLeftLogical %dr_" << tag
        << ", %c16 : i32, i32\n"
        << "            " << dst_i32 << " = spirv.BitwiseOr %dr_" << tag << ", %dh_" << tag
        << " : i32\n";
  } else {
    out << "            %df2_" << tag << " = spirv.CompositeConstruct " << val_f << ", " << val_f
        << " : (f32, f32) -> vector<2xf32>\n"
        << "            %dh2_" << tag << " = spirv.FConvert %df2_" << tag
        << " : vector<2xf32> to vector<2xf16>\n"
        << "            " << dst_i32 << " = spirv.Bitcast %dh2_" << tag
        << " : vector<2xf16> to i32\n";
  }
}

inline void emit_adap_win(std::ostringstream& out, const std::string& pfx,
                          const std::string& o_ssa, const std::string& iS, const std::string& oS,
                          const std::string& out_s, const std::string& out_e) {
  out << "          %ws0_" << pfx << " = spirv.IMul " << o_ssa << ", " << iS << " : i32\n"
      << "          " << out_s << " = spirv.UDiv %ws0_" << pfx << ", " << oS << " : i32\n"
      << "          %op1_" << pfx << " = spirv.IAdd " << o_ssa << ", %c1 : i32\n"
      << "          %we0_" << pfx << " = spirv.IMul %op1_" << pfx << ", " << iS << " : i32\n"
      << "          %we1_" << pfx << " = spirv.IAdd %we0_" << pfx << ", " << oS << " : i32\n"
      << "          %we2_" << pfx << " = spirv.ISub %we1_" << pfx << ", %c1 : i32\n"
      << "          " << out_e << " = spirv.UDiv %we2_" << pfx << ", " << oS << " : i32\n";
}

inline void emit_adap_rev(std::ostringstream& out, const std::string& pfx,
                          const std::string& i_ssa, const std::string& oS, const std::string& iS,
                          const std::string& span_ssa, const std::string& out_s,
                          const std::string& out_e) {
  out << "          %rs0_" << pfx << " = spirv.IMul " << i_ssa << ", " << oS << " : i32\n"
      << "          " << out_s << " = spirv.UDiv %rs0_" << pfx << ", " << iS << " : i32\n"
      << "          %ip_" << pfx << " = spirv.IAdd " << i_ssa << ", " << span_ssa << " : i32\n"
      << "          %re0_" << pfx << " = spirv.IMul %ip_" << pfx << ", " << oS << " : i32\n"
      << "          %re1_" << pfx << " = spirv.IAdd %re0_" << pfx << ", " << iS << " : i32\n"
      << "          %re2_" << pfx << " = spirv.ISub %re1_" << pfx << ", %c1 : i32\n"
      << "          %rer_" << pfx << " = spirv.UDiv %re2_" << pfx << ", " << iS << " : i32\n"
      << "          %rel_" << pfx << " = spirv.ULessThan %rer_" << pfx << ", " << oS << " : i32\n"
      << "          " << out_e << " = spirv.Select %rel_" << pfx << ", %rer_" << pfx << ", " << oS
      << " : i1, i32\n";
}

inline void emit_seq_max_upd(std::ostringstream& out, const std::string& tp,
                             const std::string& v_ssa, const std::string& i_ssa, std::string& cv,
                             std::string& ci, bool check_first) {
  out << "            %gt_" << tp << " = spirv.FOrdGreaterThan " << v_ssa << ", " << cv
      << " : f32\n"
      << "            %vn_" << tp << " = spirv.FUnordNotEqual " << v_ssa << ", " << v_ssa
      << " : f32\n"
      << "            %mo_" << tp << " = spirv.FOrdEqual " << cv << ", " << cv << " : f32\n"
      << "            %fn_" << tp << " = spirv.LogicalAnd %vn_" << tp << ", %mo_" << tp
      << " : i1\n";
  if (check_first) {
    out << "            %fs_" << tp << " = spirv.SLessThan " << ci << ", %c0 : i32\n"
        << "            %b0_" << tp << " = spirv.LogicalOr %fs_" << tp << ", %gt_" << tp
        << " : i1\n"
        << "            %bt_" << tp << " = spirv.LogicalOr %b0_" << tp << ", %fn_" << tp
        << " : i1\n";
  } else {
    out << "            %bt_" << tp << " = spirv.LogicalOr %gt_" << tp << ", %fn_" << tp
        << " : i1\n";
  }
  out << "            %nv_" << tp << " = spirv.Select %bt_" << tp << ", " << v_ssa << ", " << cv
      << " : i1, f32\n"
      << "            %ni_" << tp << " = spirv.Select %bt_" << tp << ", " << i_ssa << ", " << ci
      << " : i1, i32\n";
  cv = "%nv_" + tp;
  ci = "%ni_" + tp;
}

inline void emit_merge_max_ord(std::ostringstream& out, const std::string& tp,
                               const std::string& av, const std::string& ai,
                               const std::string& bv, const std::string& bi,
                               const std::string& ov, const std::string& oi, bool check_a_inv,
                               bool check_b_inv) {
  out << "            %gt_" << tp << " = spirv.FOrdGreaterThan " << bv << ", " << av << " : f32\n"
      << "            %bn_" << tp << " = spirv.FUnordNotEqual " << bv << ", " << bv << " : f32\n"
      << "            %ao_" << tp << " = spirv.FOrdEqual " << av << ", " << av << " : f32\n"
      << "            %fn_" << tp << " = spirv.LogicalAnd %bn_" << tp << ", %ao_" << tp
      << " : i1\n"
      << "            %o0_" << tp << " = spirv.LogicalOr %gt_" << tp << ", %fn_" << tp << " : i1\n";
  std::string cond = "%o0_" + tp;
  if (check_a_inv) {
    out << "            %abd_" << tp << " = spirv.SLessThan " << ai << ", %c0 : i32\n"
        << "            %o1_" << tp << " = spirv.LogicalOr %abd_" << tp << ", " << cond
        << " : i1\n";
    cond = "%o1_" + tp;
  }
  if (check_b_inv) {
    out << "            %bok_" << tp << " = spirv.SGreaterThanEqual " << bi << ", %c0 : i32\n"
        << "            %tb_" << tp << " = spirv.LogicalAnd %bok_" << tp << ", " << cond
        << " : i1\n";
    cond = "%tb_" + tp;
  }
  out << "            " << ov << " = spirv.Select " << cond << ", " << bv << ", " << av
      << " : i1, f32\n"
      << "            " << oi << " = spirv.Select " << cond << ", " << bi << ", " << ai
      << " : i1, i32\n";
}

}  // namespace b208

// =============================================================================
// Kernels 1 & 2: metaflux_general_adap_avgpool3d_{fwd,bwd} (modes 31/32)
// =============================================================================
std::string build_b208_adap_avgpool3d_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbI32Arr =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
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
      << (!is_bwd ? "GroupNonUniform, GroupNonUniformShuffle, " : "")
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n";
  if (is_bwd) {
    out << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << sbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg0_v2f bind(0, 0) : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << sbV4I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n";
  if (!is_bwd) {
    out << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) {non_writable} : " << sbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg1_v2f bind(0, 1) {non_writable} : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << sbV4I32 << "\n";
  }
  for (int i = 2; i < 8; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n";
  if (is_bwd) {
    for (int q = 0; q < 4; ++q) {
      out << "    %v_a" << q << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
    }
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %eig_f = spirv.Constant 1.250000e-01 : f32\n"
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
    out << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << sbI32Arr << "\n"
        << "    %b0_v2f = spirv.mlir.addressof @arg0_v2f : " << sbV2F32 << "\n"
        << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << sbV4F32 << "\n"
        << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n"
        << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << sbV4I32 << "\n";
  }
  out << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n";
  if (!is_bwd) {
    out << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << sbI32Arr << "\n"
        << "    %b1_v2f = spirv.mlir.addressof @arg1_v2f : " << sbV2F32 << "\n"
        << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << sbV4F32 << "\n"
        << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
        << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << sbV4I32 << "\n";
  }
  const char* const sn[6] = {"total_items", "flags", "pack_dh", "W", "pack_odh", "oW"};
  for (int i = 0; i < 6; ++i) {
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
      << "    %d_ok = spirv.LogicalAnd %ok3, %ok2 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %d_ok, ^go_all, ^end_all\n"
      << "    ^go_all:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %gap_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %gap_b = spirv.BitwiseAnd %gap_sh, %c1 : i32\n"
      << "      %is_gap = spirv.INotEqual %gap_b, %c0 : i32\n"
      << "      %f2x_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %f2x_b = spirv.BitwiseAnd %f2x_sh, %c1 : i32\n"
      << "      %is_2x = spirv.INotEqual %f2x_b, %c0 : i32\n"
      << "      %fw4_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %fw4_b = spirv.BitwiseAnd %fw4_sh, %c1 : i32\n"
      << "      %is_w4 = spirv.INotEqual %fw4_b, %c0 : i32\n"
      << "      %HW = spirv.IMul %H, %W : i32\n"
      << "      %DHW = spirv.IMul %D, %HW : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n"
      << "      %oDHW = spirv.IMul %oD, %oHW : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_gap, ^gap_br, ^nongap_br\n"
      // Fast Path 1: Global AvgPool3d (oD==1 && oH==1 && oW==1), 16 lanes/ch, 8 ch/WG!
      << "      ^gap_br:\n"
      << "        %g_lane = spirv.BitwiseAnd %tid, %c15 : i32\n"
      << "        %g_sub = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n"
      << "        %g_cb = spirv.ShiftLeftLogical %wid, %c3 : i32, i32\n"
      << "        %g_ch = spirv.IAdd %g_cb, %g_sub : i32\n"
      << "        %g_ok = spirv.ULessThan %g_ch, %total_items : i32\n"
      << "        %g_dhwf = spirv.ConvertUToF %DHW : i32 to f32\n"
      << "        %g_m3 = spirv.BitwiseAnd %DHW, %c3 : i32\n"
      << "        %g_al4 = spirv.IEqual %g_m3, %c0 : i32\n"
      << "        %g_q4 = spirv.ShiftRightLogical %DHW, %c2 : i32, i32\n"
      << "        %g_m7 = spirv.BitwiseAnd %DHW, %c7 : i32\n"
      << "        %g_al8 = spirv.IEqual %g_m7, %c0 : i32\n"
      << "        %g_q8 = spirv.ShiftRightLogical %DHW, %c3 : i32, i32\n";

  if (!is_bwd) {
    out << "        %g_ip = spirv.IMul %g_ch, %DHW : i32\n"
        << "        %g_v4 = spirv.IMul %g_ch, %g_q4 : i32\n"
        << "        %g_v8 = spirv.IMul %g_ch, %g_q8 : i32\n"
        << "        spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %g_ok, ^gf_go, ^gf_goe\n"
        << "        ^gf_go:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gf_f32, ^gf_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "gf32" : (dm == 1 ? "gfbf" : "gf16");
      const char* const al_cond = (dm == 0) ? "%g_al4" : "%g_al8";
      const char* const q_lim = (dm == 0) ? "%g_q4" : "%g_q8";
      const char* const vp_base = (dm == 0) ? "%g_v4" : "%g_v8";
      if (dm == 0) {
        out << "          ^gf_f32:\n";
      } else if (dm == 1) {
        out << "          ^gf_16:\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %dt_bf, ^gf_bf, ^gf_f16\n"
            << "            ^gf_bf:\n";
      } else {
        out << "            ^gf_f16:\n";
      }
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional " << al_cond << ", ^" << tag << "_v, ^" << tag
          << "_s\n"
          << "            ^" << tag << "_v:\n"
          << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_vlh\n"
          << "              ^" << tag << "_vlh:\n"
          << "                %gi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %gl_" << tag << " = spirv.ULessThan %gi_" << tag << ", " << q_lim
          << " : i32\n"
          << "                spirv.BranchConditional %gl_" << tag << ", ^" << tag << "_vlb, ^"
          << tag << "_vle\n"
          << "              ^" << tag << "_vlb:\n"
          << "                %gv_" << tag << " = spirv.IAdd " << vp_base << ", %gi_" << tag
          << " : i32\n";
      if (dm == 0) {
        out << "                %gp_" << tag << " = spirv.AccessChain %b1_v4f[%c0, %gv_" << tag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                %vx_" << tag << " = spirv.Load \"StorageBuffer\" %gp_" << tag
            << " : vector<4xf32>\n"
            << "                %x0_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[0 : i32] : vector<4xf32>\n"
            << "                %x1_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[1 : i32] : vector<4xf32>\n"
            << "                %x2_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[2 : i32] : vector<4xf32>\n"
            << "                %x3_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[3 : i32] : vector<4xf32>\n"
            << "                %s01_" << tag << " = spirv.FAdd %x0_" << tag << ", %x1_" << tag
            << " : f32\n"
            << "                %s23_" << tag << " = spirv.FAdd %x2_" << tag << ", %x3_" << tag
            << " : f32\n"
            << "                %s03_" << tag << " = spirv.FAdd %s01_" << tag << ", %s23_" << tag
            << " : f32\n"
            << "                %a0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
            << "                %a1_" << tag << " = spirv.FAdd %a0_" << tag << ", %s03_" << tag
            << " : f32\n"
            << "                spirv.Store \"Function\" %v_acc, %a1_" << tag << " : f32\n";
      } else {
        // 16B v4i = 8 x 16b elements per lane per iteration; unpack 1 word at a time -> low VGPRs!
        out << "                %gp_" << tag << " = spirv.AccessChain %b1_v4i[%c0, %gv_" << tag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "                %vx_" << tag << " = spirv.Load \"StorageBuffer\" %gp_" << tag
            << " : vector<4xi32>\n"
            << "                %ac0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
        std::string cur_a = "%ac0_" + tag;
        for (int w = 0; w < 4; ++w) {
          const std::string wt = tag + "_w" + std::to_string(w);
          out << "                %uw_" << wt << " = spirv.CompositeExtract %vx_" << tag << "[" << w
              << " : i32] : vector<4xi32>\n";
          b206::emit_unpack_word_16(out, wt, dm, "%uw_" + wt, "%u0_" + wt, "%u1_" + wt);
          out << "                %ps_" << wt << " = spirv.FAdd %u0_" << wt << ", %u1_" << wt
              << " : f32\n"
              << "                %na_" << wt << " = spirv.FAdd " << cur_a << ", %ps_" << wt
              << " : f32\n";
          cur_a = "%na_" + wt;
        }
        out << "                spirv.Store \"Function\" %v_acc, " << cur_a << " : f32\n";
      }
      out << "                spirv.Branch ^" << tag << "_vlc\n"
          << "              ^" << tag << "_vlc:\n"
          << "                %gin_" << tag << " = spirv.IAdd %gi_" << tag << ", %c16 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %gin_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_vlh\n"
          << "              ^" << tag << "_vle:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^" << tag << "_d\n"
          << "            ^" << tag << "_s:\n"
          << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_slh\n"
          << "              ^" << tag << "_slh:\n"
          << "                %sgi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %sgl_" << tag << " = spirv.ULessThan %sgi_" << tag << ", %DHW : i32\n"
          << "                spirv.BranchConditional %sgl_" << tag << ", ^" << tag << "_slb, ^"
          << tag << "_sle\n"
          << "              ^" << tag << "_slb:\n"
          << "                %sge_" << tag << " = spirv.IAdd %g_ip, %sgi_" << tag << " : i32\n";
      emit_compact_p2_load_sc(out, tag + "sc", dm, "%b1_f32", "%b1_i16", "%sge_" + tag,
                              "%sxv_" + tag);
      out << "                %sa0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                %sa1_" << tag << " = spirv.FAdd %sa0_" << tag << ", %sxv_" << tag
          << " : f32\n"
          << "                spirv.Store \"Function\" %v_acc, %sa1_" << tag << " : f32\n"
          << "                spirv.Branch ^" << tag << "_slc\n"
          << "              ^" << tag << "_slc:\n"
          << "                %sgin_" << tag << " = spirv.IAdd %sgi_" << tag << ", %c16 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %sgin_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_slh\n"
          << "              ^" << tag << "_sle:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^" << tag << "_d\n"
          << "            ^" << tag << "_d:\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
      if (dm == 0) {
        out << "            spirv.Branch ^gf_dt_d\n";
      } else if (dm == 1) {
        out << "              spirv.Branch ^gf_16_d\n";
      } else {
        out << "              spirv.Branch ^gf_16_d\n"
            << "            ^gf_16_d:\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            spirv.Branch ^gf_dt_d\n";
      }
    }
    out << "          ^gf_dt_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^gf_goe\n"
        << "        ^gf_goe:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        // Uniform 16-lane Wave32+Wave64 safe ShuffleXor reduction (8, 4, 2, 1)!
        << "        %gr0 = spirv.Load \"Function\" %v_acc : f32\n"
        << "        %gsh8 = spirv.GroupNonUniformShuffleXor <Subgroup> %gr0, %c8 : f32, i32\n"
        << "        %gr1 = spirv.FAdd %gr0, %gsh8 : f32\n"
        << "        %gsh4 = spirv.GroupNonUniformShuffleXor <Subgroup> %gr1, %c4 : f32, i32\n"
        << "        %gr2 = spirv.FAdd %gr1, %gsh4 : f32\n"
        << "        %gsh2 = spirv.GroupNonUniformShuffleXor <Subgroup> %gr2, %c2 : f32, i32\n"
        << "        %gr3 = spirv.FAdd %gr2, %gsh2 : f32\n"
        << "        %gsh1 = spirv.GroupNonUniformShuffleXor <Subgroup> %gr3, %c1 : f32, i32\n"
        << "        %gsum = spirv.FAdd %gr3, %gsh1 : f32\n"
        << "        %gl0 = spirv.IEqual %g_lane, %c0 : i32\n"
        << "        %gwok = spirv.LogicalAnd %gl0, %g_ok : i1\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %gwok, ^g_st, ^g_ste\n"
        << "        ^g_st:\n"
        << "          %gavg = spirv.FDiv %gsum, %g_dhwf : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gst_f32, ^gst_16\n"
        << "          ^gst_f32:\n";
    emit_compact_p2_store_sc(out, "gst32", 0, "%g_ch", "%gavg");
    out << "            spirv.Branch ^gst_d\n"
        << "          ^gst_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^gst_bf, ^gst_f16\n"
        << "            ^gst_bf:\n";
    emit_compact_p2_store_sc(out, "gstbf", 1, "%g_ch", "%gavg");
    out << "              spirv.Branch ^gst_16d\n"
        << "            ^gst_f16:\n";
    emit_compact_p2_store_sc(out, "gst16", 2, "%g_ch", "%gavg");
    out << "              spirv.Branch ^gst_16d\n"
        << "            ^gst_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gst_d\n"
        << "          ^gst_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^g_ste\n"
        << "        ^g_ste:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n";
  } else {
    // GAP backward: 16 lanes/ch broadcast fill grad_out[ch] / DHW via 16B v4f/v4i stores!
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %g_ok, ^gb_go, ^gb_end\n"
        << "        ^gb_go:\n"
        << "          %g_op = spirv.IMul %g_ch, %DHW : i32\n"
        << "          %g_v4 = spirv.IMul %g_ch, %g_q4 : i32\n"
        << "          %g_v8 = spirv.IMul %g_ch, %g_q8 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gb_f32, ^gb_16\n"
        << "          ^gb_f32:\n";
    emit_compact_p2_load_sc(out, "gb32", 0, "%b1_f32", "%b1_i16", "%g_ch", "%gval32");
    out << "            %gq32 = spirv.FDiv %gval32, %g_dhwf : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %g_al4, ^gb32_v, ^gb32_s\n"
        << "            ^gb32_v:\n"
        << "              %gv4 = spirv.CompositeConstruct %gq32, %gq32, %gq32, %gq32 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^gb32_vlh\n"
        << "              ^gb32_vlh:\n"
        << "                %gi = spirv.Load \"Function\" %v_i : i32\n"
        << "                %gl = spirv.ULessThan %gi, %g_q4 : i32\n"
        << "                spirv.BranchConditional %gl, ^gb32_vlb, ^gb32_vle\n"
        << "              ^gb32_vlb:\n"
        << "                %ge = spirv.IAdd %g_v4, %gi : i32\n"
        << "                %dp = spirv.AccessChain %b0_v4f[%c0, %ge] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %dp, %gv4 : vector<4xf32>\n"
        << "                spirv.Branch ^gb32_vlc\n"
        << "              ^gb32_vlc:\n"
        << "                %gin = spirv.IAdd %gi, %c16 : i32\n"
        << "                spirv.Store \"Function\" %v_i, %gin : i32\n"
        << "                spirv.Branch ^gb32_vlh\n"
        << "              ^gb32_vle:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^gb32_d\n"
        << "            ^gb32_s:\n"
        << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^gb32_slh\n"
        << "              ^gb32_slh:\n"
        << "                %gi_s = spirv.Load \"Function\" %v_i : i32\n"
        << "                %gl_s = spirv.ULessThan %gi_s, %DHW : i32\n"
        << "                spirv.BranchConditional %gl_s, ^gb32_slb, ^gb32_sle\n"
        << "              ^gb32_slb:\n"
        << "                %ge_s = spirv.IAdd %g_op, %gi_s : i32\n"
        << "                %dp_s = spirv.AccessChain %b0_f32[%c0, %ge_s] : " << sbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %dp_s, %gq32 : f32\n"
        << "                spirv.Branch ^gb32_slc\n"
        << "              ^gb32_slc:\n"
        << "                %gin_s = spirv.IAdd %gi_s, %c16 : i32\n"
        << "                spirv.Store \"Function\" %v_i, %gin_s : i32\n"
        << "                spirv.Branch ^gb32_slh\n"
        << "              ^gb32_sle:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^gb32_d\n"
        << "            ^gb32_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gb_dt_d\n"
        << "          ^gb_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^gb_bf, ^gb_f16\n";
    for (int dm = 1; dm <= 2; ++dm) {
      const std::string tag = (dm == 1) ? "gbbf" : "gb16";
      out << "            ^" << (dm == 1 ? "gb_bf" : "gb_f16") << ":\n";
      emit_compact_p2_load_sc(out, tag + "l", dm, "%b1_f32", "%b1_i16", "%g_ch", "%gval_" + tag);
      out << "              %gq_" << tag << " = spirv.FDiv %gval_" << tag << ", %g_dhwf : f32\n";
      b208::emit_pack_dup_16(out, tag, dm, "%gq_" + tag, "%gdup_" + tag);
      out << "              %g16_" << tag << " = spirv.UConvert %gdup_" << tag
          << " : i32 to i16\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %g_al8, ^" << tag << "_v, ^" << tag << "_s\n"
          << "              ^" << tag << "_v:\n"
          << "                %gv4_" << tag << " = spirv.CompositeConstruct %gdup_" << tag
          << ", %gdup_" << tag << ", %gdup_" << tag << ", %gdup_" << tag
          << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "                spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^" << tag << "_vlh\n"
          << "                ^" << tag << "_vlh:\n"
          << "                  %gi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                  %gl_" << tag << " = spirv.ULessThan %gi_" << tag << ", %g_q8 : i32\n"
          << "                  spirv.BranchConditional %gl_" << tag << ", ^" << tag << "_vlb, ^"
          << tag << "_vle\n"
          << "                ^" << tag << "_vlb:\n"
          << "                  %ge_" << tag << " = spirv.IAdd %g_v8, %gi_" << tag << " : i32\n"
          << "                  %dp_" << tag << " = spirv.AccessChain %b0_v4i[%c0, %ge_" << tag
          << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %dp_" << tag << ", %gv4_" << tag
          << " : vector<4xi32>\n"
          << "                  spirv.Branch ^" << tag << "_vlc\n"
          << "                ^" << tag << "_vlc:\n"
          << "                  %gin_" << tag << " = spirv.IAdd %gi_" << tag << ", %c16 : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %gin_" << tag << " : i32\n"
          << "                  spirv.Branch ^" << tag << "_vlh\n"
          << "                ^" << tag << "_vle:\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^" << tag << "_d\n"
          << "              ^" << tag << "_s:\n"
          << "                spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^" << tag << "_slh\n"
          << "                ^" << tag << "_slh:\n"
          << "                  %sgi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                  %sgl_" << tag << " = spirv.ULessThan %sgi_" << tag
          << ", %DHW : i32\n"
          << "                  spirv.BranchConditional %sgl_" << tag << ", ^" << tag << "_slb, ^"
          << tag << "_sle\n"
          << "                ^" << tag << "_slb:\n"
          << "                  %sge_" << tag << " = spirv.IAdd %g_op, %sgi_" << tag << " : i32\n"
          << "                  %sdp_" << tag << " = spirv.AccessChain %b0_i16[%c0, %sge_" << tag
          << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %sdp_" << tag << ", %g16_" << tag
          << " : i16\n"
          << "                  spirv.Branch ^" << tag << "_slc\n"
          << "                ^" << tag << "_slc:\n"
          << "                  %sgin_" << tag << " = spirv.IAdd %sgi_" << tag << ", %c16 : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %sgin_" << tag << " : i32\n"
          << "                  spirv.Branch ^" << tag << "_slh\n"
          << "                ^" << tag << "_sle:\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^" << tag << "_d\n"
          << "              ^" << tag << "_d:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^gb_16_d\n";
    }
    out << "            ^gb_16_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gb_dt_d\n"
        << "          ^gb_dt_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^gb_end\n"
        << "        ^gb_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n";
  }

  // Non-GAP paths: bit8==1 (exact 2x2x2) vs bit9==1 (bwd W%4==0) vs general
  out << "      ^nongap_br:\n"
      << "        %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %in_b, ^ng_go, ^ng_end\n"
      << "        ^ng_go:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_2x, ^p2x_br, ^gen_br\n"
      // Fast Path 2: exact D==2*oD && H==2*oH && W==2*oW (4 x v2f/i32, *0.125f, 0 loops, 0 FDiv!)
      << "          ^p2x_br:\n"
      << "            %x_ow = spirv.UMod %gidx, %oW : i32\n"
      << "            %x_t0 = spirv.UDiv %gidx, %oW : i32\n"
      << "            %x_oh = spirv.UMod %x_t0, %oH : i32\n"
      << "            %x_t1 = spirv.UDiv %x_t0, %oH : i32\n"
      << "            %x_od = spirv.UMod %x_t1, %oD : i32\n"
      << "            %x_nc = spirv.UDiv %x_t1, %oD : i32\n"
      << "            %x_id0 = spirv.ShiftLeftLogical %x_od, %c1 : i32, i32\n"
      << "            %x_ih0 = spirv.ShiftLeftLogical %x_oh, %c1 : i32, i32\n"
      << "            %x_hp = spirv.IMul %H, %oW : i32\n"
      << "            %x_p0 = spirv.IMul %x_nc, %D : i32\n"
      << "            %x_p1 = spirv.IAdd %x_p0, %x_id0 : i32\n"
      << "            %x_p2 = spirv.IMul %x_p1, %H : i32\n"
      << "            %x_p3 = spirv.IAdd %x_p2, %x_ih0 : i32\n"
      << "            %x_p4 = spirv.IMul %x_p3, %oW : i32\n"
      << "            %x_v00 = spirv.IAdd %x_p4, %x_ow : i32\n"
      << "            %x_v01 = spirv.IAdd %x_v00, %oW : i32\n"
      << "            %x_v10 = spirv.IAdd %x_v00, %x_hp : i32\n"
      << "            %x_v11 = spirv.IAdd %x_v10, %oW : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^x_f32, ^x_16\n"
      << "            ^x_f32:\n";
  if (!is_bwd) {
    out << "              %xp00 = spirv.AccessChain %b1_v2f[%c0, %x_v00] : " << sbV2F32
        << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
        << "              %xp01 = spirv.AccessChain %b1_v2f[%c0, %x_v01] : " << sbV2F32
        << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
        << "              %xp10 = spirv.AccessChain %b1_v2f[%c0, %x_v10] : " << sbV2F32
        << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
        << "              %xp11 = spirv.AccessChain %b1_v2f[%c0, %x_v11] : " << sbV2F32
        << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
        << "              %xv00 = spirv.Load \"StorageBuffer\" %xp00 : vector<2xf32>\n"
        << "              %xv01 = spirv.Load \"StorageBuffer\" %xp01 : vector<2xf32>\n"
        << "              %xs0 = spirv.FAdd %xv00, %xv01 : vector<2xf32>\n"
        << "              %xv10 = spirv.Load \"StorageBuffer\" %xp10 : vector<2xf32>\n"
        << "              %xv11 = spirv.Load \"StorageBuffer\" %xp11 : vector<2xf32>\n"
        << "              %xs1 = spirv.FAdd %xv10, %xv11 : vector<2xf32>\n"
        << "              %xs = spirv.FAdd %xs0, %xs1 : vector<2xf32>\n"
        << "              %xa = spirv.CompositeExtract %xs[0 : i32] : vector<2xf32>\n"
        << "              %xb = spirv.CompositeExtract %xs[1 : i32] : vector<2xf32>\n"
        << "              %xsum = spirv.FAdd %xa, %xb : f32\n"
        << "              %xres = spirv.FMul %xsum, %eig_f : f32\n";
    emit_compact_p2_store_sc(out, "x32", 0, "%gidx", "%xres");
  } else {
    emit_compact_p2_load_sc(out, "xb32", 0, "%b1_f32", "%b1_i16", "%gidx", "%xg32");
    out << "              %xq32 = spirv.FMul %xg32, %eig_f : f32\n"
        << "              %xv2 = spirv.CompositeConstruct %xq32, %xq32 : (f32, f32) -> vector<2xf32>\n"
        << "              %xd00 = spirv.AccessChain %b0_v2f[%c0, %x_v00] : " << sbV2F32
        << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
        << "              %xd01 = spirv.AccessChain %b0_v2f[%c0, %x_v01] : " << sbV2F32
        << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
        << "              %xd10 = spirv.AccessChain %b0_v2f[%c0, %x_v10] : " << sbV2F32
        << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
        << "              %xd11 = spirv.AccessChain %b0_v2f[%c0, %x_v11] : " << sbV2F32
        << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %xd00, %xv2 : vector<2xf32>\n"
        << "              spirv.Store \"StorageBuffer\" %xd01, %xv2 : vector<2xf32>\n"
        << "              spirv.Store \"StorageBuffer\" %xd10, %xv2 : vector<2xf32>\n"
        << "              spirv.Store \"StorageBuffer\" %xd11, %xv2 : vector<2xf32>\n";
  }
  out << "              spirv.Branch ^x_d\n"
      << "            ^x_16:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_bf, ^x_bf, ^x_f16\n";
  for (int dm = 1; dm <= 2; ++dm) {
    const std::string tag = (dm == 1) ? "xbf" : "x16";
    out << "              ^" << (dm == 1 ? "x_bf" : "x_f16") << ":\n";
    if (!is_bwd) {
      const char* const vs[4] = {"%x_v00", "%x_v01", "%x_v10", "%x_v11"};
      std::string ps[4];
      for (int q = 0; q < 4; ++q) {
        const std::string qt = tag + "_q" + std::to_string(q);
        out << "                %xp_" << qt << " = spirv.AccessChain %b1_i32[%c0, " << vs[q]
            << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "                %xw_" << qt << " = spirv.Load \"StorageBuffer\" %xp_" << qt
            << " : i32\n";
        b206::emit_unpack_word_16(out, qt, dm, "%xw_" + qt, "%xa_" + qt, "%xb_" + qt);
        out << "                %xs_" << qt << " = spirv.FAdd %xa_" << qt << ", %xb_" << qt
            << " : f32\n";
        ps[q] = "%xs_" + qt;
      }
      out << "                %xd0_" << tag << " = spirv.FAdd " << ps[0] << ", " << ps[1]
          << " : f32\n"
          << "                %xd1_" << tag << " = spirv.FAdd " << ps[2] << ", " << ps[3]
          << " : f32\n"
          << "                %xsum_" << tag << " = spirv.FAdd %xd0_" << tag << ", %xd1_" << tag
          << " : f32\n"
          << "                %xres_" << tag << " = spirv.FMul %xsum_" << tag << ", %eig_f : f32\n";
      emit_compact_p2_store_sc(out, tag + "s", dm, "%gidx", "%xres_" + tag);
    } else {
      emit_compact_p2_load_sc(out, tag + "l", dm, "%b1_f32", "%b1_i16", "%gidx", "%xg_" + tag);
      out << "                %xq_" << tag << " = spirv.FMul %xg_" << tag << ", %eig_f : f32\n";
      b208::emit_pack_dup_16(out, tag + "d", dm, "%xq_" + tag, "%xdup_" + tag);
      out << "                %xd00_" << tag << " = spirv.AccessChain %b0_i32[%c0, %x_v00] : "
          << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                %xd01_" << tag << " = spirv.AccessChain %b0_i32[%c0, %x_v01] : "
          << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                %xd10_" << tag << " = spirv.AccessChain %b0_i32[%c0, %x_v10] : "
          << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                %xd11_" << tag << " = spirv.AccessChain %b0_i32[%c0, %x_v11] : "
          << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %xd00_" << tag << ", %xdup_" << tag
          << " : i32\n"
          << "                spirv.Store \"StorageBuffer\" %xd01_" << tag << ", %xdup_" << tag
          << " : i32\n"
          << "                spirv.Store \"StorageBuffer\" %xd10_" << tag << ", %xdup_" << tag
          << " : i32\n"
          << "                spirv.Store \"StorageBuffer\" %xd11_" << tag << ", %xdup_" << tag
          << " : i32\n";
    }
    out << "                spirv.Branch ^x_16d\n";
  }
  out << "              ^x_16d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^x_d\n"
      << "            ^x_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ng_done\n"
      // General / bit9 paths
      << "          ^gen_br:\n";

  if (!is_bwd) {
    out << "            %g_ow = spirv.UMod %gidx, %oW : i32\n"
        << "            %g_t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "            %g_oh = spirv.UMod %g_t0, %oH : i32\n"
        << "            %g_t1 = spirv.UDiv %g_t0, %oH : i32\n"
        << "            %g_od = spirv.UMod %g_t1, %oD : i32\n"
        << "            %g_nc = spirv.UDiv %g_t1, %oD : i32\n"
        << "            %ng_ip = spirv.IMul %g_nc, %DHW : i32\n"
        << "            %sd = spirv.UDiv %D, %oD : i32\n"
        << "            %sh = spirv.UDiv %H, %oH : i32\n"
        << "            %sw = spirv.UDiv %W, %oW : i32\n"
        << "            %rd = spirv.UMod %D, %oD : i32\n"
        << "            %rh = spirv.UMod %H, %oH : i32\n"
        << "            %rw = spirv.UMod %W, %oW : i32\n"
        << "            %r0 = spirv.BitwiseOr %rd, %rh : i32\n"
        << "            %r1 = spirv.BitwiseOr %r0, %rw : i32\n"
        << "            %div_ok = spirv.IEqual %r1, %c0 : i32\n"
        << "            %swm3 = spirv.BitwiseAnd %sw, %c3 : i32\n"
        << "            %sw4 = spirv.IEqual %swm3, %c0 : i32\n"
        << "            %div_w4 = spirv.LogicalAnd %div_ok, %sw4 : i1\n"
        << "            %swq = spirv.ShiftRightLogical %sw, %c2 : i32, i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %div_w4, ^af_dw4, ^af_arb\n"
        // Fast uniform exact-divisible sw%4==0 path (0 per-axis UDiv, coalesced v4f/v2i loads!)
        << "            ^af_dw4:\n"
        << "              %d_ds = spirv.IMul %g_od, %sd : i32\n"
        << "              %d_de = spirv.IAdd %d_ds, %sd : i32\n"
        << "              %d_hs = spirv.IMul %g_oh, %sh : i32\n"
        << "              %d_he = spirv.IAdd %d_hs, %sh : i32\n"
        << "              %d_wq = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "              %d_hwq = spirv.ShiftRightLogical %HW, %c2 : i32, i32\n"
        << "              %d_ipq = spirv.ShiftRightLogical %ng_ip, %c2 : i32, i32\n"
        << "              %d_wsq = spirv.IMul %g_ow, %swq : i32\n"
        << "              %d_weq = spirv.IAdd %d_wsq, %swq : i32\n"
        << "              %d_c0 = spirv.IMul %sd, %sh : i32\n"
        << "              %d_cnt = spirv.IMul %d_c0, %sw : i32\n"
        << "              %d_cf = spirv.ConvertUToF %d_cnt : i32 to f32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^afd_f32, ^afd_16\n";
    auto emit_af3_dw4_dt = [&](int dm, const std::string& tag) {
      out << "                spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "                spirv.Store \"Function\" %v_k, %d_ds : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^" << tag << "_kh\n"
          << "                ^" << tag << "_kh:\n"
          << "                  %id_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                  %klt_" << tag << " = spirv.ULessThan %id_" << tag
          << ", %d_de : i32\n"
          << "                  spirv.BranchConditional %klt_" << tag << ", ^" << tag << "_kb, ^"
          << tag << "_ke\n"
          << "                ^" << tag << "_kb:\n"
          << "                  %dp_" << tag << " = spirv.IMul %id_" << tag << ", %d_hwq : i32\n"
          << "                  %db_" << tag << " = spirv.IAdd %d_ipq, %dp_" << tag << " : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %d_hs : i32\n"
          << "                  spirv.mlir.loop {\n"
          << "                    spirv.Branch ^" << tag << "_ih\n"
          << "                  ^" << tag << "_ih:\n"
          << "                    %ih_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                    %ilt_" << tag << " = spirv.ULessThan %ih_" << tag
          << ", %d_he : i32\n"
          << "                    spirv.BranchConditional %ilt_" << tag << ", ^" << tag << "_ib, ^"
          << tag << "_ie\n"
          << "                  ^" << tag << "_ib:\n"
          << "                    %hp_" << tag << " = spirv.IMul %ih_" << tag << ", %d_wq : i32\n"
          << "                    %rb_" << tag << " = spirv.IAdd %db_" << tag << ", %hp_" << tag
          << " : i32\n"
          << "                    spirv.Store \"Function\" %v_j, %d_wsq : i32\n"
          << "                    spirv.mlir.loop {\n"
          << "                      spirv.Branch ^" << tag << "_jh\n"
          << "                    ^" << tag << "_jh:\n"
          << "                      %iw_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                      %jlt_" << tag << " = spirv.ULessThan %iw_" << tag
          << ", %d_weq : i32\n"
          << "                      spirv.BranchConditional %jlt_" << tag << ", ^" << tag
          << "_jb, ^" << tag << "_je\n"
          << "                    ^" << tag << "_jb:\n"
          << "                      %el_" << tag << " = spirv.IAdd %rb_" << tag << ", %iw_" << tag
          << " : i32\n";
      if (dm == 0) {
        out << "                      %vp_" << tag << " = spirv.AccessChain %b1_v4f[%c0, %el_"
            << tag << "] : " << sbV4F32
            << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                      %vx_" << tag << " = spirv.Load \"StorageBuffer\" %vp_" << tag
            << " : vector<4xf32>\n"
            << "                      %x0_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[0 : i32] : vector<4xf32>\n"
            << "                      %x1_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[1 : i32] : vector<4xf32>\n"
            << "                      %x2_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[2 : i32] : vector<4xf32>\n"
            << "                      %x3_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[3 : i32] : vector<4xf32>\n";
      } else {
        out << "                      %vp_" << tag << " = spirv.AccessChain %b1_v2i[%c0, %el_"
            << tag << "] : " << sbV2I32
            << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                      %vx_" << tag << " = spirv.Load \"StorageBuffer\" %vp_" << tag
            << " : vector<2xi32>\n"
            << "                      %w0_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[0 : i32] : vector<2xi32>\n"
            << "                      %w1_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[1 : i32] : vector<2xi32>\n";
        b206::emit_unpack_word_16(out, tag + "u0", dm, "%w0_" + tag, "%x0_" + tag, "%x1_" + tag);
        b206::emit_unpack_word_16(out, tag + "u1", dm, "%w1_" + tag, "%x2_" + tag, "%x3_" + tag);
      }
      out << "                      %s01_" << tag << " = spirv.FAdd %x0_" << tag << ", %x1_" << tag
          << " : f32\n"
          << "                      %s23_" << tag << " = spirv.FAdd %x2_" << tag << ", %x3_" << tag
          << " : f32\n"
          << "                      %s03_" << tag << " = spirv.FAdd %s01_" << tag << ", %s23_"
          << tag << " : f32\n"
          << "                      %a0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                      %a1_" << tag << " = spirv.FAdd %a0_" << tag << ", %s03_" << tag
          << " : f32\n"
          << "                      spirv.Store \"Function\" %v_acc, %a1_" << tag << " : f32\n"
          << "                      spirv.Branch ^" << tag << "_jc\n"
          << "                    ^" << tag << "_jc:\n"
          << "                      %iwn_" << tag << " = spirv.IAdd %iw_" << tag << ", %c1 : i32\n"
          << "                      spirv.Store \"Function\" %v_j, %iwn_" << tag << " : i32\n"
          << "                      spirv.Branch ^" << tag << "_jh\n"
          << "                    ^" << tag << "_je:\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.Branch ^" << tag << "_ic\n"
          << "                  ^" << tag << "_ic:\n"
          << "                    %ihn_" << tag << " = spirv.IAdd %ih_" << tag << ", %c1 : i32\n"
          << "                    spirv.Store \"Function\" %v_i, %ihn_" << tag << " : i32\n"
          << "                    spirv.Branch ^" << tag << "_ih\n"
          << "                  ^" << tag << "_ie:\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^" << tag << "_kc\n"
          << "                ^" << tag << "_kc:\n"
          << "                  %idn_" << tag << " = spirv.IAdd %id_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_k, %idn_" << tag << " : i32\n"
          << "                  spirv.Branch ^" << tag << "_kh\n"
          << "                ^" << tag << "_ke:\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %sm_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                %fin_" << tag << " = spirv.FDiv %sm_" << tag << ", %d_cf : f32\n";
      emit_compact_p2_store_sc(out, tag + "s", dm, "%gidx", "%fin_" + tag);
    };
    out << "              ^afd_f32:\n";
    emit_af3_dw4_dt(0, "afd32");
    out << "                spirv.Branch ^afd_d\n"
        << "              ^afd_16:\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_bf, ^afd_bf, ^afd_f16\n"
        << "                ^afd_bf:\n";
    emit_af3_dw4_dt(1, "afdbf");
    out << "                  spirv.Branch ^afd_16d\n"
        << "                ^afd_f16:\n";
    emit_af3_dw4_dt(2, "afd16");
    out << "                  spirv.Branch ^afd_16d\n"
        << "                ^afd_16d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^afd_d\n"
        << "              ^afd_d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^af_all_d\n"
        << "            ^af_arb:\n";
    b208::emit_adap_win(out, "afd", "%g_od", "%D", "%oD", "%ds", "%de");
    b208::emit_adap_win(out, "afh", "%g_oh", "%H", "%oH", "%hs", "%he");
    b208::emit_adap_win(out, "afw", "%g_ow", "%W", "%oW", "%ws", "%we");
    out << "            %dd = spirv.ISub %de, %ds : i32\n"
        << "            %dh = spirv.ISub %he, %hs : i32\n"
        << "            %dw = spirv.ISub %we, %ws : i32\n"
        << "            %cnt0 = spirv.IMul %dd, %dh : i32\n"
        << "            %cnt = spirv.IMul %cnt0, %dw : i32\n"
        << "            %cnz = spirv.UGreaterThan %cnt, %c0 : i32\n"
        << "            %csf = spirv.Select %cnz, %cnt, %c1 : i1, i32\n"
        << "            %cf = spirv.ConvertUToF %csf : i32 to f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^af_f32, ^af_16\n";
    auto emit_af3_dt = [&](int dm, const std::string& tag) {
      out << "              spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "              spirv.Store \"Function\" %v_k, %ds : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_kh\n"
          << "              ^" << tag << "_kh:\n"
          << "                %id_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                %klt_" << tag << " = spirv.ULessThan %id_" << tag << ", %de : i32\n"
          << "                spirv.BranchConditional %klt_" << tag << ", ^" << tag << "_kb, ^"
          << tag << "_ke\n"
          << "              ^" << tag << "_kb:\n"
          << "                %dp_" << tag << " = spirv.IMul %id_" << tag << ", %HW : i32\n"
          << "                %db_" << tag << " = spirv.IAdd %ng_ip, %dp_" << tag << " : i32\n"
          << "                spirv.Store \"Function\" %v_i, %hs : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^" << tag << "_ih\n"
          << "                ^" << tag << "_ih:\n"
          << "                  %ih_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                  %ilt_" << tag << " = spirv.ULessThan %ih_" << tag << ", %he : i32\n"
          << "                  spirv.BranchConditional %ilt_" << tag << ", ^" << tag << "_ib, ^"
          << tag << "_ie\n"
          << "                ^" << tag << "_ib:\n"
          << "                  %hp_" << tag << " = spirv.IMul %ih_" << tag << ", %W : i32\n"
          << "                  %rb_" << tag << " = spirv.IAdd %db_" << tag << ", %hp_" << tag
          << " : i32\n"
          << "                  spirv.Store \"Function\" %v_j, %ws : i32\n"
          << "                  spirv.mlir.loop {\n"
          << "                    spirv.Branch ^" << tag << "_jh\n"
          << "                  ^" << tag << "_jh:\n"
          << "                    %iw_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                    %jlt_" << tag << " = spirv.ULessThan %iw_" << tag
          << ", %we : i32\n"
          << "                    spirv.BranchConditional %jlt_" << tag << ", ^" << tag << "_jb, ^"
          << tag << "_je\n"
          << "                  ^" << tag << "_jb:\n"
          << "                    %el_" << tag << " = spirv.IAdd %rb_" << tag << ", %iw_" << tag
          << " : i32\n";
      emit_compact_p2_load_sc(out, tag, dm, "%b1_f32", "%b1_i16", "%el_" + tag, "%vl_" + tag);
      out << "                    %a0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                    %a1_" << tag << " = spirv.FAdd %a0_" << tag << ", %vl_" << tag
          << " : f32\n"
          << "                    spirv.Store \"Function\" %v_acc, %a1_" << tag << " : f32\n"
          << "                    spirv.Branch ^" << tag << "_jc\n"
          << "                  ^" << tag << "_jc:\n"
          << "                    %iwn_" << tag << " = spirv.IAdd %iw_" << tag << ", %c1 : i32\n"
          << "                    spirv.Store \"Function\" %v_j, %iwn_" << tag << " : i32\n"
          << "                    spirv.Branch ^" << tag << "_jh\n"
          << "                  ^" << tag << "_je:\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^" << tag << "_ic\n"
          << "                ^" << tag << "_ic:\n"
          << "                  %ihn_" << tag << " = spirv.IAdd %ih_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %ihn_" << tag << " : i32\n"
          << "                  spirv.Branch ^" << tag << "_ih\n"
          << "                ^" << tag << "_ie:\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^" << tag << "_kc\n"
          << "              ^" << tag << "_kc:\n"
          << "                %idn_" << tag << " = spirv.IAdd %id_" << tag << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_k, %idn_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_kh\n"
          << "              ^" << tag << "_ke:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              %sm_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "              %q_" << tag << " = spirv.FDiv %sm_" << tag << ", %cf : f32\n"
          << "              %fin_" << tag << " = spirv.Select %cnz, %q_" << tag
          << ", %z_f : i1, f32\n";
      emit_compact_p2_store_sc(out, tag + "s", dm, "%gidx", "%fin_" + tag);
    };
    out << "            ^af_f32:\n";
    emit_af3_dt(0, "af32");
    out << "              spirv.Branch ^af_d\n"
        << "            ^af_16:\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^af_bf, ^af_f16\n"
        << "              ^af_bf:\n";
    emit_af3_dt(1, "afbf");
    out << "                spirv.Branch ^af_16d\n"
        << "              ^af_f16:\n";
    emit_af3_dt(2, "af16");
    out << "                spirv.Branch ^af_16d\n"
        << "              ^af_16d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^af_d\n"
        << "            ^af_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "              spirv.Branch ^af_all_d\n"
        << "            ^af_all_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  } else {
    // Non-2x2x2 Backward: Fast Path 3 (bit9=0x200 W%4==0 hoisted-d/h vec4) vs General
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_w4, ^bw4_br, ^b1x_br\n"
        << "            ^bw4_br:\n"
        << "              %w4_wq = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "              %w4_ok = spirv.INotEqual %w4_wq, %c0 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %w4_ok, ^bw4_go, ^bw4_e\n"
        << "              ^bw4_go:\n"
        << "                %w4_t = spirv.UMod %gidx, %w4_wq : i32\n"
        << "                %w4_t0 = spirv.UDiv %gidx, %w4_wq : i32\n"
        << "                %w4_ih = spirv.UMod %w4_t0, %H : i32\n"
        << "                %w4_t1 = spirv.UDiv %w4_t0, %H : i32\n"
        << "                %w4_id = spirv.UMod %w4_t1, %D : i32\n"
        << "                %w4_nc = spirv.UDiv %w4_t1, %D : i32\n"
        << "                %w4_iw0 = spirv.ShiftLeftLogical %w4_t, %c2 : i32, i32\n"
        << "                %w4_op = spirv.IMul %w4_nc, %oDHW : i32\n"
        << "                %sd = spirv.UDiv %D, %oD : i32\n"
        << "                %sh = spirv.UDiv %H, %oH : i32\n"
        << "                %sw = spirv.UDiv %W, %oW : i32\n"
        << "                %rd = spirv.UMod %D, %oD : i32\n"
        << "                %rh = spirv.UMod %H, %oH : i32\n"
        << "                %rw = spirv.UMod %W, %oW : i32\n"
        << "                %r0 = spirv.BitwiseOr %rd, %rh : i32\n"
        << "                %r1 = spirv.BitwiseOr %r0, %rw : i32\n"
        << "                %div_ok = spirv.IEqual %r1, %c0 : i32\n"
        << "                %swm3 = spirv.BitwiseAnd %sw, %c3 : i32\n"
        << "                %sw4 = spirv.IEqual %swm3, %c0 : i32\n"
        << "                %div_w4 = spirv.LogicalAnd %div_ok, %sw4 : i1\n"
        << "                %swq = spirv.ShiftRightLogical %sw, %c2 : i32, i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %div_w4, ^bw4_div, ^bw4_arb\n"
        // Exact-divisible sw%4==0 zero-loop broadcast backward (1 load, 1 div, 1 v4f/v2i store!)
        << "                ^bw4_div:\n"
        << "                  %dv_od = spirv.UDiv %w4_id, %sd : i32\n"
        << "                  %dv_oh = spirv.UDiv %w4_ih, %sh : i32\n"
        << "                  %dv_ow = spirv.UDiv %w4_t, %swq : i32\n"
        << "                  %dv_dp = spirv.IMul %dv_od, %oHW : i32\n"
        << "                  %dv_hp = spirv.IMul %dv_oh, %oW : i32\n"
        << "                  %dv_b0 = spirv.IAdd %w4_op, %dv_dp : i32\n"
        << "                  %dv_b1 = spirv.IAdd %dv_b0, %dv_hp : i32\n"
        << "                  %dv_oi = spirv.IAdd %dv_b1, %dv_ow : i32\n"
        << "                  %dv_c0 = spirv.IMul %sd, %sh : i32\n"
        << "                  %dv_cnt = spirv.IMul %dv_c0, %sw : i32\n"
        << "                  %dv_cf = spirv.ConvertUToF %dv_cnt : i32 to f32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %dt_f32, ^bwdv_f32, ^bwdv_16\n"
        << "                  ^bwdv_f32:\n";
    emit_compact_p2_load_sc(out, "bwdv32", 0, "%b1_f32", "%b1_i16", "%dv_oi", "%dv_g32");
    out << "                    %dv_q32 = spirv.FDiv %dv_g32, %dv_cf : f32\n"
        << "                    %dv_v4 = spirv.CompositeConstruct %dv_q32, %dv_q32, %dv_q32, %dv_q32 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                    %dv_dp32 = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %dv_dp32, %dv_v4 : vector<4xf32>\n"
        << "                    spirv.Branch ^bwdv_d\n"
        << "                  ^bwdv_16:\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %dt_bf, ^bwdv_bf, ^bwdv_f16\n";
    for (int dm = 1; dm <= 2; ++dm) {
      const std::string tag = (dm == 1) ? "bwdvbf" : "bwdv16";
      out << "                    ^" << (dm == 1 ? "bwdv_bf" : "bwdv_f16") << ":\n";
      emit_compact_p2_load_sc(out, tag, dm, "%b1_f32", "%b1_i16", "%dv_oi", "%dv_g_" + tag);
      out << "                      %dv_q_" << tag << " = spirv.FDiv %dv_g_" << tag
          << ", %dv_cf : f32\n";
      b208::emit_pack_dup_16(out, tag, dm, "%dv_q_" + tag, "%dv_pk_" + tag);
      out << "                      %dv_v2_" << tag << " = spirv.CompositeConstruct %dv_pk_" << tag
          << ", %dv_pk_" << tag << " : (i32, i32) -> vector<2xi32>\n"
          << "                      %dv_dp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
          << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                      spirv.Store \"StorageBuffer\" %dv_dp_" << tag << ", %dv_v2_"
          << tag << " : vector<2xi32>\n"
          << "                      spirv.Branch ^bwdv_16d\n";
    }
    out << "                    ^bwdv_16d:\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^bwdv_d\n"
        << "                  ^bwdv_d:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^bw4_div_d\n"
        << "                ^bw4_arb:\n";
    b208::emit_adap_rev(out, "w4d", "%w4_id", "%oD", "%D", "%c1", "%w4_ods", "%w4_ode");
    b208::emit_adap_rev(out, "w4h", "%w4_ih", "%oH", "%H", "%c1", "%w4_ohs", "%w4_ohe");
    b208::emit_adap_rev(out, "w4w", "%w4_iw0", "%oW", "%W", "%c4", "%w4_ows", "%w4_owe");
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_f32, ^bw4_f32, ^bw4_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "w432" : (dm == 1 ? "w4bf" : "w416");
      if (dm == 0) {
        out << "                ^bw4_f32:\n";
      } else if (dm == 1) {
        out << "                ^bw4_16:\n"
            << "                  spirv.mlir.selection {\n"
            << "                    spirv.BranchConditional %dt_bf, ^bw4_bf, ^bw4_f16\n"
            << "                  ^bw4_bf:\n";
      } else {
        out << "                  ^bw4_f16:\n";
      }
      for (int q = 0; q < 4; ++q) {
        out << "                    spirv.Store \"Function\" %v_a" << q << ", %z_f : f32\n";
      }
      out << "                    spirv.Store \"Function\" %v_k, %w4_ods : i32\n"
          << "                    spirv.mlir.loop control(DontUnroll) {\n"
          << "                      spirv.Branch ^kh_" << tag << "\n"
          << "                    ^kh_" << tag << ":\n"
          << "                      %od_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                      %klt_" << tag << " = spirv.ULessThan %od_" << tag
          << ", %w4_ode : i32\n"
          << "                      spirv.BranchConditional %klt_" << tag << ", ^kb_" << tag
          << ", ^ke_" << tag << "\n"
          << "                    ^kb_" << tag << ":\n";
      b208::emit_adap_win(out, tag + "wd", "%od_" + tag, "%D", "%oD", "%ds_" + tag, "%de_" + tag);
      out << "                      %kd_" << tag << " = spirv.ISub %de_" << tag << ", %ds_" << tag
          << " : i32\n"
          << "                      %odp_" << tag << " = spirv.IMul %od_" << tag << ", %oHW : i32\n"
          << "                      %odb_" << tag << " = spirv.IAdd %w4_op, %odp_" << tag
          << " : i32\n"
          << "                      spirv.Store \"Function\" %v_i, %w4_ohs : i32\n"
          << "                      spirv.mlir.loop control(DontUnroll) {\n"
          << "                        spirv.Branch ^ih_" << tag << "\n"
          << "                      ^ih_" << tag << ":\n"
          << "                        %oh_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                        %ilt_" << tag << " = spirv.ULessThan %oh_" << tag
          << ", %w4_ohe : i32\n"
          << "                        spirv.BranchConditional %ilt_" << tag << ", ^ib_" << tag
          << ", ^ie_" << tag << "\n"
          << "                      ^ib_" << tag << ":\n";
      b208::emit_adap_win(out, tag + "wh", "%oh_" + tag, "%H", "%oH", "%hs_" + tag, "%he_" + tag);
      out << "                        %kh_" << tag << " = spirv.ISub %he_" << tag << ", %hs_" << tag
          << " : i32\n"
          << "                        %kdh_" << tag << " = spirv.IMul %kd_" << tag << ", %kh_"
          << tag << " : i32\n"
          << "                        %ohp_" << tag << " = spirv.IMul %oh_" << tag
          << ", %oW : i32\n"
          << "                        %orb_" << tag << " = spirv.IAdd %odb_" << tag << ", %ohp_"
          << tag << " : i32\n"
          << "                        spirv.Store \"Function\" %v_j, %w4_ows : i32\n"
          << "                        spirv.mlir.loop {\n"
          << "                          spirv.Branch ^jh_" << tag << "\n"
          << "                        ^jh_" << tag << ":\n"
          << "                          %ow_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                          %jlt_" << tag << " = spirv.ULessThan %ow_" << tag
          << ", %w4_owe : i32\n"
          << "                          spirv.BranchConditional %jlt_" << tag << ", ^jb_" << tag
          << ", ^je_" << tag << "\n"
          << "                        ^jb_" << tag << ":\n";
      b208::emit_adap_win(out, tag + "ww", "%ow_" + tag, "%W", "%oW", "%ws_" + tag, "%we_" + tag);
      out << "                          %kw_" << tag << " = spirv.ISub %we_" << tag << ", %ws_" << tag
          << " : i32\n"
          << "                          %cnt_" << tag << " = spirv.IMul %kdh_" << tag << ", %kw_"
          << tag << " : i32\n"
          << "                          %cz_" << tag << " = spirv.IEqual %cnt_" << tag
          << ", %c0 : i32\n"
          << "                          %cs_" << tag << " = spirv.Select %cz_" << tag
          << ", %c1, %cnt_" << tag << " : i1, i32\n"
          << "                          %cf_" << tag << " = spirv.ConvertUToF %cs_" << tag
          << " : i32 to f32\n"
          << "                          %oi_" << tag << " = spirv.IAdd %orb_" << tag << ", %ow_"
          << tag << " : i32\n";
      emit_compact_p2_load_sc(out, tag + "go", dm, "%b1_f32", "%b1_i16", "%oi_" + tag,
                              "%go_" + tag);
      out << "                          %gq_" << tag << " = spirv.FDiv %go_" << tag << ", %cf_"
          << tag << " : f32\n"
          << "                          %gv_" << tag << " = spirv.Select %cz_" << tag
          << ", %z_f, %gq_" << tag << " : i1, f32\n";
      for (int q = 0; q < 4; ++q) {
        const std::string qs = tag + "_" + std::to_string(q);
        if (q == 0) {
          out << "                          %iw_" << qs << " = spirv.IAdd %w4_iw0, %c0 : i32\n";
        } else {
          out << "                          %iw_" << qs << " = spirv.IAdd %w4_iw0, %c" << q
              << " : i32\n";
        }
        out << "                          %dl_" << qs << " = spirv.ISub %iw_" << qs << ", %ws_"
            << tag << " : i32\n"
            << "                          %in_" << qs << " = spirv.ULessThan %dl_" << qs
            << ", %kw_" << tag << " : i32\n"
            << "                          %ad_" << qs << " = spirv.Select %in_" << qs << ", %gv_"
            << tag << ", %z_f : i1, f32\n"
            << "                          %ap_" << qs << " = spirv.Load \"Function\" %v_a" << q
            << " : f32\n"
            << "                          %an_" << qs << " = spirv.FAdd %ap_" << qs << ", %ad_"
            << qs << " : f32\n"
            << "                          spirv.Store \"Function\" %v_a" << q << ", %an_" << qs
            << " : f32\n";
      }
      out << "                          spirv.Branch ^jc_" << tag << "\n"
          << "                        ^jc_" << tag << ":\n"
          << "                          %own_" << tag << " = spirv.IAdd %ow_" << tag
          << ", %c1 : i32\n"
          << "                          spirv.Store \"Function\" %v_j, %own_" << tag << " : i32\n"
          << "                          spirv.Branch ^jh_" << tag << "\n"
          << "                        ^je_" << tag << ":\n"
          << "                          spirv.mlir.merge\n"
          << "                        }\n"
          << "                        spirv.Branch ^ic_" << tag << "\n"
          << "                      ^ic_" << tag << ":\n"
          << "                        %ohn_" << tag << " = spirv.IAdd %oh_" << tag
          << ", %c1 : i32\n"
          << "                        spirv.Store \"Function\" %v_i, %ohn_" << tag << " : i32\n"
          << "                        spirv.Branch ^ih_" << tag << "\n"
          << "                      ^ie_" << tag << ":\n"
          << "                        spirv.mlir.merge\n"
          << "                      }\n"
          << "                      spirv.Branch ^kc_" << tag << "\n"
          << "                    ^kc_" << tag << ":\n"
          << "                      %odn_" << tag << " = spirv.IAdd %od_" << tag << ", %c1 : i32\n"
          << "                      spirv.Store \"Function\" %v_k, %odn_" << tag << " : i32\n"
          << "                      spirv.Branch ^kh_" << tag << "\n"
          << "                    ^ke_" << tag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n";
      for (int q = 0; q < 4; ++q) {
        out << "                    %r" << q << "_" << tag << " = spirv.Load \"Function\" %v_a" << q
            << " : f32\n";
      }
      if (dm == 0) {
        out << "                    %rv_" << tag << " = spirv.CompositeConstruct %r0_" << tag
            << ", %r1_" << tag << ", %r2_" << tag << ", %r3_" << tag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                    %dp_" << tag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : "
            << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                    spirv.Store \"StorageBuffer\" %dp_" << tag << ", %rv_" << tag
            << " : vector<4xf32>\n"
            << "                    spirv.Branch ^bw4_d\n";
      } else {
        b206::emit_pack2_16(out, tag + "a", dm, "%r0_" + tag, "%r1_" + tag, "%pk0_" + tag);
        b206::emit_pack2_16(out, tag + "b", dm, "%r2_" + tag, "%r3_" + tag, "%pk1_" + tag);
        out << "                    %rv_" << tag << " = spirv.CompositeConstruct %pk0_" << tag
            << ", %pk1_" << tag << " : (i32, i32) -> vector<2xi32>\n"
            << "                    %dp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
            << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                    spirv.Store \"StorageBuffer\" %dp_" << tag << ", %rv_" << tag
            << " : vector<2xi32>\n"
            << "                    spirv.Branch ^bw4_16d\n";
        if (dm == 2) {
          out << "                  ^bw4_16d:\n"
              << "                    spirv.mlir.merge\n"
              << "                  }\n"
              << "                  spirv.Branch ^bw4_d\n";
        }
      }
    }
    out << "                ^bw4_d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                  spirv.Branch ^bw4_div_d\n"
        << "                ^bw4_div_d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^bw4_e\n"
        << "              ^bw4_e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^bg_md\n"
        // General scalar 3D backward (0 atomics, hoisted dt!)
        << "            ^b1x_br:\n"
        << "              %g_iw = spirv.UMod %gidx, %W : i32\n"
        << "              %g_t0 = spirv.UDiv %gidx, %W : i32\n"
        << "              %g_ih = spirv.UMod %g_t0, %H : i32\n"
        << "              %g_t1 = spirv.UDiv %g_t0, %H : i32\n"
        << "              %g_id = spirv.UMod %g_t1, %D : i32\n"
        << "              %g_nc = spirv.UDiv %g_t1, %D : i32\n"
        << "              %ng_op = spirv.IMul %g_nc, %oDHW : i32\n";
    b208::emit_adap_rev(out, "abd", "%g_id", "%oD", "%D", "%c1", "%ods", "%ode");
    b208::emit_adap_rev(out, "abh", "%g_ih", "%oH", "%H", "%c1", "%ohs", "%ohe");
    b208::emit_adap_rev(out, "abw", "%g_iw", "%oW", "%W", "%c1", "%ows", "%owe");
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^ab_f32, ^ab_16\n";
    auto emit_ab3_dt = [&](int dm, const std::string& tag) {
      out << "                spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "                spirv.Store \"Function\" %v_k, %ods : i32\n"
          << "                spirv.mlir.loop control(DontUnroll) {\n"
          << "                  spirv.Branch ^" << tag << "_kh\n"
          << "                ^" << tag << "_kh:\n"
          << "                  %od_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                  %klt_" << tag << " = spirv.ULessThan %od_" << tag << ", %ode : i32\n"
          << "                  spirv.BranchConditional %klt_" << tag << ", ^" << tag << "_kb, ^"
          << tag << "_ke\n"
          << "                ^" << tag << "_kb:\n";
      b208::emit_adap_win(out, tag + "wd", "%od_" + tag, "%D", "%oD", "%ds_" + tag, "%de_" + tag);
      out << "                  %kd_" << tag << " = spirv.ISub %de_" << tag << ", %ds_" << tag
          << " : i32\n"
          << "                  %odp_" << tag << " = spirv.IMul %od_" << tag << ", %oHW : i32\n"
          << "                  %odb_" << tag << " = spirv.IAdd %ng_op, %odp_" << tag << " : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %ohs : i32\n"
          << "                  spirv.mlir.loop control(DontUnroll) {\n"
          << "                    spirv.Branch ^" << tag << "_ih\n"
          << "                  ^" << tag << "_ih:\n"
          << "                    %oh_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                    %ilt_" << tag << " = spirv.ULessThan %oh_" << tag
          << ", %ohe : i32\n"
          << "                    spirv.BranchConditional %ilt_" << tag << ", ^" << tag << "_ib, ^"
          << tag << "_ie\n"
          << "                  ^" << tag << "_ib:\n";
      b208::emit_adap_win(out, tag + "wh", "%oh_" + tag, "%H", "%oH", "%hs_" + tag, "%he_" + tag);
      out << "                    %kh_" << tag << " = spirv.ISub %he_" << tag << ", %hs_" << tag
          << " : i32\n"
          << "                    %kdh_" << tag << " = spirv.IMul %kd_" << tag << ", %kh_" << tag
          << " : i32\n"
          << "                    %ohp_" << tag << " = spirv.IMul %oh_" << tag << ", %oW : i32\n"
          << "                    %orb_" << tag << " = spirv.IAdd %odb_" << tag << ", %ohp_" << tag
          << " : i32\n"
          << "                    spirv.Store \"Function\" %v_j, %ows : i32\n"
          << "                    spirv.mlir.loop {\n"
          << "                      spirv.Branch ^" << tag << "_jh\n"
          << "                    ^" << tag << "_jh:\n"
          << "                      %ow_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                      %jlt_" << tag << " = spirv.ULessThan %ow_" << tag
          << ", %owe : i32\n"
          << "                      spirv.BranchConditional %jlt_" << tag << ", ^" << tag << "_jb, ^"
          << tag << "_je\n"
          << "                    ^" << tag << "_jb:\n";
      b208::emit_adap_win(out, tag + "ww", "%ow_" + tag, "%W", "%oW", "%ws_" + tag, "%we_" + tag);
      out << "                      %kw_" << tag << " = spirv.ISub %we_" << tag << ", %ws_" << tag
          << " : i32\n"
          << "                      %cnt_" << tag << " = spirv.IMul %kdh_" << tag << ", %kw_" << tag
          << " : i32\n"
          << "                      %cz_" << tag << " = spirv.IEqual %cnt_" << tag << ", %c0 : i32\n"
          << "                      %cs_" << tag << " = spirv.Select %cz_" << tag << ", %c1, %cnt_"
          << tag << " : i1, i32\n"
          << "                      %cf_" << tag << " = spirv.ConvertUToF %cs_" << tag
          << " : i32 to f32\n"
          << "                      %oi_" << tag << " = spirv.IAdd %orb_" << tag << ", %ow_" << tag
          << " : i32\n";
      emit_compact_p2_load_sc(out, tag, dm, "%b1_f32", "%b1_i16", "%oi_" + tag, "%go_" + tag);
      out << "                      %gq_" << tag << " = spirv.FDiv %go_" << tag << ", %cf_" << tag
          << " : f32\n"
          << "                      %gv_" << tag << " = spirv.Select %cz_" << tag << ", %z_f, %gq_"
          << tag << " : i1, f32\n"
          << "                      %a0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                      %a1_" << tag << " = spirv.FAdd %a0_" << tag << ", %gv_" << tag
          << " : f32\n"
          << "                      spirv.Store \"Function\" %v_acc, %a1_" << tag << " : f32\n"
          << "                      spirv.Branch ^" << tag << "_jc\n"
          << "                    ^" << tag << "_jc:\n"
          << "                      %own_" << tag << " = spirv.IAdd %ow_" << tag << ", %c1 : i32\n"
          << "                      spirv.Store \"Function\" %v_j, %own_" << tag << " : i32\n"
          << "                      spirv.Branch ^" << tag << "_jh\n"
          << "                    ^" << tag << "_je:\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.Branch ^" << tag << "_ic\n"
          << "                  ^" << tag << "_ic:\n"
          << "                    %ohn_" << tag << " = spirv.IAdd %oh_" << tag << ", %c1 : i32\n"
          << "                    spirv.Store \"Function\" %v_i, %ohn_" << tag << " : i32\n"
          << "                    spirv.Branch ^" << tag << "_ih\n"
          << "                  ^" << tag << "_ie:\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^" << tag << "_kc\n"
          << "                ^" << tag << "_kc:\n"
          << "                  %odn_" << tag << " = spirv.IAdd %od_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_k, %odn_" << tag << " : i32\n"
          << "                  spirv.Branch ^" << tag << "_kh\n"
          << "                ^" << tag << "_ke:\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %fin_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
      emit_compact_p2_store_sc(out, tag + "s", dm, "%gidx", "%fin_" + tag);
    };
    out << "              ^ab_f32:\n";
    emit_ab3_dt(0, "ab32");
    out << "                spirv.Branch ^ab_d\n"
        << "              ^ab_16:\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_bf, ^ab_bf, ^ab_f16\n"
        << "                ^ab_bf:\n";
    emit_ab3_dt(1, "abbf");
    out << "                  spirv.Branch ^ab_16d\n"
        << "                ^ab_f16:\n";
    emit_ab3_dt(2, "ab16");
    out << "                  spirv.Branch ^ab_16d\n"
        << "                ^ab_16d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ab_d\n"
        << "              ^ab_d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^bg_md\n"
        << "            ^bg_md:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }

  out << "            spirv.Branch ^ng_done\n"
      << "          ^ng_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ng_end\n"
      << "        ^ng_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mode_done\n"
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
      << "@arg0_f32, @arg0_i16, "
      << (is_bwd ? "@arg0_i32, @arg0_v2f, @arg0_v4f, @arg0_v2i, @arg0_v4i, @arg1_f32, @arg1_i16, "
                 : "@arg1_f32, @arg1_i16, @arg1_i32, @arg1_v2f, @arg1_v4f, @arg1_v2i, @arg1_v4i, ")
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels 3 & 4: metaflux_general_adap_maxpool3d_{fwd,bwd} (modes 33/34)
// =============================================================================
std::string build_b208_adap_maxpool3d_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbI32Arr =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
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
      << (!is_bwd ? "GroupNonUniform, GroupNonUniformShuffle, " : "")
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n";
  if (!is_bwd) {
    out << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << sbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg2_v2f bind(0, 2) {non_writable} : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << sbV4I32 << "\n";
  } else {
    out << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << sbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg0_v2f bind(0, 0) : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << sbV4I32 << "\n"
        << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n";
  }
  for (int i = 3; i < 9; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << (!is_bwd ? "    %v_maxidx = spirv.Variable : !spirv.ptr<i32, Function>\n" : "")
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n";
  if (is_bwd) {
    for (int q = 0; q < 4; ++q) {
      out << "    %v_a" << q << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
    }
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
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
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
    out << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
        << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
        << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n"
        << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << sbI32Arr << "\n"
        << "    %b2_v2f = spirv.mlir.addressof @arg2_v2f : " << sbV2F32 << "\n"
        << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << sbV4F32 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n"
        << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << sbV4I32 << "\n";
  } else {
    out << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << sbI32Arr << "\n"
        << "    %b0_v2f = spirv.mlir.addressof @arg0_v2f : " << sbV2F32 << "\n"
        << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << sbV4F32 << "\n"
        << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n"
        << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << sbV4I32 << "\n"
        << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
        << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n";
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
      << "    %d_ok = spirv.LogicalAnd %ok3, %ok2 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %d_ok, ^go_all, ^end_all\n"
      << "    ^go_all:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %gap_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %gap_b = spirv.BitwiseAnd %gap_sh, %c1 : i32\n"
      << "      %is_gap = spirv.INotEqual %gap_b, %c0 : i32\n"
      << "      %f2x_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %f2x_b = spirv.BitwiseAnd %f2x_sh, %c1 : i32\n"
      << "      %is_2x = spirv.INotEqual %f2x_b, %c0 : i32\n"
      << "      %fw4_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %fw4_b = spirv.BitwiseAnd %fw4_sh, %c1 : i32\n"
      << "      %is_w4 = spirv.INotEqual %fw4_b, %c0 : i32\n"
      << "      %HW = spirv.IMul %H, %W : i32\n"
      << "      %DHW = spirv.IMul %D, %HW : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n"
      << "      %oDHW = spirv.IMul %oD, %oHW : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_gap, ^gap_br, ^nongap_br\n"
      // Fast Path 1: Global MaxPool3d (oD==1 && oH==1 && oW==1), 16 lanes/ch, 8 ch/WG!
      << "      ^gap_br:\n"
      << "        %g_lane = spirv.BitwiseAnd %tid, %c15 : i32\n"
      << "        %g_sub = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n"
      << "        %g_cb = spirv.ShiftLeftLogical %wid, %c3 : i32, i32\n"
      << "        %g_ch = spirv.IAdd %g_cb, %g_sub : i32\n"
      << "        %g_ok = spirv.ULessThan %g_ch, %total_items : i32\n"
      << "        %g_m3 = spirv.BitwiseAnd %DHW, %c3 : i32\n"
      << "        %g_al4 = spirv.IEqual %g_m3, %c0 : i32\n"
      << "        %g_q4 = spirv.ShiftRightLogical %DHW, %c2 : i32, i32\n"
      << "        %g_m7 = spirv.BitwiseAnd %DHW, %c7 : i32\n"
      << "        %g_al8 = spirv.IEqual %g_m7, %c0 : i32\n"
      << "        %g_q8 = spirv.ShiftRightLogical %DHW, %c3 : i32, i32\n";

  if (!is_bwd) {
    out << "        %g_ip = spirv.IMul %g_ch, %DHW : i32\n"
        << "        %g_v4 = spirv.IMul %g_ch, %g_q4 : i32\n"
        << "        %g_v8 = spirv.IMul %g_ch, %g_q8 : i32\n"
        << "        spirv.Store \"Function\" %v_acc, %neginf_f : f32\n"
        << "        spirv.Store \"Function\" %v_maxidx, %c_m1 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %g_ok, ^gf_go, ^gf_goe\n"
        << "        ^gf_go:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gf_f32, ^gf_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "gf32" : (dm == 1 ? "gfbf" : "gf16");
      const char* const al_cond = (dm == 0) ? "%g_al4" : "%g_al8";
      const char* const q_lim = (dm == 0) ? "%g_q4" : "%g_q8";
      const char* const vp_base = (dm == 0) ? "%g_v4" : "%g_v8";
      const char* const b_sh = (dm == 0) ? "%c2" : "%c3";
      if (dm == 0) {
        out << "          ^gf_f32:\n";
      } else if (dm == 1) {
        out << "          ^gf_16:\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %dt_bf, ^gf_bf, ^gf_f16\n"
            << "            ^gf_bf:\n";
      } else {
        out << "            ^gf_f16:\n";
      }
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional " << al_cond << ", ^" << tag << "_v, ^" << tag
          << "_s\n"
          << "            ^" << tag << "_v:\n"
          << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_vlh\n"
          << "              ^" << tag << "_vlh:\n"
          << "                %gi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %gl_" << tag << " = spirv.ULessThan %gi_" << tag << ", " << q_lim
          << " : i32\n"
          << "                spirv.BranchConditional %gl_" << tag << ", ^" << tag << "_vlb, ^"
          << tag << "_vle\n"
          << "              ^" << tag << "_vlb:\n"
          << "                %gv_" << tag << " = spirv.IAdd " << vp_base << ", %gi_" << tag
          << " : i32\n"
          << "                %gb_" << tag << " = spirv.ShiftLeftLogical %gi_" << tag << ", "
          << b_sh << " : i32, i32\n"
          << "                %cv0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                %ci0_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      std::string cv = "%cv0_" + tag, ci = "%ci0_" + tag;
      if (dm == 0) {
        out << "                %gp_" << tag << " = spirv.AccessChain %b2_v4f[%c0, %gv_" << tag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                %vx_" << tag << " = spirv.Load \"StorageBuffer\" %gp_" << tag
            << " : vector<4xf32>\n";
        for (int k = 0; k < 4; ++k) {
          const std::string ks = tag + "_v" + std::to_string(k);
          out << "                %xv_" << ks << " = spirv.CompositeExtract %vx_" << tag << "[" << k
              << " : i32] : vector<4xf32>\n"
              << "                %ix_" << ks << " = spirv.IAdd %gb_" << tag << ", %c" << k
              << " : i32\n";
          b208::emit_seq_max_upd(out, ks, "%xv_" + ks, "%ix_" + ks, cv, ci, k == 0);
        }
      } else {
        // 16B v4i = 8 x 16b elements per lane per iteration; word-by-word -> low VGPRs!
        out << "                %gp_" << tag << " = spirv.AccessChain %b2_v4i[%c0, %gv_" << tag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "                %vx_" << tag << " = spirv.Load \"StorageBuffer\" %gp_" << tag
            << " : vector<4xi32>\n";
        for (int w = 0; w < 4; ++w) {
          const std::string wt = tag + "_w" + std::to_string(w);
          out << "                %uw_" << wt << " = spirv.CompositeExtract %vx_" << tag << "[" << w
              << " : i32] : vector<4xi32>\n";
          b206::emit_unpack_word_16(out, wt, dm, "%uw_" + wt, "%u0_" + wt, "%u1_" + wt);
          out << "                %i0_" << wt << " = spirv.IAdd %gb_" << tag << ", %c" << (2 * w)
              << " : i32\n"
              << "                %i1_" << wt << " = spirv.IAdd %gb_" << tag << ", %c"
              << (2 * w + 1) << " : i32\n";
          b208::emit_seq_max_upd(out, wt + "a", "%u0_" + wt, "%i0_" + wt, cv, ci, w == 0);
          b208::emit_seq_max_upd(out, wt + "b", "%u1_" + wt, "%i1_" + wt, cv, ci, false);
        }
      }
      out << "                spirv.Store \"Function\" %v_acc, " << cv << " : f32\n"
          << "                spirv.Store \"Function\" %v_maxidx, " << ci << " : i32\n"
          << "                spirv.Branch ^" << tag << "_vlc\n"
          << "              ^" << tag << "_vlc:\n"
          << "                %gin_" << tag << " = spirv.IAdd %gi_" << tag << ", %c16 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %gin_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_vlh\n"
          << "              ^" << tag << "_vle:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^" << tag << "_d\n"
          << "            ^" << tag << "_s:\n"
          << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_slh\n"
          << "              ^" << tag << "_slh:\n"
          << "                %sgi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %sgl_" << tag << " = spirv.ULessThan %sgi_" << tag << ", %DHW : i32\n"
          << "                spirv.BranchConditional %sgl_" << tag << ", ^" << tag << "_slb, ^"
          << tag << "_sle\n"
          << "              ^" << tag << "_slb:\n"
          << "                %sge_" << tag << " = spirv.IAdd %g_ip, %sgi_" << tag << " : i32\n";
      emit_compact_p2_load_sc(out, tag + "sc", dm, "%b2_f32", "%b2_i16", "%sge_" + tag,
                              "%sxv_" + tag);
      out << "                %scv_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                %sci_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      std::string scv = "%scv_" + tag, sci = "%sci_" + tag;
      b208::emit_seq_max_upd(out, tag + "_s", "%sxv_" + tag, "%sgi_" + tag, scv, sci, true);
      out << "                spirv.Store \"Function\" %v_acc, " << scv << " : f32\n"
          << "                spirv.Store \"Function\" %v_maxidx, " << sci << " : i32\n"
          << "                spirv.Branch ^" << tag << "_slc\n"
          << "              ^" << tag << "_slc:\n"
          << "                %sgin_" << tag << " = spirv.IAdd %sgi_" << tag << ", %c16 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %sgin_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_slh\n"
          << "              ^" << tag << "_sle:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^" << tag << "_d\n"
          << "            ^" << tag << "_d:\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
      if (dm == 0) {
        out << "            spirv.Branch ^gf_dt_d\n";
      } else if (dm == 1) {
        out << "              spirv.Branch ^gf_16_d\n";
      } else {
        out << "              spirv.Branch ^gf_16_d\n"
            << "            ^gf_16_d:\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            spirv.Branch ^gf_dt_d\n";
      }
    }
    out << "          ^gf_dt_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^gf_goe\n"
        << "        ^gf_goe:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        // Exact total-order ShuffleXor reduction across 16 lanes (masks 8, 4, 2, 1)!
        << "        %grv_0 = spirv.Load \"Function\" %v_acc : f32\n"
        << "        %gri_0 = spirv.Load \"Function\" %v_maxidx : i32\n";
    const char* const rmasks[4] = {"%c8", "%c4", "%c2", "%c1"};
    for (int rs = 0; rs < 4; ++rs) {
      const std::string c = std::to_string(rs), n = std::to_string(rs + 1);
      out << "        %gpv_" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %grv_" << c
          << ", " << rmasks[rs] << " : f32, i32\n"
          << "        %gpi_" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %gri_" << c
          << ", " << rmasks[rs] << " : i32, i32\n"
          << "        %gaok_" << c << " = spirv.SGreaterThanEqual %gri_" << c << ", %c0 : i32\n"
          << "        %gbok_" << c << " = spirv.SGreaterThanEqual %gpi_" << c << ", %c0 : i32\n"
          << "        %gnbo_" << c << " = spirv.LogicalNot %gbok_" << c << " : i1\n"
          << "        %gan_" << c << " = spirv.FUnordNotEqual %grv_" << c << ", %grv_" << c
          << " : f32\n"
          << "        %gbn_" << c << " = spirv.FUnordNotEqual %gpv_" << c << ", %gpv_" << c
          << " : f32\n"
          << "        %gnbn_" << c << " = spirv.LogicalNot %gbn_" << c << " : i1\n"
          << "        %gbnan_" << c << " = spirv.LogicalAnd %gan_" << c << ", %gbn_" << c
          << " : i1\n"
          << "        %gaeq_" << c << " = spirv.FOrdEqual %grv_" << c << ", %gpv_" << c
          << " : f32\n"
          << "        %gtie_" << c << " = spirv.LogicalOr %gbnan_" << c << ", %gaeq_" << c
          << " : i1\n"
          << "        %gagt_" << c << " = spirv.FOrdGreaterThan %grv_" << c << ", %gpv_" << c
          << " : f32\n"
          << "        %gilt_" << c << " = spirv.ULessThan %gri_" << c << ", %gpi_" << c << " : i32\n"
          << "        %ga1_" << c << " = spirv.LogicalAnd %gan_" << c << ", %gnbn_" << c << " : i1\n"
          << "        %ga2_" << c << " = spirv.LogicalAnd %gnbn_" << c << ", %gagt_" << c << " : i1\n"
          << "        %ga3_" << c << " = spirv.LogicalAnd %gtie_" << c << ", %gilt_" << c << " : i1\n"
          << "        %ga12_" << c << " = spirv.LogicalOr %ga1_" << c << ", %ga2_" << c << " : i1\n"
          << "        %gabt_" << c << " = spirv.LogicalOr %ga12_" << c << ", %ga3_" << c << " : i1\n"
          << "        %gp0_" << c << " = spirv.LogicalAnd %gaok_" << c << ", %gabt_" << c
          << " : i1\n"
          << "        %gpka_" << c << " = spirv.LogicalOr %gnbo_" << c << ", %gp0_" << c << " : i1\n"
          << "        %grv_" << n << " = spirv.Select %gpka_" << c << ", %grv_" << c << ", %gpv_"
          << c << " : i1, f32\n"
          << "        %gri_" << n << " = spirv.Select %gpka_" << c << ", %gri_" << c << ", %gpi_"
          << c << " : i1, i32\n";
    }
    out << "        %gl0 = spirv.IEqual %g_lane, %c0 : i32\n"
        << "        %gwok = spirv.LogicalAnd %gl0, %g_ok : i1\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %gwok, ^g_st, ^g_ste\n"
        << "        ^g_st:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gst_f32, ^gst_16\n"
        << "          ^gst_f32:\n";
    emit_compact_p2_store_sc(out, "gst32", 0, "%g_ch", "%grv_4");
    out << "            spirv.Branch ^gst_d\n"
        << "          ^gst_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^gst_bf, ^gst_f16\n"
        << "            ^gst_bf:\n";
    emit_compact_p2_store_sc(out, "gstbf", 1, "%g_ch", "%grv_4");
    out << "              spirv.Branch ^gst_16d\n"
        << "            ^gst_f16:\n";
    emit_compact_p2_store_sc(out, "gst16", 2, "%g_ch", "%grv_4");
    out << "              spirv.Branch ^gst_16d\n"
        << "            ^gst_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gst_d\n"
        << "          ^gst_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %ghi = spirv.ShiftRightArithmetic %gri_4, %c31 : i32, i32\n"
        << "          %giv = spirv.CompositeConstruct %gri_4, %ghi : (i32, i32) -> vector<2xi32>\n"
        << "          %gip = spirv.AccessChain %b1_v2i[%c0, %g_ch] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "          spirv.Store \"StorageBuffer\" %gip, %giv : vector<2xi32>\n"
        << "          spirv.Branch ^g_ste\n"
        << "        ^g_ste:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n"
        // Non-GAP fwd (Fast Path 2: exact 2x2x2 vs General)
        << "      ^nongap_br:\n"
        << "        %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %in_b, ^ng_go, ^ng_end\n"
        << "        ^ng_go:\n"
        << "          %ow = spirv.UMod %gidx, %oW : i32\n"
        << "          %t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "          %oh = spirv.UMod %t0, %oH : i32\n"
        << "          %t1 = spirv.UDiv %t0, %oH : i32\n"
        << "          %od = spirv.UMod %t1, %oD : i32\n"
        << "          %nc = spirv.UDiv %t1, %oD : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_2x, ^f2x_br, ^gen_br\n"
        // Fast Path 2: Exact 2x2x2 (D==2*oD, H==2*oH, W==2*oW), 0 loops, slice-by-slice low VGPR!
        << "          ^f2x_br:\n"
        << "            %f2_id0 = spirv.ShiftLeftLogical %od, %c1 : i32, i32\n"
        << "            %f2_ih0 = spirv.ShiftLeftLogical %oh, %c1 : i32, i32\n"
        << "            %f2_iw0 = spirv.ShiftLeftLogical %ow, %c1 : i32, i32\n"
        << "            %f2_dhw = spirv.IMul %f2_id0, %HW : i32\n"
        << "            %f2_hw = spirv.IMul %f2_ih0, %W : i32\n"
        << "            %f2_dh = spirv.IAdd %f2_dhw, %f2_hw : i32\n"
        << "            %f2_i000 = spirv.IAdd %f2_dh, %f2_iw0 : i32\n"
        << "            %f2_i001 = spirv.IAdd %f2_i000, %c1 : i32\n"
        << "            %f2_i010 = spirv.IAdd %f2_i000, %W : i32\n"
        << "            %f2_i011 = spirv.IAdd %f2_i010, %c1 : i32\n"
        << "            %f2_i100 = spirv.IAdd %f2_i000, %HW : i32\n"
        << "            %f2_i101 = spirv.IAdd %f2_i100, %c1 : i32\n"
        << "            %f2_i110 = spirv.IAdd %f2_i100, %W : i32\n"
        << "            %f2_i111 = spirv.IAdd %f2_i110, %c1 : i32\n"
        << "            %f2_hp = spirv.IMul %H, %oW : i32\n"
        << "            %f2_p0 = spirv.IMul %nc, %D : i32\n"
        << "            %f2_p1 = spirv.IAdd %f2_p0, %f2_id0 : i32\n"
        << "            %f2_p2 = spirv.IMul %f2_p1, %H : i32\n"
        << "            %f2_p3 = spirv.IAdd %f2_p2, %f2_ih0 : i32\n"
        << "            %f2_p4 = spirv.IMul %f2_p3, %oW : i32\n"
        << "            %f2_r00 = spirv.IAdd %f2_p4, %ow : i32\n"
        << "            %f2_r01 = spirv.IAdd %f2_r00, %oW : i32\n"
        << "            %f2_r10 = spirv.IAdd %f2_r00, %f2_hp : i32\n"
        << "            %f2_r11 = spirv.IAdd %f2_r10, %oW : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^f2_f32, ^f2_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "f232" : (dm == 1 ? "f2bf" : "f216");
      if (dm == 0) {
        out << "            ^f2_f32:\n";
      } else if (dm == 1) {
        out << "            ^f2_16:\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %dt_bf, ^f2_bf, ^f2_f16\n"
            << "              ^f2_bf:\n";
      } else {
        out << "              ^f2_f16:\n";
      }
      const char* const r_ssas[4] = {"%f2_r00", "%f2_r01", "%f2_r10", "%f2_r11"};
      const char* const i_ssas[8] = {"%f2_i000", "%f2_i001", "%f2_i010", "%f2_i011",
                                     "%f2_i100", "%f2_i101", "%f2_i110", "%f2_i111"};
      std::string cv, ci;
      for (int q = 0; q < 4; ++q) {
        const std::string qt = tag + "_r" + std::to_string(q);
        const std::string v0 = "%v0_" + qt, v1 = "%v1_" + qt;
        if (dm == 0) {
          out << "              %p_" << qt << " = spirv.AccessChain %b2_v2f[%c0, " << r_ssas[q]
              << "] : " << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
              << "              %q_" << qt << " = spirv.Load \"StorageBuffer\" %p_" << qt
              << " : vector<2xf32>\n"
              << "              " << v0 << " = spirv.CompositeExtract %q_" << qt
              << "[0 : i32] : vector<2xf32>\n"
              << "              " << v1 << " = spirv.CompositeExtract %q_" << qt
              << "[1 : i32] : vector<2xf32>\n";
        } else {
          out << "              %p_" << qt << " = spirv.AccessChain %b2_i32[%c0, " << r_ssas[q]
              << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
              << "              %q_" << qt << " = spirv.Load \"StorageBuffer\" %p_" << qt << " : i32\n";
          b206::emit_unpack_word_16(out, qt, dm, "%q_" + qt, v0, v1);
        }
        if (q == 0) {
          cv = v0;
          ci = i_ssas[0];
          b208::emit_seq_max_upd(out, qt + "b", v1, i_ssas[1], cv, ci, false);
        } else {
          b208::emit_seq_max_upd(out, qt + "a", v0, i_ssas[2 * q], cv, ci, false);
          b208::emit_seq_max_upd(out, qt + "b", v1, i_ssas[2 * q + 1], cv, ci, false);
        }
      }
      emit_compact_p2_store_sc(out, tag + "st", dm, "%gidx", cv);
      out << "              %hi_" << tag << " = spirv.ShiftRightArithmetic " << ci
          << ", %c31 : i32, i32\n"
          << "              %iv_" << tag << " = spirv.CompositeConstruct " << ci << ", %hi_" << tag
          << " : (i32, i32) -> vector<2xi32>\n"
          << "              %ip_" << tag << " = spirv.AccessChain %b1_v2i[%c0, %gidx] : " << sbV2I32
          << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %ip_" << tag << ", %iv_" << tag
          << " : vector<2xi32>\n";
      if (dm == 0) {
        out << "              spirv.Branch ^f2_d\n";
      } else if (dm == 1) {
        out << "                spirv.Branch ^f2_16d\n";
      } else {
        out << "                spirv.Branch ^f2_16d\n"
            << "              ^f2_16d:\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^f2_d\n";
      }
    }
    out << "            ^f2_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ng_md\n"
        // General AdaptiveMaxPool3d fwd (fast uniform div_w4 + hoisted-dt general!)
        << "          ^gen_br:\n"
        << "            %ip = spirv.IMul %nc, %DHW : i32\n"
        << "            %sd = spirv.UDiv %D, %oD : i32\n"
        << "            %sh = spirv.UDiv %H, %oH : i32\n"
        << "            %sw = spirv.UDiv %W, %oW : i32\n"
        << "            %rd = spirv.UMod %D, %oD : i32\n"
        << "            %rh = spirv.UMod %H, %oH : i32\n"
        << "            %rw = spirv.UMod %W, %oW : i32\n"
        << "            %r0 = spirv.BitwiseOr %rd, %rh : i32\n"
        << "            %r1 = spirv.BitwiseOr %r0, %rw : i32\n"
        << "            %div_ok = spirv.IEqual %r1, %c0 : i32\n"
        << "            %swm3 = spirv.BitwiseAnd %sw, %c3 : i32\n"
        << "            %sw4 = spirv.IEqual %swm3, %c0 : i32\n"
        << "            %div_w4 = spirv.LogicalAnd %div_ok, %sw4 : i1\n"
        << "            %swq = spirv.ShiftRightLogical %sw, %c2 : i32, i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %div_w4, ^mf_dw4, ^mf_arb\n"
        << "            ^mf_dw4:\n"
        << "              %d_ds = spirv.IMul %od, %sd : i32\n"
        << "              %d_de = spirv.IAdd %d_ds, %sd : i32\n"
        << "              %d_hs = spirv.IMul %oh, %sh : i32\n"
        << "              %d_he = spirv.IAdd %d_hs, %sh : i32\n"
        << "              %d_wq = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "              %d_hwq = spirv.ShiftRightLogical %HW, %c2 : i32, i32\n"
        << "              %d_ipq = spirv.ShiftRightLogical %ip, %c2 : i32, i32\n"
        << "              %d_wsq = spirv.IMul %ow, %swq : i32\n"
        << "              %d_weq = spirv.IAdd %d_wsq, %swq : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^mfd_f32, ^mfd_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "mfd32" : (dm == 1 ? "mfdbf" : "mfd16");
      if (dm == 0) {
        out << "              ^mfd_f32:\n";
      } else if (dm == 1) {
        out << "              ^mfd_16:\n"
            << "                spirv.mlir.selection {\n"
            << "                  spirv.BranchConditional %dt_bf, ^mfd_bf, ^mfd_f16\n"
            << "                ^mfd_bf:\n";
      } else {
        out << "                ^mfd_f16:\n";
      }
      out << "                spirv.Store \"Function\" %v_acc, %neginf_f : f32\n"
          << "                spirv.Store \"Function\" %v_maxidx, %c_m1 : i32\n"
          << "                spirv.Store \"Function\" %v_k, %d_ds : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^kh_" << tag << "\n"
          << "                ^kh_" << tag << ":\n"
          << "                  %id_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                  %klt_" << tag << " = spirv.ULessThan %id_" << tag
          << ", %d_de : i32\n"
          << "                  spirv.BranchConditional %klt_" << tag << ", ^kb_" << tag << ", ^ke_"
          << tag << "\n"
          << "                ^kb_" << tag << ":\n"
          << "                  %dpq_" << tag << " = spirv.IMul %id_" << tag << ", %d_hwq : i32\n"
          << "                  %dbq_" << tag << " = spirv.IAdd %d_ipq, %dpq_" << tag << " : i32\n"
          << "                  %dp_" << tag << " = spirv.IMul %id_" << tag << ", %HW : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %d_hs : i32\n"
          << "                  spirv.mlir.loop {\n"
          << "                    spirv.Branch ^ih_" << tag << "\n"
          << "                  ^ih_" << tag << ":\n"
          << "                    %ih_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                    %ilt_" << tag << " = spirv.ULessThan %ih_" << tag
          << ", %d_he : i32\n"
          << "                    spirv.BranchConditional %ilt_" << tag << ", ^ib_" << tag
          << ", ^ie_" << tag << "\n"
          << "                  ^ib_" << tag << ":\n"
          << "                    %hpq_" << tag << " = spirv.IMul %ih_" << tag << ", %d_wq : i32\n"
          << "                    %rbq_" << tag << " = spirv.IAdd %dbq_" << tag << ", %hpq_" << tag
          << " : i32\n"
          << "                    %hp_" << tag << " = spirv.IMul %ih_" << tag << ", %W : i32\n"
          << "                    %dh_" << tag << " = spirv.IAdd %dp_" << tag << ", %hp_" << tag
          << " : i32\n"
          << "                    spirv.Store \"Function\" %v_j, %d_wsq : i32\n"
          << "                    spirv.mlir.loop {\n"
          << "                      spirv.Branch ^jh_" << tag << "\n"
          << "                    ^jh_" << tag << ":\n"
          << "                      %iwq_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                      %jlt_" << tag << " = spirv.ULessThan %iwq_" << tag
          << ", %d_weq : i32\n"
          << "                      spirv.BranchConditional %jlt_" << tag << ", ^jb_" << tag
          << ", ^je_" << tag << "\n"
          << "                    ^jb_" << tag << ":\n"
          << "                      %elq_" << tag << " = spirv.IAdd %rbq_" << tag << ", %iwq_"
          << tag << " : i32\n"
          << "                      %iw0_" << tag << " = spirv.ShiftLeftLogical %iwq_" << tag
          << ", %c2 : i32, i32\n"
          << "                      %ixb_" << tag << " = spirv.IAdd %dh_" << tag << ", %iw0_" << tag
          << " : i32\n";
      std::string xv[4];
      for (int q = 0; q < 4; ++q) xv[q] = "%x" + std::to_string(q) + "_" + tag;
      if (dm == 0) {
        out << "                      %vp_" << tag << " = spirv.AccessChain %b2_v4f[%c0, %elq_"
            << tag << "] : " << sbV4F32
            << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                      %vx_" << tag << " = spirv.Load \"StorageBuffer\" %vp_" << tag
            << " : vector<4xf32>\n";
        for (int q = 0; q < 4; ++q) {
          out << "                      " << xv[q] << " = spirv.CompositeExtract %vx_" << tag << "["
              << q << " : i32] : vector<4xf32>\n";
        }
      } else {
        out << "                      %vp_" << tag << " = spirv.AccessChain %b2_v2i[%c0, %elq_"
            << tag << "] : " << sbV2I32
            << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                      %vx_" << tag << " = spirv.Load \"StorageBuffer\" %vp_" << tag
            << " : vector<2xi32>\n"
            << "                      %w0_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[0 : i32] : vector<2xi32>\n"
            << "                      %w1_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[1 : i32] : vector<2xi32>\n";
        b206::emit_unpack_word_16(out, tag + "u0", dm, "%w0_" + tag, xv[0], xv[1]);
        b206::emit_unpack_word_16(out, tag + "u1", dm, "%w1_" + tag, xv[2], xv[3]);
      }
      out << "                      %cm_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                      %ci_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      std::string cv = "%cm_" + tag, ci = "%ci_" + tag;
      for (int q = 0; q < 4; ++q) {
        const std::string qs = tag + "_q" + std::to_string(q);
        out << "                      %ix_" << qs << " = spirv.IAdd %ixb_" << tag << ", %c" << q
            << " : i32\n";
        b208::emit_seq_max_upd(out, qs, xv[q], "%ix_" + qs, cv, ci, q == 0);
      }
      out << "                      spirv.Store \"Function\" %v_acc, " << cv << " : f32\n"
          << "                      spirv.Store \"Function\" %v_maxidx, " << ci << " : i32\n"
          << "                      spirv.Branch ^jc_" << tag << "\n"
          << "                    ^jc_" << tag << ":\n"
          << "                      %iwn_" << tag << " = spirv.IAdd %iwq_" << tag << ", %c1 : i32\n"
          << "                      spirv.Store \"Function\" %v_j, %iwn_" << tag << " : i32\n"
          << "                      spirv.Branch ^jh_" << tag << "\n"
          << "                    ^je_" << tag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.Branch ^ic_" << tag << "\n"
          << "                  ^ic_" << tag << ":\n"
          << "                    %ihn_" << tag << " = spirv.IAdd %ih_" << tag << ", %c1 : i32\n"
          << "                    spirv.Store \"Function\" %v_i, %ihn_" << tag << " : i32\n"
          << "                    spirv.Branch ^ih_" << tag << "\n"
          << "                  ^ie_" << tag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^kc_" << tag << "\n"
          << "                ^kc_" << tag << ":\n"
          << "                  %idn_" << tag << " = spirv.IAdd %id_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_k, %idn_" << tag << " : i32\n"
          << "                  spirv.Branch ^kh_" << tag << "\n"
          << "                ^ke_" << tag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %fm_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                %fi_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      emit_compact_p2_store_sc(out, tag + "st", dm, "%gidx", "%fm_" + tag);
      out << "                %fhi_" << tag << " = spirv.ShiftRightArithmetic %fi_" << tag
          << ", %c31 : i32, i32\n"
          << "                %iv_" << tag << " = spirv.CompositeConstruct %fi_" << tag << ", %fhi_"
          << tag << " : (i32, i32) -> vector<2xi32>\n"
          << "                %ip_" << tag << " = spirv.AccessChain %b1_v2i[%c0, %gidx] : "
          << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %ip_" << tag << ", %iv_" << tag
          << " : vector<2xi32>\n";
      if (dm == 0) {
        out << "                spirv.Branch ^mfd_d\n";
      } else if (dm == 1) {
        out << "                  spirv.Branch ^mfd_16d\n";
      } else {
        out << "                  spirv.Branch ^mfd_16d\n"
            << "                ^mfd_16d:\n"
            << "                  spirv.mlir.merge\n"
            << "                }\n"
            << "                spirv.Branch ^mfd_d\n";
      }
    }
    out << "              ^mfd_d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^mf_all_d\n"
        << "            ^mf_arb:\n";
    b208::emit_adap_win(out, "mfd", "%od", "%D", "%oD", "%ds", "%de");
    b208::emit_adap_win(out, "mfh", "%oh", "%H", "%oH", "%hs", "%he");
    b208::emit_adap_win(out, "mfw", "%ow", "%W", "%oW", "%ws", "%we");
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^gn_f32, ^gn_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "gn32" : (dm == 1 ? "gnbf" : "gn16");
      if (dm == 0) {
        out << "            ^gn_f32:\n";
      } else if (dm == 1) {
        out << "            ^gn_16:\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %dt_bf, ^gn_bf, ^gn_f16\n"
            << "              ^gn_bf:\n";
      } else {
        out << "              ^gn_f16:\n";
      }
      out << "              spirv.Store \"Function\" %v_acc, %neginf_f : f32\n"
          << "              spirv.Store \"Function\" %v_maxidx, %c_m1 : i32\n"
          << "              spirv.Store \"Function\" %v_k, %ds : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^kh_" << tag << "\n"
          << "              ^kh_" << tag << ":\n"
          << "                %id_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                %klt_" << tag << " = spirv.ULessThan %id_" << tag << ", %de : i32\n"
          << "                spirv.BranchConditional %klt_" << tag << ", ^kb_" << tag << ", ^ke_"
          << tag << "\n"
          << "              ^kb_" << tag << ":\n"
          << "                %dp_" << tag << " = spirv.IMul %id_" << tag << ", %HW : i32\n"
          << "                %db_" << tag << " = spirv.IAdd %ip, %dp_" << tag << " : i32\n"
          << "                spirv.Store \"Function\" %v_i, %hs : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^ih_" << tag << "\n"
          << "                ^ih_" << tag << ":\n"
          << "                  %ih_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                  %ilt_" << tag << " = spirv.ULessThan %ih_" << tag << ", %he : i32\n"
          << "                  spirv.BranchConditional %ilt_" << tag << ", ^ib_" << tag << ", ^ie_"
          << tag << "\n"
          << "                ^ib_" << tag << ":\n"
          << "                  %hp_" << tag << " = spirv.IMul %ih_" << tag << ", %W : i32\n"
          << "                  %dh_" << tag << " = spirv.IAdd %dp_" << tag << ", %hp_" << tag
          << " : i32\n"
          << "                  %rb_" << tag << " = spirv.IAdd %db_" << tag << ", %hp_" << tag
          << " : i32\n"
          << "                  spirv.Store \"Function\" %v_j, %ws : i32\n"
          << "                  spirv.mlir.loop {\n"
          << "                    spirv.Branch ^jh_" << tag << "\n"
          << "                  ^jh_" << tag << ":\n"
          << "                    %iw_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                    %jlt_" << tag << " = spirv.ULessThan %iw_" << tag
          << ", %we : i32\n"
          << "                    spirv.BranchConditional %jlt_" << tag << ", ^jb_" << tag
          << ", ^je_" << tag << "\n"
          << "                  ^jb_" << tag << ":\n"
          << "                    %el_" << tag << " = spirv.IAdd %rb_" << tag << ", %iw_" << tag
          << " : i32\n";
      emit_compact_p2_load_sc(out, tag + "ld", dm, "%b2_f32", "%b2_i16", "%el_" + tag,
                              "%vl_" + tag);
      out << "                    %cm_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                    %ci_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n"
          << "                    %ix_" << tag << " = spirv.IAdd %dh_" << tag << ", %iw_" << tag
          << " : i32\n";
      std::string cv = "%cm_" + tag, ci = "%ci_" + tag;
      b208::emit_seq_max_upd(out, tag + "_u", "%vl_" + tag, "%ix_" + tag, cv, ci, true);
      out << "                    spirv.Store \"Function\" %v_acc, " << cv << " : f32\n"
          << "                    spirv.Store \"Function\" %v_maxidx, " << ci << " : i32\n"
          << "                    spirv.Branch ^jc_" << tag << "\n"
          << "                  ^jc_" << tag << ":\n"
          << "                    %iwn_" << tag << " = spirv.IAdd %iw_" << tag << ", %c1 : i32\n"
          << "                    spirv.Store \"Function\" %v_j, %iwn_" << tag << " : i32\n"
          << "                    spirv.Branch ^jh_" << tag << "\n"
          << "                  ^je_" << tag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^ic_" << tag << "\n"
          << "                ^ic_" << tag << ":\n"
          << "                  %ihn_" << tag << " = spirv.IAdd %ih_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %ihn_" << tag << " : i32\n"
          << "                  spirv.Branch ^ih_" << tag << "\n"
          << "                ^ie_" << tag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^kc_" << tag << "\n"
          << "              ^kc_" << tag << ":\n"
          << "                %idn_" << tag << " = spirv.IAdd %id_" << tag << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_k, %idn_" << tag << " : i32\n"
          << "                spirv.Branch ^kh_" << tag << "\n"
          << "              ^ke_" << tag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              %fm_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "              %fi_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      emit_compact_p2_store_sc(out, tag + "st", dm, "%gidx", "%fm_" + tag);
      out << "              %fhi_" << tag << " = spirv.ShiftRightArithmetic %fi_" << tag
          << ", %c31 : i32, i32\n"
          << "              %iv_" << tag << " = spirv.CompositeConstruct %fi_" << tag << ", %fhi_"
          << tag << " : (i32, i32) -> vector<2xi32>\n"
          << "              %ip_" << tag << " = spirv.AccessChain %b1_v2i[%c0, %gidx] : " << sbV2I32
          << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %ip_" << tag << ", %iv_" << tag
          << " : vector<2xi32>\n";
      if (dm == 0) {
        out << "              spirv.Branch ^gn_d\n";
      } else if (dm == 1) {
        out << "                spirv.Branch ^gn_16d\n";
      } else {
        out << "                spirv.Branch ^gn_16d\n"
            << "              ^gn_16d:\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^gn_d\n";
      }
    }
    out << "            ^gn_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "              spirv.Branch ^mf_all_d\n"
        << "            ^mf_all_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ng_md\n"
        << "          ^ng_md:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^ng_end\n"
        << "        ^ng_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n";
  } else {
    // Backward Fast Path 1: GAP (oD==1 && oH==1 && oW==1, 16 lanes/ch, unified raw 16b v4i!)
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %g_ok, ^gb_go, ^gb_end\n"
        << "        ^gb_go:\n"
        << "          %g_op = spirv.IMul %g_ch, %DHW : i32\n"
        << "          %g_v4 = spirv.IMul %g_ch, %g_q4 : i32\n"
        << "          %g_v8 = spirv.IMul %g_ch, %g_q8 : i32\n"
        << "          %g_ip = spirv.AccessChain %b2_v2i[%c0, %g_ch] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "          %g_iv = spirv.Load \"StorageBuffer\" %g_ip : vector<2xi32>\n"
        << "          %g_wlo = spirv.CompositeExtract %g_iv[0 : i32] : vector<2xi32>\n"
        << "          %g_whi = spirv.CompositeExtract %g_iv[1 : i32] : vector<2xi32>\n"
        << "          %g_wok = spirv.IEqual %g_whi, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gb_f32, ^gb_16\n"
        << "          ^gb_f32:\n";
    emit_compact_p2_load_sc(out, "gb32go", 0, "%b1_f32", "%b1_i16", "%g_ch", "%go_gb32");
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %g_al4, ^gb32_v, ^gb32_s\n"
        << "            ^gb32_v:\n"
        << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^gb32_vlh\n"
        << "              ^gb32_vlh:\n"
        << "                %gi32 = spirv.Load \"Function\" %v_i : i32\n"
        << "                %gl32 = spirv.ULessThan %gi32, %g_q4 : i32\n"
        << "                spirv.BranchConditional %gl32, ^gb32_vlb, ^gb32_vle\n"
        << "              ^gb32_vlb:\n"
        << "                %ge32 = spirv.IAdd %g_v4, %gi32 : i32\n"
        << "                %gb32 = spirv.ShiftLeftLogical %gi32, %c2 : i32, i32\n"
        << "                %gd32 = spirv.ISub %g_wlo, %gb32 : i32\n";
    for (int k = 0; k < 4; ++k) {
      out << "                %eq32_" << k << " = spirv.IEqual %gd32, %c" << k << " : i32\n"
          << "                %ht32_" << k << " = spirv.LogicalAnd %g_wok, %eq32_" << k << " : i1\n"
          << "                %ov32_" << k << " = spirv.Select %ht32_" << k
          << ", %go_gb32, %z_f : i1, f32\n";
    }
    out << "                %vec32 = spirv.CompositeConstruct %ov32_0, %ov32_1, %ov32_2, %ov32_3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                %dp32 = spirv.AccessChain %b0_v4f[%c0, %ge32] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %dp32, %vec32 : vector<4xf32>\n"
        << "                spirv.Branch ^gb32_vlc\n"
        << "              ^gb32_vlc:\n"
        << "                %gin32 = spirv.IAdd %gi32, %c16 : i32\n"
        << "                spirv.Store \"Function\" %v_i, %gin32 : i32\n"
        << "                spirv.Branch ^gb32_vlh\n"
        << "              ^gb32_vle:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^gb32_d\n"
        << "            ^gb32_s:\n"
        << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^gb32_slh\n"
        << "              ^gb32_slh:\n"
        << "                %sgi32 = spirv.Load \"Function\" %v_i : i32\n"
        << "                %sgl32 = spirv.ULessThan %sgi32, %DHW : i32\n"
        << "                spirv.BranchConditional %sgl32, ^gb32_slb, ^gb32_sle\n"
        << "              ^gb32_slb:\n"
        << "                %sge32 = spirv.IAdd %g_op, %sgi32 : i32\n"
        << "                %seq32 = spirv.IEqual %sgi32, %g_wlo : i32\n"
        << "                %sht32 = spirv.LogicalAnd %g_wok, %seq32 : i1\n"
        << "                %sov32 = spirv.Select %sht32, %go_gb32, %z_f : i1, f32\n"
        << "                %sdp32 = spirv.AccessChain %b0_f32[%c0, %sge32] : " << sbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %sdp32, %sov32 : f32\n"
        << "                spirv.Branch ^gb32_slc\n"
        << "              ^gb32_slc:\n"
        << "                %sgin32 = spirv.IAdd %sgi32, %c16 : i32\n"
        << "                spirv.Store \"Function\" %v_i, %sgin32 : i32\n"
        << "                spirv.Branch ^gb32_slh\n"
        << "              ^gb32_sle:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^gb32_d\n"
        << "            ^gb32_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gb_dt_d\n"
        // Unified raw 16b (bf16 + f16): 0 conversions, 16B v4i stores when DHW%8==0!
        << "          ^gb_16:\n"
        << "            %gp16 = spirv.AccessChain %b1_i16[%c0, %g_ch] : " << sbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %go16_r = spirv.Load \"StorageBuffer\" %gp16 : i16\n"
        << "            %go16_u = spirv.UConvert %go16_r : i16 to i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %g_al8, ^gb16_v, ^gb16_s\n"
        << "            ^gb16_v:\n"
        << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^gb16_vlh\n"
        << "              ^gb16_vlh:\n"
        << "                %gi16 = spirv.Load \"Function\" %v_i : i32\n"
        << "                %gl16 = spirv.ULessThan %gi16, %g_q8 : i32\n"
        << "                spirv.BranchConditional %gl16, ^gb16_vlb, ^gb16_vle\n"
        << "              ^gb16_vlb:\n"
        << "                %ge16 = spirv.IAdd %g_v8, %gi16 : i32\n"
        << "                %gb16 = spirv.ShiftLeftLogical %gi16, %c3 : i32, i32\n"
        << "                %gd16 = spirv.ISub %g_wlo, %gb16 : i32\n";
    for (int w = 0; w < 4; ++w) {
      out << "                %el16_" << w << " = spirv.IEqual %gd16, %c" << (2 * w) << " : i32\n"
          << "                %eh16_" << w << " = spirv.IEqual %gd16, %c" << (2 * w + 1)
          << " : i32\n"
          << "                %hl16_" << w << " = spirv.LogicalAnd %g_wok, %el16_" << w
          << " : i1\n"
          << "                %hh16_" << w << " = spirv.LogicalAnd %g_wok, %eh16_" << w
          << " : i1\n"
          << "                %pl16_" << w << " = spirv.Select %hl16_" << w
          << ", %go16_u, %c0 : i1, i32\n"
          << "                %ph16_" << w << " = spirv.Select %hh16_" << w
          << ", %go16_u, %c0 : i1, i32\n"
          << "                %ps16_" << w << " = spirv.ShiftLeftLogical %ph16_" << w
          << ", %c16 : i32, i32\n"
          << "                %pk16_" << w << " = spirv.BitwiseOr %pl16_" << w << ", %ps16_" << w
          << " : i32\n";
    }
    out << "                %vec16 = spirv.CompositeConstruct %pk16_0, %pk16_1, %pk16_2, %pk16_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %dp16 = spirv.AccessChain %b0_v4i[%c0, %ge16] : " << sbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %dp16, %vec16 : vector<4xi32>\n"
        << "                spirv.Branch ^gb16_vlc\n"
        << "              ^gb16_vlc:\n"
        << "                %gin16 = spirv.IAdd %gi16, %c16 : i32\n"
        << "                spirv.Store \"Function\" %v_i, %gin16 : i32\n"
        << "                spirv.Branch ^gb16_vlh\n"
        << "              ^gb16_vle:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^gb16_d\n"
        << "            ^gb16_s:\n"
        << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^gb16_slh\n"
        << "              ^gb16_slh:\n"
        << "                %sgi16 = spirv.Load \"Function\" %v_i : i32\n"
        << "                %sgl16 = spirv.ULessThan %sgi16, %DHW : i32\n"
        << "                spirv.BranchConditional %sgl16, ^gb16_slb, ^gb16_sle\n"
        << "              ^gb16_slb:\n"
        << "                %sge16 = spirv.IAdd %g_op, %sgi16 : i32\n"
        << "                %seq16 = spirv.IEqual %sgi16, %g_wlo : i32\n"
        << "                %sht16 = spirv.LogicalAnd %g_wok, %seq16 : i1\n"
        << "                %sov16 = spirv.Select %sht16, %go16_r, %z_i16 : i1, i16\n"
        << "                %sdp16 = spirv.AccessChain %b0_i16[%c0, %sge16] : " << sbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %sdp16, %sov16 : i16\n"
        << "                spirv.Branch ^gb16_slc\n"
        << "              ^gb16_slc:\n"
        << "                %sgin16 = spirv.IAdd %sgi16, %c16 : i32\n"
        << "                spirv.Store \"Function\" %v_i, %sgin16 : i32\n"
        << "                spirv.Branch ^gb16_slh\n"
        << "              ^gb16_sle:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^gb16_d\n"
        << "            ^gb16_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gb_dt_d\n"
        << "          ^gb_dt_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^gb_end\n"
        << "        ^gb_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n"
        // Non-GAP Backward: Fast Path 2 (exact 2x2x2, unified raw 16b!) vs bit9 vs General
        << "      ^nongap_br:\n"
        << "        %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %in_b, ^ng_go, ^ng_end\n"
        << "        ^ng_go:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_2x, ^b2x_br, ^bgen_br\n"
        << "          ^b2x_br:\n"
        << "            %b2_ow = spirv.UMod %gidx, %oW : i32\n"
        << "            %b2_t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "            %b2_oh = spirv.UMod %b2_t0, %oH : i32\n"
        << "            %b2_t1 = spirv.UDiv %b2_t0, %oH : i32\n"
        << "            %b2_od = spirv.UMod %b2_t1, %oD : i32\n"
        << "            %b2_nc = spirv.UDiv %b2_t1, %oD : i32\n"
        << "            %b2_id0 = spirv.ShiftLeftLogical %b2_od, %c1 : i32, i32\n"
        << "            %b2_ih0 = spirv.ShiftLeftLogical %b2_oh, %c1 : i32, i32\n"
        << "            %b2_iw0 = spirv.ShiftLeftLogical %b2_ow, %c1 : i32, i32\n"
        << "            %b2_dhw = spirv.IMul %b2_id0, %HW : i32\n"
        << "            %b2_hw = spirv.IMul %b2_ih0, %W : i32\n"
        << "            %b2_dh = spirv.IAdd %b2_dhw, %b2_hw : i32\n"
        << "            %b2_i000 = spirv.IAdd %b2_dh, %b2_iw0 : i32\n"
        << "            %b2_ip = spirv.AccessChain %b2_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %b2_iv = spirv.Load \"StorageBuffer\" %b2_ip : vector<2xi32>\n"
        << "            %b2_wlo = spirv.CompositeExtract %b2_iv[0 : i32] : vector<2xi32>\n"
        << "            %b2_whi = spirv.CompositeExtract %b2_iv[1 : i32] : vector<2xi32>\n"
        << "            %b2_wok = spirv.IEqual %b2_whi, %c0 : i32\n"
        << "            %b2_d0 = spirv.ISub %b2_wlo, %b2_i000 : i32\n"
        << "            %b2_d01 = spirv.ISub %b2_d0, %W : i32\n"
        << "            %b2_d10 = spirv.ISub %b2_d0, %HW : i32\n"
        << "            %b2_d11 = spirv.ISub %b2_d10, %W : i32\n"
        << "            %b2_hp = spirv.IMul %H, %oW : i32\n"
        << "            %b2_p0 = spirv.IMul %b2_nc, %D : i32\n"
        << "            %b2_p1 = spirv.IAdd %b2_p0, %b2_id0 : i32\n"
        << "            %b2_p2 = spirv.IMul %b2_p1, %H : i32\n"
        << "            %b2_p3 = spirv.IAdd %b2_p2, %b2_ih0 : i32\n"
        << "            %b2_p4 = spirv.IMul %b2_p3, %oW : i32\n"
        << "            %b2_r00 = spirv.IAdd %b2_p4, %b2_ow : i32\n"
        << "            %b2_r01 = spirv.IAdd %b2_r00, %oW : i32\n"
        << "            %b2_r10 = spirv.IAdd %b2_r00, %b2_hp : i32\n"
        << "            %b2_r11 = spirv.IAdd %b2_r10, %oW : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^b2_f32, ^b2_16\n"
        << "            ^b2_f32:\n";
    emit_compact_p2_load_sc(out, "b232go", 0, "%b1_f32", "%b1_i16", "%gidx", "%go_b232");
    const char* const b2_ds[4] = {"%b2_d0", "%b2_d01", "%b2_d10", "%b2_d11"};
    const char* const b2_rs[4] = {"%b2_r00", "%b2_r01", "%b2_r10", "%b2_r11"};
    for (int q = 0; q < 4; ++q) {
      const std::string qt = "b232_q" + std::to_string(q);
      out << "              %e0_" << qt << " = spirv.IEqual " << b2_ds[q] << ", %c0 : i32\n"
          << "              %e1_" << qt << " = spirv.IEqual " << b2_ds[q] << ", %c1 : i32\n"
          << "              %h0_" << qt << " = spirv.LogicalAnd %b2_wok, %e0_" << qt << " : i1\n"
          << "              %h1_" << qt << " = spirv.LogicalAnd %b2_wok, %e1_" << qt << " : i1\n"
          << "              %o0_" << qt << " = spirv.Select %h0_" << qt
          << ", %go_b232, %z_f : i1, f32\n"
          << "              %o1_" << qt << " = spirv.Select %h1_" << qt
          << ", %go_b232, %z_f : i1, f32\n"
          << "              %v_" << qt << " = spirv.CompositeConstruct %o0_" << qt << ", %o1_" << qt
          << " : (f32, f32) -> vector<2xf32>\n"
          << "              %d_" << qt << " = spirv.AccessChain %b0_v2f[%c0, " << b2_rs[q]
          << "] : " << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %d_" << qt << ", %v_" << qt
          << " : vector<2xf32>\n";
    }
    out << "              spirv.Branch ^b2_d\n"
        << "            ^b2_16:\n"
        << "              %b2gp16 = spirv.AccessChain %b1_i16[%c0, %gidx] : " << sbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %b2go16_r = spirv.Load \"StorageBuffer\" %b2gp16 : i16\n"
        << "              %b2go16_u = spirv.UConvert %b2go16_r : i16 to i32\n";
    for (int q = 0; q < 4; ++q) {
      const std::string qt = "b216_q" + std::to_string(q);
      out << "              %e0_" << qt << " = spirv.IEqual " << b2_ds[q] << ", %c0 : i32\n"
          << "              %e1_" << qt << " = spirv.IEqual " << b2_ds[q] << ", %c1 : i32\n"
          << "              %h0_" << qt << " = spirv.LogicalAnd %b2_wok, %e0_" << qt << " : i1\n"
          << "              %h1_" << qt << " = spirv.LogicalAnd %b2_wok, %e1_" << qt << " : i1\n"
          << "              %o0_" << qt << " = spirv.Select %h0_" << qt
          << ", %b2go16_u, %c0 : i1, i32\n"
          << "              %o1_" << qt << " = spirv.Select %h1_" << qt
          << ", %b2go16_u, %c0 : i1, i32\n"
          << "              %s1_" << qt << " = spirv.ShiftLeftLogical %o1_" << qt
          << ", %c16 : i32, i32\n"
          << "              %pk_" << qt << " = spirv.BitwiseOr %o0_" << qt << ", %s1_" << qt
          << " : i32\n"
          << "              %d_" << qt << " = spirv.AccessChain %b0_i32[%c0, " << b2_rs[q]
          << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %d_" << qt << ", %pk_" << qt << " : i32\n";
    }
    out << "              spirv.Branch ^b2_d\n"
        << "            ^b2_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ng_md\n"
        // Non-2x2x2 Backward: Fast Path 3 (bit9=0x200 W%4==0 hoisted-d/h vec4) vs General
        << "          ^bgen_br:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_w4, ^bw4_br, ^b1x_br\n"
        << "            ^bw4_br:\n"
        << "              %w4_wq = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "              %w4_ok = spirv.INotEqual %w4_wq, %c0 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %w4_ok, ^bw4_go, ^bw4_e\n"
        << "              ^bw4_go:\n"
        << "                %w4_t = spirv.UMod %gidx, %w4_wq : i32\n"
        << "                %w4_t0 = spirv.UDiv %gidx, %w4_wq : i32\n"
        << "                %w4_ih = spirv.UMod %w4_t0, %H : i32\n"
        << "                %w4_t1 = spirv.UDiv %w4_t0, %H : i32\n"
        << "                %w4_id = spirv.UMod %w4_t1, %D : i32\n"
        << "                %w4_nc = spirv.UDiv %w4_t1, %D : i32\n"
        << "                %w4_iw0 = spirv.ShiftLeftLogical %w4_t, %c2 : i32, i32\n"
        << "                %w4_op = spirv.IMul %w4_nc, %oDHW : i32\n"
        << "                %w4_myd = spirv.IMul %w4_id, %HW : i32\n"
        << "                %w4_myh = spirv.IMul %w4_ih, %W : i32\n"
        << "                %w4_mydh = spirv.IAdd %w4_myd, %w4_myh : i32\n"
        << "                %w4_my0 = spirv.IAdd %w4_mydh, %w4_iw0 : i32\n"
        << "                %sd = spirv.UDiv %D, %oD : i32\n"
        << "                %sh = spirv.UDiv %H, %oH : i32\n"
        << "                %sw = spirv.UDiv %W, %oW : i32\n"
        << "                %rd = spirv.UMod %D, %oD : i32\n"
        << "                %rh = spirv.UMod %H, %oH : i32\n"
        << "                %rw = spirv.UMod %W, %oW : i32\n"
        << "                %r0 = spirv.BitwiseOr %rd, %rh : i32\n"
        << "                %r1 = spirv.BitwiseOr %r0, %rw : i32\n"
        << "                %div_ok = spirv.IEqual %r1, %c0 : i32\n"
        << "                %swm3 = spirv.BitwiseAnd %sw, %c3 : i32\n"
        << "                %sw4 = spirv.IEqual %swm3, %c0 : i32\n"
        << "                %div_w4 = spirv.LogicalAnd %div_ok, %sw4 : i1\n"
        << "                %swq = spirv.ShiftRightLogical %sw, %c2 : i32, i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %div_w4, ^bw4_div, ^bw4_arb\n"
        // Exact-divisible sw%4==0 zero-loop backward (1 idx load, unified raw 16b v2i / v4f!)
        << "                ^bw4_div:\n"
        << "                  %dv_od = spirv.UDiv %w4_id, %sd : i32\n"
        << "                  %dv_oh = spirv.UDiv %w4_ih, %sh : i32\n"
        << "                  %dv_ow = spirv.UDiv %w4_t, %swq : i32\n"
        << "                  %dv_dp = spirv.IMul %dv_od, %oHW : i32\n"
        << "                  %dv_hp = spirv.IMul %dv_oh, %oW : i32\n"
        << "                  %dv_b0 = spirv.IAdd %w4_op, %dv_dp : i32\n"
        << "                  %dv_b1 = spirv.IAdd %dv_b0, %dv_hp : i32\n"
        << "                  %dv_oi = spirv.IAdd %dv_b1, %dv_ow : i32\n"
        << "                  %dv_ip = spirv.AccessChain %b2_v2i[%c0, %dv_oi] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  %dv_iv = spirv.Load \"StorageBuffer\" %dv_ip : vector<2xi32>\n"
        << "                  %dv_lo = spirv.CompositeExtract %dv_iv[0 : i32] : vector<2xi32>\n"
        << "                  %dv_hi = spirv.CompositeExtract %dv_iv[1 : i32] : vector<2xi32>\n"
        << "                  %dv_hz = spirv.IEqual %dv_hi, %c0 : i32\n"
        << "                  %dv_df = spirv.ISub %dv_lo, %w4_my0 : i32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %dt_f32, ^bwdv_f32, ^bwdv_16\n"
        << "                  ^bwdv_f32:\n";
    emit_compact_p2_load_sc(out, "bwdv32", 0, "%b1_f32", "%b1_i16", "%dv_oi", "%dv_g32");
    for (int q = 0; q < 4; ++q) {
      out << "                    %dv_e32_" << q << " = spirv.IEqual %dv_df, %c" << q << " : i32\n"
          << "                    %dv_h32_" << q << " = spirv.LogicalAnd %dv_hz, %dv_e32_" << q
          << " : i1\n"
          << "                    %dv_o32_" << q << " = spirv.Select %dv_h32_" << q
          << ", %dv_g32, %z_f : i1, f32\n";
    }
    out << "                    %dv_v4 = spirv.CompositeConstruct %dv_o32_0, %dv_o32_1, %dv_o32_2, %dv_o32_3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                    %dv_dp32 = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %dv_dp32, %dv_v4 : vector<4xf32>\n"
        << "                    spirv.Branch ^bwdv_d\n"
        << "                  ^bwdv_16:\n"
        << "                    %dv_gp16 = spirv.AccessChain %b1_i16[%c0, %dv_oi] : " << sbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                    %dv_gr16 = spirv.Load \"StorageBuffer\" %dv_gp16 : i16\n"
        << "                    %dv_gu16 = spirv.UConvert %dv_gr16 : i16 to i32\n";
    for (int w = 0; w < 2; ++w) {
      out << "                    %dv_el_" << w << " = spirv.IEqual %dv_df, %c" << (2 * w)
          << " : i32\n"
          << "                    %dv_eh_" << w << " = spirv.IEqual %dv_df, %c" << (2 * w + 1)
          << " : i32\n"
          << "                    %dv_hl_" << w << " = spirv.LogicalAnd %dv_hz, %dv_el_" << w
          << " : i1\n"
          << "                    %dv_hh_" << w << " = spirv.LogicalAnd %dv_hz, %dv_eh_" << w
          << " : i1\n"
          << "                    %dv_pl_" << w << " = spirv.Select %dv_hl_" << w
          << ", %dv_gu16, %c0 : i1, i32\n"
          << "                    %dv_ph_" << w << " = spirv.Select %dv_hh_" << w
          << ", %dv_gu16, %c0 : i1, i32\n"
          << "                    %dv_ps_" << w << " = spirv.ShiftLeftLogical %dv_ph_" << w
          << ", %c16 : i32, i32\n"
          << "                    %dv_pk_" << w << " = spirv.BitwiseOr %dv_pl_" << w << ", %dv_ps_"
          << w << " : i32\n";
    }
    out << "                    %dv_v2 = spirv.CompositeConstruct %dv_pk_0, %dv_pk_1 : (i32, i32) -> vector<2xi32>\n"
        << "                    %dv_dp16 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %dv_dp16, %dv_v2 : vector<2xi32>\n"
        << "                    spirv.Branch ^bwdv_d\n"
        << "                  ^bwdv_d:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^bw4_div_d\n"
        << "                ^bw4_arb:\n";
    b208::emit_adap_rev(out, "m4d", "%w4_id", "%oD", "%D", "%c1", "%w4_ods", "%w4_ode");
    b208::emit_adap_rev(out, "m4h", "%w4_ih", "%oH", "%H", "%c1", "%w4_ohs", "%w4_ohe");
    b208::emit_adap_rev(out, "m4w", "%w4_iw0", "%oW", "%W", "%c4", "%w4_ows", "%w4_owe");
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_f32, ^bw4_f32, ^bw4_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "w432" : (dm == 1 ? "w4bf" : "w416");
      if (dm == 0) {
        out << "                ^bw4_f32:\n";
      } else if (dm == 1) {
        out << "                ^bw4_16:\n"
            << "                  spirv.mlir.selection {\n"
            << "                    spirv.BranchConditional %dt_bf, ^bw4_bf, ^bw4_f16\n"
            << "                  ^bw4_bf:\n";
      } else {
        out << "                  ^bw4_f16:\n";
      }
      for (int q = 0; q < 4; ++q) {
        out << "                    spirv.Store \"Function\" %v_a" << q << ", %z_f : f32\n";
      }
      out << "                    spirv.Store \"Function\" %v_k, %w4_ods : i32\n"
          << "                    spirv.mlir.loop control(DontUnroll) {\n"
          << "                      spirv.Branch ^kh_" << tag << "\n"
          << "                    ^kh_" << tag << ":\n"
          << "                      %od_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                      %klt_" << tag << " = spirv.ULessThan %od_" << tag
          << ", %w4_ode : i32\n"
          << "                      spirv.BranchConditional %klt_" << tag << ", ^kb_" << tag
          << ", ^ke_" << tag << "\n"
          << "                    ^kb_" << tag << ":\n"
          << "                      %odp_" << tag << " = spirv.IMul %od_" << tag << ", %oHW : i32\n"
          << "                      %odb_" << tag << " = spirv.IAdd %w4_op, %odp_" << tag
          << " : i32\n"
          << "                      spirv.Store \"Function\" %v_i, %w4_ohs : i32\n"
          << "                      spirv.mlir.loop control(DontUnroll) {\n"
          << "                        spirv.Branch ^ih_" << tag << "\n"
          << "                      ^ih_" << tag << ":\n"
          << "                        %oh_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                        %ilt_" << tag << " = spirv.ULessThan %oh_" << tag
          << ", %w4_ohe : i32\n"
          << "                        spirv.BranchConditional %ilt_" << tag << ", ^ib_" << tag
          << ", ^ie_" << tag << "\n"
          << "                      ^ib_" << tag << ":\n"
          << "                        %or0_" << tag << " = spirv.IMul %oh_" << tag << ", %oW : i32\n"
          << "                        %or_" << tag << " = spirv.IAdd %odb_" << tag << ", %or0_" << tag
          << " : i32\n"
          << "                        spirv.Store \"Function\" %v_j, %w4_ows : i32\n"
          << "                        spirv.mlir.loop {\n"
          << "                          spirv.Branch ^jh_" << tag << "\n"
          << "                        ^jh_" << tag << ":\n"
          << "                          %ow_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                          %jlt_" << tag << " = spirv.ULessThan %ow_" << tag
          << ", %w4_owe : i32\n"
          << "                          spirv.BranchConditional %jlt_" << tag << ", ^jb_" << tag
          << ", ^je_" << tag << "\n"
          << "                        ^jb_" << tag << ":\n"
          << "                          %oi_" << tag << " = spirv.IAdd %or_" << tag << ", %ow_"
          << tag << " : i32\n"
          << "                          %ip_" << tag << " = spirv.AccessChain %b2_v2i[%c0, %oi_"
          << tag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                          %iv_" << tag << " = spirv.Load \"StorageBuffer\" %ip_" << tag
          << " : vector<2xi32>\n"
          << "                          %vlo_" << tag << " = spirv.CompositeExtract %iv_" << tag
          << "[0 : i32] : vector<2xi32>\n"
          << "                          %vhi_" << tag << " = spirv.CompositeExtract %iv_" << tag
          << "[1 : i32] : vector<2xi32>\n"
          << "                          %d_" << tag << " = spirv.ISub %vlo_" << tag
          << ", %w4_my0 : i32\n"
          << "                          %in4_" << tag << " = spirv.ULessThan %d_" << tag
          << ", %c4 : i32\n"
          << "                          %mhi_" << tag << " = spirv.IEqual %vhi_" << tag
          << ", %c0 : i32\n"
          << "                          %any_" << tag << " = spirv.LogicalAnd %in4_" << tag
          << ", %mhi_" << tag << " : i1\n"
          << "                          spirv.mlir.selection {\n"
          << "                            spirv.BranchConditional %any_" << tag << ", ^ad_" << tag
          << ", ^sk_" << tag << "\n"
          << "                          ^ad_" << tag << ":\n";
      emit_compact_p2_load_sc(out, tag + "go", dm, "%b1_f32", "%b1_i16", "%oi_" + tag,
                              "%go_" + tag);
      for (int q = 0; q < 4; ++q) {
        const std::string qs = tag + "_" + std::to_string(q);
        out << "                            %ek_" << qs << " = spirv.IEqual %d_" << tag << ", %c"
            << q << " : i32\n"
            << "                            %dk_" << qs << " = spirv.Select %ek_" << qs << ", %go_"
            << tag << ", %z_f : i1, f32\n"
            << "                            %ak_" << qs << " = spirv.Load \"Function\" %v_a" << q
            << " : f32\n"
            << "                            %an_" << qs << " = spirv.FAdd %ak_" << qs << ", %dk_"
            << qs << " : f32\n"
            << "                            spirv.Store \"Function\" %v_a" << q << ", %an_" << qs
            << " : f32\n";
      }
      out << "                            spirv.Branch ^sk_" << tag << "\n"
          << "                          ^sk_" << tag << ":\n"
          << "                            spirv.mlir.merge\n"
          << "                          }\n"
          << "                          spirv.Branch ^jc_" << tag << "\n"
          << "                        ^jc_" << tag << ":\n"
          << "                          %own_" << tag << " = spirv.IAdd %ow_" << tag
          << ", %c1 : i32\n"
          << "                          spirv.Store \"Function\" %v_j, %own_" << tag << " : i32\n"
          << "                          spirv.Branch ^jh_" << tag << "\n"
          << "                        ^je_" << tag << ":\n"
          << "                          spirv.mlir.merge\n"
          << "                        }\n"
          << "                        spirv.Branch ^ic_" << tag << "\n"
          << "                      ^ic_" << tag << ":\n"
          << "                        %ohn_" << tag << " = spirv.IAdd %oh_" << tag
          << ", %c1 : i32\n"
          << "                        spirv.Store \"Function\" %v_i, %ohn_" << tag << " : i32\n"
          << "                        spirv.Branch ^ih_" << tag << "\n"
          << "                      ^ie_" << tag << ":\n"
          << "                        spirv.mlir.merge\n"
          << "                      }\n"
          << "                      spirv.Branch ^kc_" << tag << "\n"
          << "                    ^kc_" << tag << ":\n"
          << "                      %odn_" << tag << " = spirv.IAdd %od_" << tag << ", %c1 : i32\n"
          << "                      spirv.Store \"Function\" %v_k, %odn_" << tag << " : i32\n"
          << "                      spirv.Branch ^kh_" << tag << "\n"
          << "                    ^ke_" << tag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n";
      for (int q = 0; q < 4; ++q) {
        out << "                    %r" << q << "_" << tag << " = spirv.Load \"Function\" %v_a" << q
            << " : f32\n";
      }
      if (dm == 0) {
        out << "                    %rv_" << tag << " = spirv.CompositeConstruct %r0_" << tag
            << ", %r1_" << tag << ", %r2_" << tag << ", %r3_" << tag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                    %dp_" << tag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : "
            << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                    spirv.Store \"StorageBuffer\" %dp_" << tag << ", %rv_" << tag
            << " : vector<4xf32>\n"
            << "                    spirv.Branch ^bw4_d\n";
      } else {
        b206::emit_pack2_16(out, tag + "a", dm, "%r0_" + tag, "%r1_" + tag, "%pk0_" + tag);
        b206::emit_pack2_16(out, tag + "b", dm, "%r2_" + tag, "%r3_" + tag, "%pk1_" + tag);
        out << "                    %rv_" << tag << " = spirv.CompositeConstruct %pk0_" << tag
            << ", %pk1_" << tag << " : (i32, i32) -> vector<2xi32>\n"
            << "                    %dp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
            << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                    spirv.Store \"StorageBuffer\" %dp_" << tag << ", %rv_" << tag
            << " : vector<2xi32>\n"
            << "                    spirv.Branch ^bw4_16d\n";
        if (dm == 2) {
          out << "                  ^bw4_16d:\n"
              << "                    spirv.mlir.merge\n"
              << "                  }\n"
              << "                  spirv.Branch ^bw4_d\n";
        }
      }
    }
    out << "                ^bw4_d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                  spirv.Branch ^bw4_div_d\n"
        << "                ^bw4_div_d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^bw4_e\n"
        << "              ^bw4_e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^bg_md\n"
        // General AdaptiveMaxPool3d bwd (0 atomics, hoisted dtype switch!)
        << "            ^b1x_br:\n"
        << "              %iw = spirv.UMod %gidx, %W : i32\n"
        << "              %t0 = spirv.UDiv %gidx, %W : i32\n"
        << "              %ih = spirv.UMod %t0, %H : i32\n"
        << "              %t1 = spirv.UDiv %t0, %H : i32\n"
        << "              %id = spirv.UMod %t1, %D : i32\n"
        << "              %nc = spirv.UDiv %t1, %D : i32\n"
        << "              %op = spirv.IMul %nc, %oDHW : i32\n"
        << "              %myd = spirv.IMul %id, %HW : i32\n"
        << "              %myh = spirv.IMul %ih, %W : i32\n"
        << "              %mydh = spirv.IAdd %myd, %myh : i32\n"
        << "              %my = spirv.IAdd %mydh, %iw : i32\n";
    b208::emit_adap_rev(out, "mbd", "%id", "%oD", "%D", "%c1", "%ods", "%ode");
    b208::emit_adap_rev(out, "mbh", "%ih", "%oH", "%H", "%c1", "%ohs", "%ohe");
    b208::emit_adap_rev(out, "mbw", "%iw", "%oW", "%W", "%c1", "%ows", "%owe");
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^bg_f32, ^bg_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "bg32" : (dm == 1 ? "bgbf" : "bg16");
      if (dm == 0) {
        out << "              ^bg_f32:\n";
      } else if (dm == 1) {
        out << "              ^bg_16:\n"
            << "                spirv.mlir.selection {\n"
            << "                  spirv.BranchConditional %dt_bf, ^bg_bf, ^bg_f16\n"
            << "                ^bg_bf:\n";
      } else {
        out << "                ^bg_f16:\n";
      }
      out << "                spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "                spirv.Store \"Function\" %v_k, %ods : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^kh_" << tag << "\n"
          << "                ^kh_" << tag << ":\n"
          << "                  %od_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                  %klt_" << tag << " = spirv.ULessThan %od_" << tag << ", %ode : i32\n"
          << "                  spirv.BranchConditional %klt_" << tag << ", ^kb_" << tag << ", ^ke_"
          << tag << "\n"
          << "                ^kb_" << tag << ":\n"
          << "                  %odp_" << tag << " = spirv.IMul %od_" << tag << ", %oHW : i32\n"
          << "                  %odb_" << tag << " = spirv.IAdd %op, %odp_" << tag << " : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %ohs : i32\n"
          << "                  spirv.mlir.loop {\n"
          << "                    spirv.Branch ^ih_" << tag << "\n"
          << "                  ^ih_" << tag << ":\n"
          << "                    %oh_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                    %ilt_" << tag << " = spirv.ULessThan %oh_" << tag
          << ", %ohe : i32\n"
          << "                    spirv.BranchConditional %ilt_" << tag << ", ^ib_" << tag
          << ", ^ie_" << tag << "\n"
          << "                  ^ib_" << tag << ":\n"
          << "                    %or0_" << tag << " = spirv.IMul %oh_" << tag << ", %oW : i32\n"
          << "                    %or_" << tag << " = spirv.IAdd %odb_" << tag << ", %or0_" << tag
          << " : i32\n"
          << "                    spirv.Store \"Function\" %v_j, %ows : i32\n"
          << "                    spirv.mlir.loop {\n"
          << "                      spirv.Branch ^jh_" << tag << "\n"
          << "                    ^jh_" << tag << ":\n"
          << "                      %ow_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                      %jlt_" << tag << " = spirv.ULessThan %ow_" << tag
          << ", %owe : i32\n"
          << "                      spirv.BranchConditional %jlt_" << tag << ", ^jb_" << tag
          << ", ^je_" << tag << "\n"
          << "                    ^jb_" << tag << ":\n"
          << "                      %oi_" << tag << " = spirv.IAdd %or_" << tag << ", %ow_" << tag
          << " : i32\n"
          << "                      %ip_" << tag << " = spirv.AccessChain %b2_v2i[%c0, %oi_" << tag
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                      %iv_" << tag << " = spirv.Load \"StorageBuffer\" %ip_" << tag
          << " : vector<2xi32>\n"
          << "                      %vlo_" << tag << " = spirv.CompositeExtract %iv_" << tag
          << "[0 : i32] : vector<2xi32>\n"
          << "                      %vhi_" << tag << " = spirv.CompositeExtract %iv_" << tag
          << "[1 : i32] : vector<2xi32>\n"
          << "                      %mlo_" << tag << " = spirv.IEqual %vlo_" << tag << ", %my : i32\n"
          << "                      %mhi_" << tag << " = spirv.IEqual %vhi_" << tag
          << ", %c0 : i32\n"
          << "                      %hit_" << tag << " = spirv.LogicalAnd %mlo_" << tag << ", %mhi_"
          << tag << " : i1\n"
          << "                      spirv.mlir.selection {\n"
          << "                        spirv.BranchConditional %hit_" << tag << ", ^add_" << tag
          << ", ^sk_" << tag << "\n"
          << "                      ^add_" << tag << ":\n";
      emit_compact_p2_load_sc(out, tag + "ld", dm, "%b1_f32", "%b1_i16", "%oi_" + tag,
                              "%go_" + tag);
      out << "                        %a_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                        %an_" << tag << " = spirv.FAdd %a_" << tag << ", %go_" << tag
          << " : f32\n"
          << "                        spirv.Store \"Function\" %v_acc, %an_" << tag << " : f32\n"
          << "                        spirv.Branch ^sk_" << tag << "\n"
          << "                      ^sk_" << tag << ":\n"
          << "                        spirv.mlir.merge\n"
          << "                      }\n"
          << "                      spirv.Branch ^jc_" << tag << "\n"
          << "                    ^jc_" << tag << ":\n"
          << "                      %own_" << tag << " = spirv.IAdd %ow_" << tag << ", %c1 : i32\n"
          << "                      spirv.Store \"Function\" %v_j, %own_" << tag << " : i32\n"
          << "                      spirv.Branch ^jh_" << tag << "\n"
          << "                    ^je_" << tag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.Branch ^ic_" << tag << "\n"
          << "                  ^ic_" << tag << ":\n"
          << "                    %ohn_" << tag << " = spirv.IAdd %oh_" << tag << ", %c1 : i32\n"
          << "                    spirv.Store \"Function\" %v_i, %ohn_" << tag << " : i32\n"
          << "                    spirv.Branch ^ih_" << tag << "\n"
          << "                  ^ie_" << tag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^kc_" << tag << "\n"
          << "                ^kc_" << tag << ":\n"
          << "                  %odn_" << tag << " = spirv.IAdd %od_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_k, %odn_" << tag << " : i32\n"
          << "                  spirv.Branch ^kh_" << tag << "\n"
          << "                ^ke_" << tag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %fin_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
      emit_compact_p2_store_sc(out, tag + "st", dm, "%gidx", "%fin_" + tag);
      if (dm == 0) {
        out << "                spirv.Branch ^bg_d\n";
      } else if (dm == 1) {
        out << "                  spirv.Branch ^bg_16d\n";
      } else {
        out << "                  spirv.Branch ^bg_16d\n"
            << "                ^bg_16d:\n"
            << "                  spirv.mlir.merge\n"
            << "                }\n"
            << "                spirv.Branch ^bg_d\n";
      }
    }
    out << "              ^bg_d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^bg_md\n"
        << "            ^bg_md:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ng_md\n"
        << "          ^ng_md:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^ng_end\n"
        << "        ^ng_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n";
  }

  out << "      ^mode_done:\n"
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
      << "@arg0_f32, @arg0_i16, "
      << (!is_bwd ? "@arg1_v2i, @arg2_f32, @arg2_i16, @arg2_i32, @arg2_v2f, @arg2_v4f, @arg2_v2i, @arg2_v4i, "
                  : "@arg0_i32, @arg0_v2f, @arg0_v4f, @arg0_v2i, @arg0_v4i, @arg1_f32, @arg1_i16, "
                    "@arg2_v2i, ")
      << "@arg3, @arg4, @arg5, @arg6, @arg7, @arg8\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels 5 & 6: metaflux_general_maxpool2d_3x3s1_{fwd,bwd} (YOLO / SPPF / Inception)
// =============================================================================
std::string build_b208_maxpool2d_3x3s1_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  // Compact 7-param Zero-LDS MaxPool2d 3x3 s=1 d=1 padH/padW in {0, 1} fwd/bwd:
  //   0 B LDS, 0 atomics, 0 Float64, 0 spills, 16 SG/SIMD!
  //   fwd:
  //     arg0 (W): dst (f32/bf16/f16, N*C*oH*oW)
  //     arg1 (W): indices_out (i64 as v2i/v4i, N*C*oH*oW)
  //     arg2 (R): src (f32/bf16/f16, N*C*H*W)
  //     arg3 (PC): total_items (bit7=0: N*C*oH*oW; bit7=1: N*C*oH*(oW/4), requires oW%4==0)
  //     arg4 (PC): flags (bits[1:0]=dt 0=f32/1=bf16/2=f16, bit7=0x80 vec4 fast path,
  //                       bits[9:8]=padH in {0,1}, bits[11:10]=padW in {0,1})
  //     arg5 (PC): pack_hw = (H << 16) | (W & 0xFFFF)
  //     arg6 (PC): pack_ohw = (oH << 16) | (oW & 0xFFFF)
  //     grid_x = ceil(arg3 / 128), LocalSize = (128, 1, 1).
  //   bwd:
  //     arg0 (W): grad_in (f32/bf16/f16, N*C*H*W)
  //     arg1 (R): grad_out (f32/bf16/f16, N*C*oH*oW)
  //     arg2 (R): indices_in (i64 as v2i/v4i, N*C*oH*oW; exact hi == 0 && lo == tgt check!)
  //     arg3 (PC): total_items (bit7=0: N*C*H*W; bit7=1: N*C*H*(W/4), requires W%4==0)
  //     arg4..6 (PC): flags, pack_hw, pack_ohw.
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
    out << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) : " << sbV4I32 << "\n"
        << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n";
  } else {
    out << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << sbV4I32 << "\n";
  }
  for (int i = 3; i < 7; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bk = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n";
  if (!is_bwd) {
    out << "    %v_maxidx = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_hl = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_hr = spirv.Variable : !spirv.ptr<f32, Function>\n";
    for (int q = 0; q < 4; ++q) {
      out << "    %v_cv" << q << " = spirv.Variable : !spirv.ptr<f32, Function>\n"
          << "    %v_ci" << q << " = spirv.Variable : !spirv.ptr<i32, Function>\n";
    }
  } else {
    for (int q = 0; q < 4; ++q) {
      out << "    %v_a" << q << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
    }
  }
  out << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_ninf_bits = spirv.Constant -8388608 : i32\n"
      << "    %neginf_f = spirv.Bitcast %c_ninf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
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
    out << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
        << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << sbV4I32 << "\n"
        << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
        << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n"
        << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << sbV4F32 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n";
  } else {
    out << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
        << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
        << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << sbV4F32 << "\n"
        << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n"
        << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << sbV4I32 << "\n";
  }
  const char* const sn[4] = {"total_items", "flags", "pack_hw", "pack_ohw"};
  for (int i = 0; i < 4; ++i) {
    out << "    %p" << (3 + i) << " = spirv.mlir.addressof @arg" << (3 + i) << " : " << sbI32
        << "\n"
        << "    %p" << (3 + i) << "_0 = spirv.AccessChain %p" << (3 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (3 + i) << "_0 : i32\n";
  }

  out << "    %H = spirv.ShiftRightLogical %pack_hw, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %pack_hw, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %pack_ohw, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %pack_ohw, %c_ffff : i32\n"
      << "    %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    %h_nz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %w_nz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %oh_nz = spirv.INotEqual %oH, %c0 : i32\n"
      << "    %ow_nz = spirv.INotEqual %oW, %c0 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %h_nz, %w_nz : i1\n"
      << "    %ok1 = spirv.LogicalAnd %oh_nz, %ow_nz : i1\n"
      << "    %ok2 = spirv.LogicalAnd %ok0, %ok1 : i1\n"
      << "    %go = spirv.LogicalAnd %in_b, %ok2 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go, ^go_all, ^end_all\n"
      << "    ^go_all:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %vec_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %vec_b = spirv.BitwiseAnd %vec_sh, %c1 : i32\n"
      << "      %is_vec = spirv.INotEqual %vec_b, %c0 : i32\n"
      << "      %ph_s = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %padH = spirv.BitwiseAnd %ph_s, %c3 : i32\n"
      << "      %pw_s = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "      %padW = spirv.BitwiseAnd %pw_s, %c3 : i32\n"
      << "      %HW = spirv.IMul %H, %W : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n"
      << "      %pw_is1 = spirv.IEqual %padW, %c1 : i32\n"
      << "      %w_eq_ow = spirv.IEqual %W, %oW : i32\n"
      << "      %w_m3 = spirv.BitwiseAnd %W, %c3 : i32\n"
      << "      %w_al4 = spirv.IEqual %w_m3, %c0 : i32\n"
      << "      %vok0 = spirv.LogicalAnd %pw_is1, %w_eq_ow : i1\n"
      << "      %vec_fast = spirv.LogicalAnd %vok0, %w_al4 : i1\n";

  if (!is_bwd) {
    // Helper: exact scalar 3x3 s=1 fwd for one output (nc -> ip_ssa, oh_ssa, ow_ssa -> oidx_ssa)
    auto emit_mp3s1_fwd_sc = [&](const std::string& pfx, int dt_mode, const std::string& ip_ssa,
                                 const std::string& oh_ssa, const std::string& ow_ssa,
                                 const std::string& oidx_ssa) {
      out << "          %hb_" << pfx << " = spirv.ISub " << oh_ssa << ", %padH : i32\n"
          << "          %wb0_" << pfx << " = spirv.ISub " << ow_ssa << ", %padW : i32\n"
          << "          %wb1_" << pfx << " = spirv.IAdd %wb0_" << pfx << ", %c1 : i32\n"
          << "          %wb2_" << pfx << " = spirv.IAdd %wb0_" << pfx << ", %c2 : i32\n"
          << "          %w0k_" << pfx << " = spirv.ULessThan %wb0_" << pfx << ", %W : i32\n"
          << "          %w1k_" << pfx << " = spirv.ULessThan %wb1_" << pfx << ", %W : i32\n"
          << "          %w2k_" << pfx << " = spirv.ULessThan %wb2_" << pfx << ", %W : i32\n"
          << "          spirv.Store \"Function\" %v_acc, %neginf_f : f32\n"
          << "          spirv.Store \"Function\" %v_maxidx, %c_m1 : i32\n"
          << "          spirv.Store \"Function\" %v_r, %c0 : i32\n"
          << "          spirv.mlir.loop control(DontUnroll) {\n"
          << "            spirv.Branch ^rh_" << pfx << "\n"
          << "          ^rh_" << pfx << ":\n"
          << "            %r_" << pfx << " = spirv.Load \"Function\" %v_r : i32\n"
          << "            %rlt_" << pfx << " = spirv.ULessThan %r_" << pfx << ", %c3 : i32\n"
          << "            spirv.BranchConditional %rlt_" << pfx << ", ^rb_" << pfx << ", ^re_"
          << pfx << "\n"
          << "          ^rb_" << pfx << ":\n"
          << "            %ih_" << pfx << " = spirv.IAdd %hb_" << pfx << ", %r_" << pfx << " : i32\n"
          << "            %hok_" << pfx << " = spirv.ULessThan %ih_" << pfx << ", %H : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %hok_" << pfx << ", ^hg_" << pfx << ", ^he_"
          << pfx << "\n"
          << "            ^hg_" << pfx << ":\n"
          << "              %hw_" << pfx << " = spirv.IMul %ih_" << pfx << ", %W : i32\n"
          << "              %ir_" << pfx << " = spirv.IAdd " << ip_ssa << ", %hw_" << pfx << " : i32\n";
      const std::string wks[3] = {"%w0k_" + pfx, "%w1k_" + pfx, "%w2k_" + pfx};
      const std::string wcs[3] = {"%wb0_" + pfx, "%wb1_" + pfx, "%wb2_" + pfx};
      for (int kw = 0; kw < 3; ++kw) {
        const std::string tp = pfx + "_w" + std::to_string(kw);
        out << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional " << wks[kw] << ", ^wl_" << tp << ", ^we_"
            << tp << "\n"
            << "              ^wl_" << tp << ":\n"
            << "                %el_" << tp << " = spirv.IAdd %ir_" << pfx << ", " << wcs[kw]
            << " : i32\n";
        emit_compact_p2_load_sc(out, tp, dt_mode, "%b2_f32", "%b2_i16", "%el_" + tp, "%vl_" + tp);
        out << "                %cm_" << tp << " = spirv.Load \"Function\" %v_acc : f32\n"
            << "                %ci_" << tp << " = spirv.Load \"Function\" %v_maxidx : i32\n"
            << "                %ix_" << tp << " = spirv.IAdd %hw_" << pfx << ", " << wcs[kw]
            << " : i32\n";
        std::string cv = "%cm_" + tp, ci = "%ci_" + tp;
        b208::emit_seq_max_upd(out, tp, "%vl_" + tp, "%ix_" + tp, cv, ci, true);
        out << "                spirv.Store \"Function\" %v_acc, " << cv << " : f32\n"
            << "                spirv.Store \"Function\" %v_maxidx, " << ci << " : i32\n"
            << "                spirv.Branch ^we_" << tp << "\n"
            << "              ^we_" << tp << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n";
      }
      out << "              spirv.Branch ^he_" << pfx << "\n"
          << "            ^he_" << pfx << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^rc_" << pfx << "\n"
          << "          ^rc_" << pfx << ":\n"
          << "            %rn_" << pfx << " = spirv.IAdd %r_" << pfx << ", %c1 : i32\n"
          << "            spirv.Store \"Function\" %v_r, %rn_" << pfx << " : i32\n"
          << "            spirv.Branch ^rh_" << pfx << "\n"
          << "          ^re_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %fm_" << pfx << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "          %fi_" << pfx << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      emit_compact_p2_store_sc(out, pfx + "st", dt_mode, oidx_ssa, "%fm_" + pfx);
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
        << "        spirv.BranchConditional %is_vec, ^f_vec, ^f_leg\n"
        // Fast Path: bit7=0x80 (4 horizontal outputs/thread, 0 B LDS, 16B v4f/v4i stores!)
        << "      ^f_vec:\n"
        << "        %fvq = spirv.ShiftRightLogical %oW, %c2 : i32, i32\n"
        << "        %fvq_ok = spirv.INotEqual %fvq, %c0 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %fvq_ok, ^fv_go, ^fv_end\n"
        << "        ^fv_go:\n"
        << "          %fvt = spirv.UMod %gidx, %fvq : i32\n"
        << "          %fvt0 = spirv.UDiv %gidx, %fvq : i32\n"
        << "          %fvoh = spirv.UMod %fvt0, %oH : i32\n"
        << "          %fvnc = spirv.UDiv %fvt0, %oH : i32\n"
        << "          %fvip = spirv.IMul %fvnc, %HW : i32\n"
        << "          %fvow0 = spirv.ShiftLeftLogical %fvt, %c2 : i32, i32\n"
        << "          %fvob = spirv.ShiftLeftLogical %gidx, %c2 : i32, i32\n"
        << "          %fv_hasl = spirv.UGreaterThan %fvow0, %c0 : i32\n"
        << "          %fv_owp4 = spirv.IAdd %fvow0, %c4 : i32\n"
        << "          %fv_hasr = spirv.ULessThan %fv_owp4, %W : i32\n"
        << "          %fv_hb = spirv.ISub %fvoh, %padH : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^fv_f32, ^fv_16\n";
    auto emit_mp3s1_fv_dt = [&](const std::string& dtag, int dt_mode) {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %vec_fast, ^fvf_" << dtag << ", ^fvb_" << dtag
          << "\n"
          << "          ^fvf_" << dtag << ":\n";
      for (int q = 0; q < 4; ++q) {
        out << "            spirv.Store \"Function\" %v_cv" << q << ", %neginf_f : f32\n"
            << "            spirv.Store \"Function\" %v_ci" << q << ", %c_m1 : i32\n";
      }
      out << "            spirv.Store \"Function\" %v_r, %c0 : i32\n"
          << "            spirv.mlir.loop control(DontUnroll) {\n"
          << "              spirv.Branch ^vrh_" << dtag << "\n"
          << "            ^vrh_" << dtag << ":\n"
          << "              %r_" << dtag << " = spirv.Load \"Function\" %v_r : i32\n"
          << "              %rlt_" << dtag << " = spirv.ULessThan %r_" << dtag << ", %c3 : i32\n"
          << "              spirv.BranchConditional %rlt_" << dtag << ", ^vrb_" << dtag << ", ^vre_"
          << dtag << "\n"
          << "            ^vrb_" << dtag << ":\n"
          << "              %ih_" << dtag << " = spirv.IAdd %fv_hb, %r_" << dtag << " : i32\n"
          << "              %hok_" << dtag << " = spirv.ULessThan %ih_" << dtag << ", %H : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %hok_" << dtag << ", ^vhg_" << dtag << ", ^vhe_"
          << dtag << "\n"
          << "              ^vhg_" << dtag << ":\n"
          << "                %hw_" << dtag << " = spirv.IMul %ih_" << dtag << ", %W : i32\n"
          << "                %ir_" << dtag << " = spirv.IAdd %fvip, %hw_" << dtag << " : i32\n"
          << "                %ic0_" << dtag << " = spirv.IAdd %hw_" << dtag << ", %fvow0 : i32\n"
          << "                %e0_" << dtag << " = spirv.IAdd %ir_" << dtag << ", %fvow0 : i32\n"
          << "                %vidx_" << dtag << " = spirv.ShiftRightLogical %e0_" << dtag
          << ", %c2 : i32, i32\n";
      std::string xv[4];
      for (int q = 0; q < 4; ++q) xv[q] = "%x" + std::to_string(q) + "_" + dtag;
      if (dt_mode == 0) {
        out << "                %vp_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %vidx_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                %vx_" << dtag << " = spirv.Load \"StorageBuffer\" %vp_" << dtag
            << " : vector<4xf32>\n";
        for (int q = 0; q < 4; ++q) {
          out << "                " << xv[q] << " = spirv.CompositeExtract %vx_" << dtag << "[" << q
              << " : i32] : vector<4xf32>\n";
        }
      } else {
        out << "                %vp_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %vidx_" << dtag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                %vx_" << dtag << " = spirv.Load \"StorageBuffer\" %vp_" << dtag
            << " : vector<2xi32>\n"
            << "                %w0_" << dtag << " = spirv.CompositeExtract %vx_" << dtag
            << "[0 : i32] : vector<2xi32>\n"
            << "                %w1_" << dtag << " = spirv.CompositeExtract %vx_" << dtag
            << "[1 : i32] : vector<2xi32>\n";
        b206::emit_unpack_word_16(out, dtag + "u0", dt_mode, "%w0_" + dtag, xv[0], xv[1]);
        b206::emit_unpack_word_16(out, dtag + "u1", dt_mode, "%w1_" + dtag, xv[2], xv[3]);
      }
      // Left & right halo loads (guarded 0-OOB!)
      out << "                spirv.Store \"Function\" %v_hl, %neginf_f : f32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %fv_hasl, ^hl_" << dtag << ", ^hle_" << dtag
          << "\n"
          << "                ^hl_" << dtag << ":\n"
          << "                  %el_" << dtag << " = spirv.ISub %e0_" << dtag << ", %c1 : i32\n";
      emit_compact_p2_load_sc(out, dtag + "hl", dt_mode, "%b2_f32", "%b2_i16", "%el_" + dtag,
                              "%vl_" + dtag);
      out << "                  spirv.Store \"Function\" %v_hl, %vl_" << dtag << " : f32\n"
          << "                  spirv.Branch ^hle_" << dtag << "\n"
          << "                ^hle_" << dtag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Store \"Function\" %v_hr, %neginf_f : f32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %fv_hasr, ^hr_" << dtag << ", ^hre_" << dtag
          << "\n"
          << "                ^hr_" << dtag << ":\n"
          << "                  %er_" << dtag << " = spirv.IAdd %e0_" << dtag << ", %c4 : i32\n";
      emit_compact_p2_load_sc(out, dtag + "hr", dt_mode, "%b2_f32", "%b2_i16", "%er_" + dtag,
                              "%vr_" + dtag);
      out << "                  spirv.Store \"Function\" %v_hr, %vr_" << dtag << " : f32\n"
          << "                  spirv.Branch ^hre_" << dtag << "\n"
          << "                ^hre_" << dtag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %xl_" << dtag << " = spirv.Load \"Function\" %v_hl : f32\n"
          << "                %xr_" << dtag << " = spirv.Load \"Function\" %v_hr : f32\n"
          << "                %il0_" << dtag << " = spirv.ISub %ic0_" << dtag << ", %c1 : i32\n"
          << "                %il_" << dtag << " = spirv.Select %fv_hasl, %il0_" << dtag
          << ", %c_m1 : i1, i32\n"
          << "                %ic1_" << dtag << " = spirv.IAdd %ic0_" << dtag << ", %c1 : i32\n"
          << "                %ic2_" << dtag << " = spirv.IAdd %ic0_" << dtag << ", %c2 : i32\n"
          << "                %ic3_" << dtag << " = spirv.IAdd %ic0_" << dtag << ", %c3 : i32\n"
          << "                %ir0_" << dtag << " = spirv.IAdd %ic0_" << dtag << ", %c4 : i32\n"
          << "                %irr_" << dtag << " = spirv.Select %fv_hasr, %ir0_" << dtag
          << ", %c_m1 : i1, i32\n";
      // Shared-pair horizontal 3-wide max (7 merges for 4 outputs, exact NaN & tie-breaking!)
      b208::emit_merge_max_ord(out, dtag + "p01", xv[0], "%ic0_" + dtag, xv[1], "%ic1_" + dtag,
                               "%p01v_" + dtag, "%p01i_" + dtag, false, false);
      b208::emit_merge_max_ord(out, dtag + "p12", xv[1], "%ic1_" + dtag, xv[2], "%ic2_" + dtag,
                               "%p12v_" + dtag, "%p12i_" + dtag, false, false);
      b208::emit_merge_max_ord(out, dtag + "p23", xv[2], "%ic2_" + dtag, xv[3], "%ic3_" + dtag,
                               "%p23v_" + dtag, "%p23i_" + dtag, false, false);
      b208::emit_merge_max_ord(out, dtag + "h0", "%xl_" + dtag, "%il_" + dtag, "%p01v_" + dtag,
                               "%p01i_" + dtag, "%h0v_" + dtag, "%h0i_" + dtag, true, false);
      b208::emit_merge_max_ord(out, dtag + "h1", "%p01v_" + dtag, "%p01i_" + dtag, xv[2],
                               "%ic2_" + dtag, "%h1v_" + dtag, "%h1i_" + dtag, false, false);
      b208::emit_merge_max_ord(out, dtag + "h2", "%p12v_" + dtag, "%p12i_" + dtag, xv[3],
                               "%ic3_" + dtag, "%h2v_" + dtag, "%h2i_" + dtag, false, false);
      b208::emit_merge_max_ord(out, dtag + "h3", "%p23v_" + dtag, "%p23i_" + dtag, "%xr_" + dtag,
                               "%irr_" + dtag, "%h3v_" + dtag, "%h3i_" + dtag, false, true);
      // Merge row horizontal maxes into running vertical accumulators (strictly increasing row idx!)
      for (int q = 0; q < 4; ++q) {
        const std::string qs = std::to_string(q);
        out << "                %ocv" << qs << "_" << dtag << " = spirv.Load \"Function\" %v_cv"
            << qs << " : f32\n"
            << "                %oci" << qs << "_" << dtag << " = spirv.Load \"Function\" %v_ci"
            << qs << " : i32\n";
        b208::emit_merge_max_ord(out, dtag + "vm" + qs, "%ocv" + qs + "_" + dtag,
                                 "%oci" + qs + "_" + dtag, "%h" + qs + "v_" + dtag,
                                 "%h" + qs + "i_" + dtag, "%ncv" + qs + "_" + dtag,
                                 "%nci" + qs + "_" + dtag, true, false);
        out << "                spirv.Store \"Function\" %v_cv" << qs << ", %ncv" << qs << "_"
            << dtag << " : f32\n"
            << "                spirv.Store \"Function\" %v_ci" << qs << ", %nci" << qs << "_"
            << dtag << " : i32\n";
      }
      out << "                spirv.Branch ^vhe_" << dtag << "\n"
          << "              ^vhe_" << dtag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^vrc_" << dtag << "\n"
          << "            ^vrc_" << dtag << ":\n"
          << "              %rn_" << dtag << " = spirv.IAdd %r_" << dtag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_r, %rn_" << dtag << " : i32\n"
          << "              spirv.Branch ^vrh_" << dtag << "\n"
          << "            ^vre_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
      for (int q = 0; q < 4; ++q) {
        out << "            %fv" << q << "_" << dtag << " = spirv.Load \"Function\" %v_cv" << q
            << " : f32\n"
            << "            %fi" << q << "_" << dtag << " = spirv.Load \"Function\" %v_ci" << q
            << " : i32\n"
            << "            %fh" << q << "_" << dtag << " = spirv.ShiftRightArithmetic %fi" << q
            << "_" << dtag << ", %c31 : i32, i32\n";
      }
      // Coalesced dst store (16B v4f for f32, 8B v2i for bf16/f16)
      if (dt_mode == 0) {
        out << "            %ov_" << dtag << " = spirv.CompositeConstruct %fv0_" << dtag << ", %fv1_"
            << dtag << ", %fv2_" << dtag << ", %fv3_" << dtag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "            %dp_" << dtag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : "
            << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<4xf32>\n";
      } else {
        b206::emit_pack2_16(out, dtag + "p0", dt_mode, "%fv0_" + dtag, "%fv1_" + dtag,
                            "%pk0_" + dtag);
        b206::emit_pack2_16(out, dtag + "p1", dt_mode, "%fv2_" + dtag, "%fv3_" + dtag,
                            "%pk1_" + dtag);
        out << "            %ov_" << dtag << " = spirv.CompositeConstruct %pk0_" << dtag << ", %pk1_"
            << dtag << " : (i32, i32) -> vector<2xi32>\n"
            << "            %dp_" << dtag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
            << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<2xi32>\n";
      }
      // Coalesced 2 x 16B v4i index stores (= 4 x i64 = 32B!)
      out << "            %ib0_" << dtag << " = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
          << "            %ib1_" << dtag << " = spirv.IAdd %ib0_" << dtag << ", %c1 : i32\n"
          << "            %iv0_" << dtag << " = spirv.CompositeConstruct %fi0_" << dtag << ", %fh0_"
          << dtag << ", %fi1_" << dtag << ", %fh1_" << dtag
          << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "            %iv1_" << dtag << " = spirv.CompositeConstruct %fi2_" << dtag << ", %fh2_"
          << dtag << ", %fi3_" << dtag << ", %fh3_" << dtag
          << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "            %ip0_" << dtag << " = spirv.AccessChain %b1_v4i[%c0, %ib0_" << dtag
          << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            %ip1_" << dtag << " = spirv.AccessChain %b1_v4i[%c0, %ib1_" << dtag
          << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %ip0_" << dtag << ", %iv0_" << dtag
          << " : vector<4xi32>\n"
          << "            spirv.Store \"StorageBuffer\" %ip1_" << dtag << ", %iv1_" << dtag
          << " : vector<4xi32>\n"
          << "            spirv.Branch ^fvdn_" << dtag << "\n"
          // Fallback inside bit7=0x80 when padW!=1 or W!=oW (still 100% exact!)
          << "          ^fvb_" << dtag << ":\n"
          << "            spirv.Store \"Function\" %v_bk, %c0 : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^fblh_" << dtag << "\n"
          << "            ^fblh_" << dtag << ":\n"
          << "              %bk_" << dtag << " = spirv.Load \"Function\" %v_bk : i32\n"
          << "              %bkl_" << dtag << " = spirv.ULessThan %bk_" << dtag << ", %c4 : i32\n"
          << "              spirv.BranchConditional %bkl_" << dtag << ", ^fblb_" << dtag << ", ^fble_"
          << dtag << "\n"
          << "            ^fblb_" << dtag << ":\n"
          << "              %owk_" << dtag << " = spirv.IAdd %fvow0, %bk_" << dtag << " : i32\n"
          << "              %oik_" << dtag << " = spirv.IAdd %fvob, %bk_" << dtag << " : i32\n";
      emit_mp3s1_fwd_sc(dtag + "_bl", dt_mode, "%fvip", "%fvoh", "%owk_" + dtag, "%oik_" + dtag);
      out << "              spirv.Branch ^fblc_" << dtag << "\n"
          << "            ^fblc_" << dtag << ":\n"
          << "              %bkn_" << dtag << " = spirv.IAdd %bk_" << dtag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_bk, %bkn_" << dtag << " : i32\n"
          << "              spirv.Branch ^fblh_" << dtag << "\n"
          << "            ^fble_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^fvdn_" << dtag << "\n"
          << "          ^fvdn_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "          ^fv_f32:\n";
    emit_mp3s1_fv_dt("fv32", 0);
    out << "            spirv.Branch ^fv_d\n"
        << "          ^fv_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^fv_bf, ^fv_f16\n"
        << "            ^fv_bf:\n";
    emit_mp3s1_fv_dt("fvbf", 1);
    out << "              spirv.Branch ^fv_16d\n"
        << "            ^fv_f16:\n";
    emit_mp3s1_fv_dt("fv16", 2);
    out << "              spirv.Branch ^fv_16d\n"
        << "            ^fv_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^fv_d\n"
        << "          ^fv_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^fv_end\n"
        << "        ^fv_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^f_done\n"
        // General scalar fwd (bit7=0): arbitrary H, W, oH, oW, padH, padW!
        << "      ^f_leg:\n"
        << "        %ow = spirv.UMod %gidx, %oW : i32\n"
        << "        %t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "        %oh = spirv.UMod %t0, %oH : i32\n"
        << "        %nc = spirv.UDiv %t0, %oH : i32\n"
        << "        %ip = spirv.IMul %nc, %HW : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^fl_f32, ^fl_16\n"
        << "        ^fl_f32:\n";
    emit_mp3s1_fwd_sc("fl32", 0, "%ip", "%oh", "%ow", "%gidx");
    out << "          spirv.Branch ^fl_d\n"
        << "        ^fl_16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^fl_bf, ^fl_f16\n"
        << "          ^fl_bf:\n";
    emit_mp3s1_fwd_sc("flbf", 1, "%ip", "%oh", "%ow", "%gidx");
    out << "            spirv.Branch ^fl_16d\n"
        << "          ^fl_f16:\n";
    emit_mp3s1_fwd_sc("fl16", 2, "%ip", "%oh", "%ow", "%gidx");
    out << "            spirv.Branch ^fl_16d\n"
        << "          ^fl_16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^fl_d\n"
        << "        ^fl_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^f_done\n"
        << "      ^f_done:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  } else {
    // Backward: exact scalar 3x3 s=1 gather (0 atomics, exact hi == 0 && lo == tgt check!)
    auto emit_mp3s1_bwd_sc = [&](const std::string& pfx, int dt_mode, const std::string& op_ssa,
                                 const std::string& ih_ssa, const std::string& iw_ssa,
                                 const std::string& iidx_ssa) {
      out << "          %ihp_" << pfx << " = spirv.IAdd " << ih_ssa << ", %padH : i32\n"
          << "          %ohb_" << pfx << " = spirv.ISub %ihp_" << pfx << ", %c2 : i32\n"
          << "          %iwp_" << pfx << " = spirv.IAdd " << iw_ssa << ", %padW : i32\n"
          << "          %ow0_" << pfx << " = spirv.ISub %iwp_" << pfx << ", %c2 : i32\n"
          << "          %ow1_" << pfx << " = spirv.IAdd %ow0_" << pfx << ", %c1 : i32\n"
          << "          %ow2_" << pfx << " = spirv.IAdd %ow0_" << pfx << ", %c2 : i32\n"
          << "          %w0k_" << pfx << " = spirv.ULessThan %ow0_" << pfx << ", %oW : i32\n"
          << "          %w1k_" << pfx << " = spirv.ULessThan %ow1_" << pfx << ", %oW : i32\n"
          << "          %w2k_" << pfx << " = spirv.ULessThan %ow2_" << pfx << ", %oW : i32\n"
          << "          %tg0_" << pfx << " = spirv.IMul " << ih_ssa << ", %W : i32\n"
          << "          %tgt_" << pfx << " = spirv.IAdd %tg0_" << pfx << ", " << iw_ssa << " : i32\n"
          << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "          spirv.Store \"Function\" %v_r, %c0 : i32\n"
          << "          spirv.mlir.loop control(DontUnroll) {\n"
          << "            spirv.Branch ^rh_" << pfx << "\n"
          << "          ^rh_" << pfx << ":\n"
          << "            %r_" << pfx << " = spirv.Load \"Function\" %v_r : i32\n"
          << "            %rlt_" << pfx << " = spirv.ULessThan %r_" << pfx << ", %c3 : i32\n"
          << "            spirv.BranchConditional %rlt_" << pfx << ", ^rb_" << pfx << ", ^re_"
          << pfx << "\n"
          << "          ^rb_" << pfx << ":\n"
          << "            %oh_" << pfx << " = spirv.IAdd %ohb_" << pfx << ", %r_" << pfx << " : i32\n"
          << "            %hok_" << pfx << " = spirv.ULessThan %oh_" << pfx << ", %oH : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %hok_" << pfx << ", ^hg_" << pfx << ", ^he_"
          << pfx << "\n"
          << "            ^hg_" << pfx << ":\n"
          << "              %or0_" << pfx << " = spirv.IMul %oh_" << pfx << ", %oW : i32\n"
          << "              %or_" << pfx << " = spirv.IAdd " << op_ssa << ", %or0_" << pfx << " : i32\n";
      const std::string wks[3] = {"%w0k_" + pfx, "%w1k_" + pfx, "%w2k_" + pfx};
      const std::string wcs[3] = {"%ow0_" + pfx, "%ow1_" + pfx, "%ow2_" + pfx};
      for (int kw = 0; kw < 3; ++kw) {
        const std::string tp = pfx + "_w" + std::to_string(kw);
        out << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional " << wks[kw] << ", ^wl_" << tp << ", ^we_"
            << tp << "\n"
            << "              ^wl_" << tp << ":\n"
            << "                %oi_" << tp << " = spirv.IAdd %or_" << pfx << ", " << wcs[kw]
            << " : i32\n"
            << "                %ip_" << tp << " = spirv.AccessChain %b2_v2i[%c0, %oi_" << tp
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                %iv_" << tp << " = spirv.Load \"StorageBuffer\" %ip_" << tp
            << " : vector<2xi32>\n"
            << "                %lo_" << tp << " = spirv.CompositeExtract %iv_" << tp
            << "[0 : i32] : vector<2xi32>\n"
            << "                %hi_" << tp << " = spirv.CompositeExtract %iv_" << tp
            << "[1 : i32] : vector<2xi32>\n"
            << "                %xr_" << tp << " = spirv.BitwiseXor %lo_" << tp << ", %tgt_" << pfx
            << " : i32\n"
            << "                %orv_" << tp << " = spirv.BitwiseOr %xr_" << tp << ", %hi_" << tp
            << " : i32\n"
            << "                %ht_" << tp << " = spirv.IEqual %orv_" << tp << ", %c0 : i32\n"
            << "                spirv.mlir.selection {\n"
            << "                  spirv.BranchConditional %ht_" << tp << ", ^ad_" << tp << ", ^sk_"
            << tp << "\n"
            << "                ^ad_" << tp << ":\n";
        emit_compact_p2_load_sc(out, tp, dt_mode, "%b1_f32", "%b1_i16", "%oi_" + tp, "%go_" + tp);
        out << "                  %a0_" << tp << " = spirv.Load \"Function\" %v_acc : f32\n"
            << "                  %a1_" << tp << " = spirv.FAdd %a0_" << tp << ", %go_" << tp
            << " : f32\n"
            << "                  spirv.Store \"Function\" %v_acc, %a1_" << tp << " : f32\n"
            << "                  spirv.Branch ^sk_" << tp << "\n"
            << "                ^sk_" << tp << ":\n"
            << "                  spirv.mlir.merge\n"
            << "                }\n"
            << "                spirv.Branch ^we_" << tp << "\n"
            << "              ^we_" << tp << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n";
      }
      out << "              spirv.Branch ^he_" << pfx << "\n"
          << "            ^he_" << pfx << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^rc_" << pfx << "\n"
          << "          ^rc_" << pfx << ":\n"
          << "            %rn_" << pfx << " = spirv.IAdd %r_" << pfx << ", %c1 : i32\n"
          << "            spirv.Store \"Function\" %v_r, %rn_" << pfx << " : i32\n"
          << "            spirv.Branch ^rh_" << pfx << "\n"
          << "          ^re_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %fin_" << pfx << " = spirv.Load \"Function\" %v_acc : f32\n";
      emit_compact_p2_store_sc(out, pfx + "st", dt_mode, iidx_ssa, "%fin_" + pfx);
    };

    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %is_vec, ^b_vec, ^b_leg\n"
        // Fast Path: bit7=0x80 (4 horizontal input pixels/thread, 2x 16B v4i index loads, 16B/8B store!)
        << "      ^b_vec:\n"
        << "        %bvq = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "        %bvq_ok = spirv.INotEqual %bvq, %c0 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %bvq_ok, ^bv_go, ^bv_end\n"
        << "        ^bv_go:\n"
        << "          %bvt = spirv.UMod %gidx, %bvq : i32\n"
        << "          %bvt0 = spirv.UDiv %gidx, %bvq : i32\n"
        << "          %bvih = spirv.UMod %bvt0, %H : i32\n"
        << "          %bvnc = spirv.UDiv %bvt0, %H : i32\n"
        << "          %bvop = spirv.IMul %bvnc, %oHW : i32\n"
        << "          %bviw0 = spirv.ShiftLeftLogical %bvt, %c2 : i32, i32\n"
        << "          %bvib = spirv.ShiftLeftLogical %gidx, %c2 : i32, i32\n"
        << "          %bv_hasl = spirv.UGreaterThan %bviw0, %c0 : i32\n"
        << "          %bv_iwp4 = spirv.IAdd %bviw0, %c4 : i32\n"
        << "          %bv_hasr = spirv.ULessThan %bv_iwp4, %W : i32\n"
        << "          %bv_hp = spirv.IAdd %bvih, %padH : i32\n"
        << "          %bv_ohb = spirv.ISub %bv_hp, %c2 : i32\n"
        << "          %bv_tgw = spirv.IMul %bvih, %W : i32\n"
        << "          %bv_tgt0 = spirv.IAdd %bv_tgw, %bviw0 : i32\n"
        << "          %bv_tgt3 = spirv.IAdd %bv_tgt0, %c3 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^bv_f32, ^bv_16\n";
    auto emit_mp3s1_bv_dt = [&](const std::string& dtag, int dt_mode) {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %vec_fast, ^bvf_" << dtag << ", ^bvb_" << dtag
          << "\n"
          << "          ^bvf_" << dtag << ":\n";
      for (int q = 0; q < 4; ++q) {
        out << "            spirv.Store \"Function\" %v_a" << q << ", %z_f : f32\n";
      }
      out << "            spirv.Store \"Function\" %v_r, %c0 : i32\n"
          << "            spirv.mlir.loop control(DontUnroll) {\n"
          << "              spirv.Branch ^brh_" << dtag << "\n"
          << "            ^brh_" << dtag << ":\n"
          << "              %r_" << dtag << " = spirv.Load \"Function\" %v_r : i32\n"
          << "              %rlt_" << dtag << " = spirv.ULessThan %r_" << dtag << ", %c3 : i32\n"
          << "              spirv.BranchConditional %rlt_" << dtag << ", ^brb_" << dtag << ", ^bre_"
          << dtag << "\n"
          << "            ^brb_" << dtag << ":\n"
          << "              %oh_" << dtag << " = spirv.IAdd %bv_ohb, %r_" << dtag << " : i32\n"
          << "              %hok_" << dtag << " = spirv.ULessThan %oh_" << dtag << ", %oH : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %hok_" << dtag << ", ^bhg_" << dtag << ", ^bhe_"
          << dtag << "\n"
          << "              ^bhg_" << dtag << ":\n"
          << "                %or0_" << dtag << " = spirv.IMul %oh_" << dtag << ", %oW : i32\n"
          << "                %or_" << dtag << " = spirv.IAdd %bvop, %or0_" << dtag << " : i32\n"
          << "                %o0_" << dtag << " = spirv.IAdd %or_" << dtag << ", %bviw0 : i32\n"
          << "                %vidx_" << dtag << " = spirv.ShiftRightLogical %o0_" << dtag
          << ", %c2 : i32, i32\n"
          << "                %iv0_" << dtag << " = spirv.ShiftLeftLogical %vidx_" << dtag
          << ", %c1 : i32, i32\n"
          << "                %iv1_" << dtag << " = spirv.IAdd %iv0_" << dtag << ", %c1 : i32\n"
          << "                %ip0_" << dtag << " = spirv.AccessChain %b2_v4i[%c0, %iv0_" << dtag
          << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                %ip1_" << dtag << " = spirv.AccessChain %b2_v4i[%c0, %iv1_" << dtag
          << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                %ix0_" << dtag << " = spirv.Load \"StorageBuffer\" %ip0_" << dtag
          << " : vector<4xi32>\n"
          << "                %ix1_" << dtag << " = spirv.Load \"StorageBuffer\" %ip1_" << dtag
          << " : vector<4xi32>\n";
      std::string gv[4];
      for (int q = 0; q < 4; ++q) gv[q] = "%g" + std::to_string(q) + "_" + dtag;
      if (dt_mode == 0) {
        out << "                %gp_" << dtag << " = spirv.AccessChain %b1_v4f[%c0, %vidx_" << dtag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                %vg_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag
            << " : vector<4xf32>\n";
        for (int q = 0; q < 4; ++q) {
          out << "                " << gv[q] << " = spirv.CompositeExtract %vg_" << dtag << "[" << q
              << " : i32] : vector<4xf32>\n";
        }
      } else {
        out << "                %gp_" << dtag << " = spirv.AccessChain %b1_v2i[%c0, %vidx_" << dtag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                %vg_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag
            << " : vector<2xi32>\n"
            << "                %gw0_" << dtag << " = spirv.CompositeExtract %vg_" << dtag
            << "[0 : i32] : vector<2xi32>\n"
            << "                %gw1_" << dtag << " = spirv.CompositeExtract %vg_" << dtag
            << "[1 : i32] : vector<2xi32>\n";
        b206::emit_unpack_word_16(out, dtag + "g0", dt_mode, "%gw0_" + dtag, gv[0], gv[1]);
        b206::emit_unpack_word_16(out, dtag + "g1", dt_mode, "%gw1_" + dtag, gv[2], gv[3]);
      }
      // Exact gather from center 4 outputs c0..c3 into v_a0..v_a3 (only valid window pairs!)
      //   c0 -> {0,1}, c1 -> {0,1,2}, c2 -> {1,2,3}, c3 -> {2,3}
      const int c_lo[4] = {0, 0, 1, 2};
      const int c_hi[4] = {1, 2, 3, 3};
      for (int c = 0; c < 4; ++c) {
        const std::string ct = dtag + "_c" + std::to_string(c);
        const std::string xv = (c < 2) ? ("%ix0_" + dtag) : ("%ix1_" + dtag);
        const int p = c & 1;
        out << "                %lo_" << ct << " = spirv.CompositeExtract " << xv << "[" << (2 * p)
            << " : i32] : vector<4xi32>\n"
            << "                %hi_" << ct << " = spirv.CompositeExtract " << xv << "["
            << (2 * p + 1) << " : i32] : vector<4xi32>\n"
            << "                %hz_" << ct << " = spirv.IEqual %hi_" << ct << ", %c0 : i32\n"
            << "                %df_" << ct << " = spirv.ISub %lo_" << ct << ", %bv_tgt0 : i32\n";
        for (int q = c_lo[c]; q <= c_hi[c]; ++q) {
          const std::string qt = ct + "_q" + std::to_string(q);
          out << "                %eq_" << qt << " = spirv.IEqual %df_" << ct << ", %c" << q
              << " : i32\n"
              << "                %ht_" << qt << " = spirv.LogicalAnd %hz_" << ct << ", %eq_" << qt
              << " : i1\n"
              << "                %ad_" << qt << " = spirv.Select %ht_" << qt << ", " << gv[c]
              << ", %z_f : i1, f32\n"
              << "                %ap_" << qt << " = spirv.Load \"Function\" %v_a" << q << " : f32\n"
              << "                %an_" << qt << " = spirv.FAdd %ap_" << qt << ", %ad_" << qt
              << " : f32\n"
              << "                spirv.Store \"Function\" %v_a" << q << ", %an_" << qt << " : f32\n";
        }
      }
      // Left halo output (o0 - 1) can ONLY contribute to v_a0 (tgt0)!
      out << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %bv_hasl, ^bl_" << dtag << ", ^ble_" << dtag
          << "\n"
          << "                ^bl_" << dtag << ":\n"
          << "                  %ol_" << dtag << " = spirv.ISub %o0_" << dtag << ", %c1 : i32\n"
          << "                  %ipl_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %ol_" << dtag
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  %ivl_" << dtag << " = spirv.Load \"StorageBuffer\" %ipl_" << dtag
          << " : vector<2xi32>\n"
          << "                  %lol_" << dtag << " = spirv.CompositeExtract %ivl_" << dtag
          << "[0 : i32] : vector<2xi32>\n"
          << "                  %hil_" << dtag << " = spirv.CompositeExtract %ivl_" << dtag
          << "[1 : i32] : vector<2xi32>\n"
          << "                  %xrl_" << dtag << " = spirv.BitwiseXor %lol_" << dtag
          << ", %bv_tgt0 : i32\n"
          << "                  %orl_" << dtag << " = spirv.BitwiseOr %xrl_" << dtag << ", %hil_"
          << dtag << " : i32\n"
          << "                  %htl_" << dtag << " = spirv.IEqual %orl_" << dtag << ", %c0 : i32\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %htl_" << dtag << ", ^adl_" << dtag
          << ", ^skl_" << dtag << "\n"
          << "                  ^adl_" << dtag << ":\n";
      emit_compact_p2_load_sc(out, dtag + "gl", dt_mode, "%b1_f32", "%b1_i16", "%ol_" + dtag,
                              "%gol_" + dtag);
      out << "                    %a0l_" << dtag << " = spirv.Load \"Function\" %v_a0 : f32\n"
          << "                    %a1l_" << dtag << " = spirv.FAdd %a0l_" << dtag << ", %gol_"
          << dtag << " : f32\n"
          << "                    spirv.Store \"Function\" %v_a0, %a1l_" << dtag << " : f32\n"
          << "                    spirv.Branch ^skl_" << dtag << "\n"
          << "                  ^skl_" << dtag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^ble_" << dtag << "\n"
          << "                ^ble_" << dtag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          // Right halo output (o0 + 4) can ONLY contribute to v_a3 (tgt3)!
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %bv_hasr, ^br_" << dtag << ", ^bre2_" << dtag
          << "\n"
          << "                ^br_" << dtag << ":\n"
          << "                  %orr_" << dtag << " = spirv.IAdd %o0_" << dtag << ", %c4 : i32\n"
          << "                  %ipr_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %orr_" << dtag
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  %ivr_" << dtag << " = spirv.Load \"StorageBuffer\" %ipr_" << dtag
          << " : vector<2xi32>\n"
          << "                  %lor_" << dtag << " = spirv.CompositeExtract %ivr_" << dtag
          << "[0 : i32] : vector<2xi32>\n"
          << "                  %hir_" << dtag << " = spirv.CompositeExtract %ivr_" << dtag
          << "[1 : i32] : vector<2xi32>\n"
          << "                  %xrr_" << dtag << " = spirv.BitwiseXor %lor_" << dtag
          << ", %bv_tgt3 : i32\n"
          << "                  %orrr_" << dtag << " = spirv.BitwiseOr %xrr_" << dtag << ", %hir_"
          << dtag << " : i32\n"
          << "                  %htr_" << dtag << " = spirv.IEqual %orrr_" << dtag << ", %c0 : i32\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %htr_" << dtag << ", ^adr_" << dtag
          << ", ^skr_" << dtag << "\n"
          << "                  ^adr_" << dtag << ":\n";
      emit_compact_p2_load_sc(out, dtag + "gr", dt_mode, "%b1_f32", "%b1_i16", "%orr_" + dtag,
                              "%gor_" + dtag);
      out << "                    %a0r_" << dtag << " = spirv.Load \"Function\" %v_a3 : f32\n"
          << "                    %a1r_" << dtag << " = spirv.FAdd %a0r_" << dtag << ", %gor_"
          << dtag << " : f32\n"
          << "                    spirv.Store \"Function\" %v_a3, %a1r_" << dtag << " : f32\n"
          << "                    spirv.Branch ^skr_" << dtag << "\n"
          << "                  ^skr_" << dtag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^bre2_" << dtag << "\n"
          << "                ^bre2_" << dtag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^bhe_" << dtag << "\n"
          << "              ^bhe_" << dtag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^brc_" << dtag << "\n"
          << "            ^brc_" << dtag << ":\n"
          << "              %rn_" << dtag << " = spirv.IAdd %r_" << dtag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_r, %rn_" << dtag << " : i32\n"
          << "              spirv.Branch ^brh_" << dtag << "\n"
          << "            ^bre_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
      for (int q = 0; q < 4; ++q) {
        out << "            %ra" << q << "_" << dtag << " = spirv.Load \"Function\" %v_a" << q
            << " : f32\n";
      }
      if (dt_mode == 0) {
        out << "            %ov_" << dtag << " = spirv.CompositeConstruct %ra0_" << dtag << ", %ra1_"
            << dtag << ", %ra2_" << dtag << ", %ra3_" << dtag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "            %dp_" << dtag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : "
            << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<4xf32>\n";
      } else {
        b206::emit_pack2_16(out, dtag + "p0", dt_mode, "%ra0_" + dtag, "%ra1_" + dtag,
                            "%pk0_" + dtag);
        b206::emit_pack2_16(out, dtag + "p1", dt_mode, "%ra2_" + dtag, "%ra3_" + dtag,
                            "%pk1_" + dtag);
        out << "            %ov_" << dtag << " = spirv.CompositeConstruct %pk0_" << dtag << ", %pk1_"
            << dtag << " : (i32, i32) -> vector<2xi32>\n"
            << "            %dp_" << dtag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
            << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << dtag << ", %ov_" << dtag
            << " : vector<2xi32>\n";
      }
      out << "            spirv.Branch ^bvdn_" << dtag << "\n"
          // Fallback inside bit7=0x80 when padW!=1 or W!=oW (still 100% exact!)
          << "          ^bvb_" << dtag << ":\n"
          << "            spirv.Store \"Function\" %v_bk, %c0 : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^bblh_" << dtag << "\n"
          << "            ^bblh_" << dtag << ":\n"
          << "              %bk_" << dtag << " = spirv.Load \"Function\" %v_bk : i32\n"
          << "              %bkl_" << dtag << " = spirv.ULessThan %bk_" << dtag << ", %c4 : i32\n"
          << "              spirv.BranchConditional %bkl_" << dtag << ", ^bblb_" << dtag << ", ^bble_"
          << dtag << "\n"
          << "            ^bblb_" << dtag << ":\n"
          << "              %iwk_" << dtag << " = spirv.IAdd %bviw0, %bk_" << dtag << " : i32\n"
          << "              %iik_" << dtag << " = spirv.IAdd %bvib, %bk_" << dtag << " : i32\n";
      emit_mp3s1_bwd_sc(dtag + "_bl", dt_mode, "%bvop", "%bvih", "%iwk_" + dtag, "%iik_" + dtag);
      out << "              spirv.Branch ^bblc_" << dtag << "\n"
          << "            ^bblc_" << dtag << ":\n"
          << "              %bkn_" << dtag << " = spirv.IAdd %bk_" << dtag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_bk, %bkn_" << dtag << " : i32\n"
          << "              spirv.Branch ^bblh_" << dtag << "\n"
          << "            ^bble_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^bvdn_" << dtag << "\n"
          << "          ^bvdn_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "          ^bv_f32:\n";
    emit_mp3s1_bv_dt("bv32", 0);
    out << "            spirv.Branch ^bv_d\n"
        << "          ^bv_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^bv_bf, ^bv_f16\n"
        << "            ^bv_bf:\n";
    emit_mp3s1_bv_dt("bvbf", 1);
    out << "              spirv.Branch ^bv_16d\n"
        << "            ^bv_f16:\n";
    emit_mp3s1_bv_dt("bv16", 2);
    out << "              spirv.Branch ^bv_16d\n"
        << "            ^bv_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^bv_d\n"
        << "          ^bv_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^bv_end\n"
        << "        ^bv_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^b_done\n"
        // General scalar bwd (bit7=0): arbitrary H, W, oH, oW, padH, padW!
        << "      ^b_leg:\n"
        << "        %iw = spirv.UMod %gidx, %W : i32\n"
        << "        %t0 = spirv.UDiv %gidx, %W : i32\n"
        << "        %ih = spirv.UMod %t0, %H : i32\n"
        << "        %nc = spirv.UDiv %t0, %H : i32\n"
        << "        %op = spirv.IMul %nc, %oHW : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^bl_f32, ^bl_16\n"
        << "        ^bl_f32:\n";
    emit_mp3s1_bwd_sc("bl32", 0, "%op", "%ih", "%iw", "%gidx");
    out << "          spirv.Branch ^bl_d\n"
        << "        ^bl_16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^bl_bf, ^bl_f16\n"
        << "          ^bl_bf:\n";
    emit_mp3s1_bwd_sc("blbf", 1, "%op", "%ih", "%iw", "%gidx");
    out << "            spirv.Branch ^bl_16d\n"
        << "          ^bl_f16:\n";
    emit_mp3s1_bwd_sc("bl16", 2, "%op", "%ih", "%iw", "%gidx");
    out << "            spirv.Branch ^bl_16d\n"
        << "          ^bl_16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^bl_d\n"
        << "        ^bl_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^b_done\n"
        << "      ^b_done:\n"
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
      << "@arg0_f32, @arg0_i16, @arg0_v4f, @arg0_v2i, "
      << (!is_bwd ? "@arg1_v2i, @arg1_v4i, @arg2_f32, @arg2_i16, @arg2_v4f, @arg2_v2i, "
                  : "@arg1_f32, @arg1_i16, @arg1_v4f, @arg1_v2i, @arg2_v2i, @arg2_v4i, ")
      << "@arg3, @arg4, @arg5, @arg6\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
