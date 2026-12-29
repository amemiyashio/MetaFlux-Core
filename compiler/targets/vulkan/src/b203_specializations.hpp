// Batch 203 specialized SPIR-V 1.3/1.6 emitters (included inside lowering.cpp anonymous namespace):
//   1. build_mask_cond_mode11_fast_helper_mlir: Workgroup-parallel nonzero (sub=0,1,2) with
//      16B coalesced loads, subgroup shuffle scans, double-buffered LDS compaction, and
//      coalesced 64-bit stores (0 atomics, 0 Float64, 0 Int64).
//   2. build_general_maxpool2d_5x5s1_spirv_mlir: 2D separable LDS-tiled 5x5 s=1 maxpool fwd/bwd.
//   3. build_general_avgpool2d_3x3s1_spirv_mlir: 2D LDS-tiled register-sliding 3x3 s=1 avgpool fwd/bwd.

std::string build_mask_cond_mode11_fast_helper_mlir(
    std::uint32_t bdim_u, const std::string& sym_b0, const std::string& t_b0,
    const std::string& sym_b1, const std::string& t_b1,
    const std::array<std::string, 15>& sym_sc, const std::array<std::string, 15>& t_sc) {
  const std::string sb_v4 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const std::string sb_v2 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const std::string sb_i32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
  const std::uint32_t max_nw = bdim_u / 32U;
  const std::string wg_ws_ty = "!spirv.ptr<!spirv.array<64 x i32>, Workgroup>";
  const std::string p_wg_i32 = "!spirv.ptr<i32, Workgroup>";

  std::ostringstream hs;
  hs << "spirv.module Logical Vulkan requires #spirv.vce<v1.3, ["
     << "Shader, Int8, StorageBuffer8BitAccess, "
     << "GroupNonUniform, GroupNonUniformBallot, GroupNonUniformShuffle], ["
     << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage]> {\n"
     << "  spirv.GlobalVariable @" << sym_b0 << " bind(0, 0) : " << t_b0 << "\n"
     << "  spirv.GlobalVariable @__mf_m11_arg0_i32 bind(0, 0) : " << sb_i32 << "\n"
     << "  spirv.GlobalVariable @__mf_m11_arg0_v2i bind(0, 0) : " << sb_v2 << "\n"
     << "  spirv.GlobalVariable @" << sym_b1 << " bind(0, 1) : " << t_b1 << "\n"
     << "  spirv.GlobalVariable @__mf_m3_arg1_v4 bind(0, 1) {non_writable} : " << sb_v4 << "\n"
     << "  spirv.GlobalVariable @__mf_m11_arg1_v2i bind(0, 1) {non_writable} : " << sb_v2 << "\n";
  for (std::size_t b = 4U; b <= 14U; ++b) {
    hs << "  spirv.GlobalVariable @" << sym_sc[b] << " bind(0, " << b << ") : " << t_sc[b] << "\n";
  }
  hs << "  spirv.GlobalVariable @__mf_m3_sg_size built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
     << "  spirv.GlobalVariable @__mf_m11_lds_ws : " << wg_ws_ty << "\n"
     << "  spirv.func @__mf_mask_cond_mode11_fast(%tid: i32, %bid: i32) \"None\" {\n"
     << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %v_acc = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %v_tot = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %v_bnk = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %v_dst = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %v_msk = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %v_nz = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %v_sc0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
     << "    %c0 = spirv.Constant 0 : i32\n"
     << "    %c1 = spirv.Constant 1 : i32\n"
     << "    %c2 = spirv.Constant 2 : i32\n"
     << "    %c3 = spirv.Constant 3 : i32\n"
     << "    %c4 = spirv.Constant 4 : i32\n"
     << "    %c5 = spirv.Constant 5 : i32\n"
     << "    %c6 = spirv.Constant 6 : i32\n"
     << "    %c7 = spirv.Constant 7 : i32\n"
     << "    %c8 = spirv.Constant 8 : i32\n"
     << "    %c12 = spirv.Constant 12 : i32\n"
     << "    %c13 = spirv.Constant 13 : i32\n"
     << "    %c14 = spirv.Constant 14 : i32\n"
     << "    %c15 = spirv.Constant 15 : i32\n"
     << "    %c16 = spirv.Constant 16 : i32\n"
     << "    %c24 = spirv.Constant 24 : i32\n"
     << "    %c31 = spirv.Constant 31 : i32\n"
     << "    %c32 = spirv.Constant 32 : i32\n"
     << "    %c64 = spirv.Constant 64 : i32\n"
     << "    %cm1 = spirv.Constant -1 : i32\n"
     << "    %c_bdim = spirv.Constant " << bdim_u << " : i32\n"
     << "    %c_bdim2 = spirv.Constant " << (2U * bdim_u) << " : i32\n"
     << "    %c_bdim3 = spirv.Constant " << (3U * bdim_u) << " : i32\n"
     << "    %c_bdim4 = spirv.Constant " << (4U * bdim_u) << " : i32\n"
     << "    %c_ch16 = spirv.Constant " << (16U * bdim_u) << " : i32\n"
     << "    %c_ch8 = spirv.Constant " << (8U * bdim_u) << " : i32\n"
     << "    %c_ch4 = spirv.Constant " << (4U * bdim_u) << " : i32\n"
     << "    %c_ch2 = spirv.Constant " << (2U * bdim_u) << " : i32\n"
     << "    %c_abs32 = spirv.Constant 2147483647 : i32\n"
     << "    %c_abs16 = spirv.Constant 32767 : i32\n"
     << "    %c_abs16x2 = spirv.Constant 2147450879 : i32\n"
     << "    %c_80b = spirv.Constant -2139062144 : i32\n"
     << "    %c_7fb = spirv.Constant 2139062143 : i32\n"
     << "    %c_80h = spirv.Constant -2147450880 : i32\n"
     << "    %c_ffff = spirv.Constant 65535 : i32\n"
     << "    %c_nibmul = spirv.Constant 16909320 : i32\n"
     << "    %c_5555 = spirv.Constant 21845 : i32\n"
     << "    %c_3333 = spirv.Constant 13107 : i32\n"
     << "    %c_0f0f = spirv.Constant 3855 : i32\n"
     << "    %c_55555555 = spirv.Constant 1431655765 : i32\n"
     << "    %c_33333333 = spirv.Constant 858993459 : i32\n"
     << "    %c_0f0f0f0f = spirv.Constant 252645135 : i32\n"
     << "    %c_01010101 = spirv.Constant 16843009 : i32\n"
     << "    %c0_i8 = spirv.Constant 0 : i8\n"
     << "    %b0_i32 = spirv.mlir.addressof @__mf_m11_arg0_i32 : " << sb_i32 << "\n"
     << "    %b0_v2 = spirv.mlir.addressof @__mf_m11_arg0_v2i : " << sb_v2 << "\n"
     << "    %b1 = spirv.mlir.addressof @" << sym_b1 << " : " << t_b1 << "\n"
     << "    %b1_v4 = spirv.mlir.addressof @__mf_m3_arg1_v4 : " << sb_v4 << "\n"
     << "    %b1_v2 = spirv.mlir.addressof @__mf_m11_arg1_v2i : " << sb_v2 << "\n"
     << "    %lds_ws = spirv.mlir.addressof @__mf_m11_lds_ws : " << wg_ws_ty << "\n"
     << "    %sg_p = spirv.mlir.addressof @__mf_m3_sg_size : !spirv.ptr<i32, Input>\n"
     << "    %sg_sz = spirv.Load \"Input\" %sg_p : i32\n";
  for (std::size_t b = 4U; b <= 14U; ++b) {
    hs << "    %p" << b << " = spirv.mlir.addressof @" << sym_sc[b] << " : " << t_sc[b] << "\n"
       << "    %p" << b << "_0 = spirv.AccessChain %p" << b << "[%c0] : " << t_sc[b]
       << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
       << "    %a" << b << " = spirv.Load \"StorageBuffer\" %p" << b << "_0 : i32\n";
  }

  // Decode flags: sub=(a5>>8)&15, eb_raw=(a5>>4)&31, pred_op=(a5>>12)&15
  hs << "    %sub_s = spirv.ShiftRightLogical %a5, %c8 : i32, i32\n"
     << "    %sub = spirv.BitwiseAnd %sub_s, %c15 : i32\n"
     << "    %is_s2 = spirv.IEqual %sub, %c2 : i32\n"
     << "    spirv.mlir.selection {\n"
     << "      spirv.BranchConditional %is_s2, ^m11_s2, ^m11_s01\n"
     // =========================================================================
     // sub == 2: Parallel ND coordinate unravel (v2i load + v2i stores, 8x fewer ops)
     // =========================================================================
     << "    ^m11_s2:\n"
     << "      %s2_wb = spirv.IMul %bid, %c_bdim : i32\n"
     << "      %s2_gid = spirv.IAdd %s2_wb, %tid : i32\n"
     << "      %s2_ok = spirv.ULessThan %s2_gid, %a4 : i32\n"
     << "      spirv.mlir.selection {\n"
     << "        spirv.BranchConditional %s2_ok, ^s2_go, ^s2_dn\n"
     << "      ^s2_go:\n"
     << "        %s2_fp = spirv.AccessChain %b1_v2[%c0, %s2_gid] : " << sb_v2
     << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
     << "        %s2_fv = spirv.Load \"StorageBuffer\" %s2_fp : vector<2xi32>\n"
     << "        %s2_flat = spirv.CompositeExtract %s2_fv[0 : i32] : vector<2xi32>\n"
     << "        %s2_ndm1 = spirv.ISub %a6, %c1 : i32\n"
     << "        %s2_rowb = spirv.IMul %s2_gid, %a6 : i32\n"
     << "        spirv.Store \"Function\" %v_k, %c0 : i32\n"
     << "        spirv.Store \"Function\" %v_acc, %s2_flat : i32\n"
     << "        spirv.mlir.loop {\n"
     << "          spirv.Branch ^s2_lh\n"
     << "        ^s2_lh:\n"
     << "          %s2_k = spirv.Load \"Function\" %v_k : i32\n"
     << "          %s2_lt = spirv.ULessThan %s2_k, %a6 : i32\n"
     << "          spirv.BranchConditional %s2_lt, ^s2_lb, ^s2_le\n"
     << "        ^s2_lb:\n"
     << "          %s2_cv = spirv.Load \"Function\" %v_acc : i32\n"
     << "          %s2_d = spirv.ISub %s2_ndm1, %s2_k : i32\n"
     << "          %s2_d0 = spirv.IEqual %s2_d, %c0 : i32\n"
     << "          %s2_d1 = spirv.IEqual %s2_d, %c1 : i32\n"
     << "          %s2_d2 = spirv.IEqual %s2_d, %c2 : i32\n"
     << "          %s2_d3 = spirv.IEqual %s2_d, %c3 : i32\n"
     << "          %s2_d4 = spirv.IEqual %s2_d, %c4 : i32\n"
     << "          %s2_d5 = spirv.IEqual %s2_d, %c5 : i32\n"
     << "          %s2_d6 = spirv.IEqual %s2_d, %c6 : i32\n"
     << "          %s2_sz6 = spirv.Select %s2_d6, %a13, %a14 : i1, i32\n"
     << "          %s2_sz5 = spirv.Select %s2_d5, %a12, %s2_sz6 : i1, i32\n"
     << "          %s2_sz4 = spirv.Select %s2_d4, %a11, %s2_sz5 : i1, i32\n"
     << "          %s2_sz3 = spirv.Select %s2_d3, %a10, %s2_sz4 : i1, i32\n"
     << "          %s2_sz2 = spirv.Select %s2_d2, %a9, %s2_sz3 : i1, i32\n"
     << "          %s2_sz1 = spirv.Select %s2_d1, %a8, %s2_sz2 : i1, i32\n"
     << "          %s2_sz0 = spirv.Select %s2_d0, %a7, %s2_sz1 : i1, i32\n"
     << "          %s2_szz = spirv.IEqual %s2_sz0, %c0 : i32\n"
     << "          %s2_szs = spirv.Select %s2_szz, %c1, %s2_sz0 : i1, i32\n"
     << "          %s2_crd = spirv.UMod %s2_cv, %s2_szs : i32\n"
     << "          %s2_nv = spirv.UDiv %s2_cv, %s2_szs : i32\n"
     << "          %s2_oel = spirv.IAdd %s2_rowb, %s2_d : i32\n"
     << "          %s2_ov = spirv.CompositeConstruct %s2_crd, %c0 : (i32, i32) -> vector<2xi32>\n"
     << "          %s2_op = spirv.AccessChain %b0_v2[%c0, %s2_oel] : " << sb_v2
     << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
     << "          spirv.Store \"StorageBuffer\" %s2_op, %s2_ov : vector<2xi32>\n"
     << "          spirv.Store \"Function\" %v_acc, %s2_nv : i32\n"
     << "          %s2_kn = spirv.IAdd %s2_k, %c1 : i32\n"
     << "          spirv.Store \"Function\" %v_k, %s2_kn : i32\n"
     << "          spirv.Branch ^s2_lc\n"
     << "        ^s2_lc:\n"
     << "          spirv.Branch ^s2_lh\n"
     << "        ^s2_le:\n"
     << "          spirv.mlir.merge\n"
     << "        }\n"
     << "        spirv.Branch ^s2_dn\n"
     << "      ^s2_dn:\n"
     << "        spirv.mlir.merge\n"
     << "      }\n"
     << "      spirv.Branch ^m11_done\n"
     // =========================================================================
     // sub == 0 (flat i64 indices) & sub == 1 (nonzero count), WG 0 parallel
     // =========================================================================
     << "    ^m11_s01:\n"
     << "      %is_b0 = spirv.IEqual %bid, %c0 : i32\n"
     << "      spirv.mlir.selection {\n"
     << "        spirv.BranchConditional %is_b0, ^b0_go, ^b0_dn\n"
     << "      ^b0_go:\n"
     << "        %eb_s = spirv.ShiftRightLogical %a5, %c4 : i32, i32\n"
     << "        %eb_raw = spirv.BitwiseAnd %eb_s, %c15 : i32\n"
     << "        %eb_z = spirv.IEqual %eb_raw, %c0 : i32\n"
     << "        %eb = spirv.Select %eb_z, %c1, %eb_raw : i1, i32\n"
     << "        %eb1 = spirv.IEqual %eb, %c1 : i32\n"
     << "        %eb2 = spirv.IEqual %eb, %c2 : i32\n"
     << "        %eb4 = spirv.IEqual %eb, %c4 : i32\n"
     << "        %po_s = spirv.ShiftRightLogical %a5, %c12 : i32, i32\n"
     << "        %po = spirv.BitwiseAnd %po_s, %c7 : i32\n"
     << "        %fb = spirv.BitwiseAnd %po, %c1 : i32\n"
     << "        %is_flt = spirv.INotEqual %fb, %c0 : i32\n"
     << "        %c64b = spirv.BitwiseAnd %po, %c2 : i32\n"
     << "        %cnt64 = spirv.INotEqual %c64b, %c0 : i32\n"
     << "        %mask32 = spirv.Select %is_flt, %c_abs32, %cm1 : i1, i32\n"
     << "        %mask16x2 = spirv.Select %is_flt, %c_abs16x2, %cm1 : i1, i32\n"
     << "        %mask16 = spirv.Select %is_flt, %c_abs16, %c_ffff : i1, i32\n"
     << "        %sg_sh = spirv.GL.FindILsb %sg_sz : i32\n"
     << "        %sg_msk = spirv.ISub %sg_sz, %c1 : i32\n"
     << "        %lane = spirv.BitwiseAnd %tid, %sg_msk : i32\n"
     << "        %wave = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
     << "        %nw = spirv.ShiftRightLogical %c_bdim, %sg_sh : i32, i32\n"
     << "        %is_last_ln = spirv.IEqual %lane, %sg_msk : i32\n"
     << "        %is_ln0 = spirv.IEqual %lane, %c0 : i32\n"
     << "        %is_sg64 = spirv.IEqual %sg_sz, %c64 : i32\n"
     << "        %is_cnt = spirv.INotEqual %sub, %c0 : i32\n";

  // Helper: SWAR 32-bit popcount -> out_cnt
  auto emit_popcnt32 = [&](const std::string& pfx, const std::string& x_ssa,
                           const std::string& out_ssa) {
    hs << "                %" << pfx << "_p0 = spirv.ShiftRightLogical " << x_ssa << ", %c1 : i32, i32\n"
       << "                %" << pfx << "_p1 = spirv.BitwiseAnd %" << pfx << "_p0, %c_55555555 : i32\n"
       << "                %" << pfx << "_p2 = spirv.ISub " << x_ssa << ", %" << pfx << "_p1 : i32\n"
       << "                %" << pfx << "_p3 = spirv.BitwiseAnd %" << pfx << "_p2, %c_33333333 : i32\n"
       << "                %" << pfx << "_p4 = spirv.ShiftRightLogical %" << pfx << "_p2, %c2 : i32, i32\n"
       << "                %" << pfx << "_p5 = spirv.BitwiseAnd %" << pfx << "_p4, %c_33333333 : i32\n"
       << "                %" << pfx << "_p6 = spirv.IAdd %" << pfx << "_p3, %" << pfx << "_p5 : i32\n"
       << "                %" << pfx << "_p7 = spirv.ShiftRightLogical %" << pfx << "_p6, %c4 : i32, i32\n"
       << "                %" << pfx << "_p8 = spirv.IAdd %" << pfx << "_p6, %" << pfx << "_p7 : i32\n"
       << "                %" << pfx << "_p9 = spirv.BitwiseAnd %" << pfx << "_p8, %c_0f0f0f0f : i32\n"
       << "                %" << pfx << "_pm = spirv.IMul %" << pfx << "_p9, %c_01010101 : i32\n"
       << "                " << out_ssa << " = spirv.ShiftRightLogical %" << pfx << "_pm, %c24 : i32, i32\n";
  };

  // Helper: SWAR 16-bit popcount (0..65535) -> out_cnt (0..16)
  auto emit_popcnt16 = [&](const std::string& pfx, const std::string& x_ssa,
                           const std::string& out_ssa) {
    hs << "                %" << pfx << "_q0 = spirv.ShiftRightLogical " << x_ssa << ", %c1 : i32, i32\n"
       << "                %" << pfx << "_q1 = spirv.BitwiseAnd %" << pfx << "_q0, %c_5555 : i32\n"
       << "                %" << pfx << "_q2 = spirv.ISub " << x_ssa << ", %" << pfx << "_q1 : i32\n"
       << "                %" << pfx << "_q3 = spirv.BitwiseAnd %" << pfx << "_q2, %c_3333 : i32\n"
       << "                %" << pfx << "_q4 = spirv.ShiftRightLogical %" << pfx << "_q2, %c2 : i32, i32\n"
       << "                %" << pfx << "_q5 = spirv.BitwiseAnd %" << pfx << "_q4, %c_3333 : i32\n"
       << "                %" << pfx << "_q6 = spirv.IAdd %" << pfx << "_q3, %" << pfx << "_q5 : i32\n"
       << "                %" << pfx << "_q7 = spirv.ShiftRightLogical %" << pfx << "_q6, %c4 : i32, i32\n"
       << "                %" << pfx << "_q8 = spirv.IAdd %" << pfx << "_q6, %" << pfx << "_q7 : i32\n"
       << "                %" << pfx << "_q9 = spirv.BitwiseAnd %" << pfx << "_q8, %c_0f0f : i32\n"
       << "                %" << pfx << "_qa = spirv.ShiftRightLogical %" << pfx << "_q9, %c8 : i32, i32\n"
       << "                %" << pfx << "_qb = spirv.IAdd %" << pfx << "_q9, %" << pfx << "_qa : i32\n"
       << "                " << out_ssa << " = spirv.BitwiseAnd %" << pfx << "_qb, %c31 : i32\n";
  };

  // Helper: count nonzero elements in a vector<4xi32> for eb in {1, 2, 4, 8}
  auto emit_v4_cnt = [&](const std::string& pfx, int eb_c, const std::string& v_ssa,
                         const std::string& out_cnt) {
    for (int w = 0; w < 4; ++w) {
      hs << "                %" << pfx << "_w" << w << " = spirv.CompositeExtract " << v_ssa
         << "[" << w << " : i32] : vector<4xi32>\n";
    }
    if (eb_c == 1) {
      for (int w = 0; w < 4; ++w) {
        const std::string ws = pfx + "_b" + std::to_string(w);
        hs << "                %" << ws << "_h = spirv.BitwiseAnd %" << pfx << "_w" << w << ", %c_80b : i32\n"
           << "                %" << ws << "_l0 = spirv.BitwiseAnd %" << pfx << "_w" << w << ", %c_7fb : i32\n"
           << "                %" << ws << "_l1 = spirv.IAdd %" << ws << "_l0, %c_7fb : i32\n"
           << "                %" << ws << "_o = spirv.BitwiseOr %" << ws << "_h, %" << ws << "_l1 : i32\n"
           << "                %" << ws << "_7 = spirv.BitwiseAnd %" << ws << "_o, %c_80b : i32\n"
           << "                %" << ws << "_s = spirv.ShiftRightLogical %" << ws << "_7, %c"
           << (7 - w) << " : i32, i32\n";
      }
      hs << "                %" << pfx << "_o01 = spirv.BitwiseOr %" << pfx << "_b0_s, %" << pfx << "_b1_s : i32\n"
         << "                %" << pfx << "_o23 = spirv.BitwiseOr %" << pfx << "_b2_s, %" << pfx << "_b3_s : i32\n"
         << "                %" << pfx << "_mall = spirv.BitwiseOr %" << pfx << "_o01, %" << pfx << "_o23 : i32\n";
      emit_popcnt32(pfx + "_pc", "%" + pfx + "_mall", out_cnt);
    } else if (eb_c == 2) {
      for (int w = 0; w < 4; ++w) {
        const std::string ws = pfx + "_h" + std::to_string(w);
        hs << "                %" << ws << "_m = spirv.BitwiseAnd %" << pfx << "_w" << w << ", %mask16x2 : i32\n"
           << "                %" << ws << "_hi = spirv.BitwiseAnd %" << ws << "_m, %c_80h : i32\n"
           << "                %" << ws << "_l0 = spirv.BitwiseAnd %" << ws << "_m, %c_abs16x2 : i32\n"
           << "                %" << ws << "_l1 = spirv.IAdd %" << ws << "_l0, %c_abs16x2 : i32\n"
           << "                %" << ws << "_o = spirv.BitwiseOr %" << ws << "_hi, %" << ws << "_l1 : i32\n"
           << "                %" << ws << "_15 = spirv.BitwiseAnd %" << ws << "_o, %c_80h : i32\n"
           << "                %" << ws << "_s = spirv.ShiftRightLogical %" << ws << "_15, %c"
           << (15 - w) << " : i32, i32\n";
      }
      hs << "                %" << pfx << "_o01 = spirv.BitwiseOr %" << pfx << "_h0_s, %" << pfx << "_h1_s : i32\n"
         << "                %" << pfx << "_o23 = spirv.BitwiseOr %" << pfx << "_h2_s, %" << pfx << "_h3_s : i32\n"
         << "                %" << pfx << "_mall = spirv.BitwiseOr %" << pfx << "_o01, %" << pfx << "_o23 : i32\n";
      emit_popcnt32(pfx + "_pc", "%" + pfx + "_mall", out_cnt);
    } else if (eb_c == 4) {
      for (int w = 0; w < 4; ++w) {
        hs << "                %" << pfx << "_m" << w << " = spirv.BitwiseAnd %" << pfx << "_w" << w << ", %mask32 : i32\n"
           << "                %" << pfx << "_n" << w << " = spirv.INotEqual %" << pfx << "_m" << w << ", %c0 : i32\n"
           << "                %" << pfx << "_c" << w << " = spirv.Select %" << pfx << "_n" << w << ", %c1, %c0 : i1, i32\n";
      }
      hs << "                %" << pfx << "_s01 = spirv.IAdd %" << pfx << "_c0, %" << pfx << "_c1 : i32\n"
         << "                %" << pfx << "_s23 = spirv.IAdd %" << pfx << "_c2, %" << pfx << "_c3 : i32\n"
         << "                " << out_cnt << " = spirv.IAdd %" << pfx << "_s01, %" << pfx << "_s23 : i32\n";
    } else {
      hs << "                %" << pfx << "_h0 = spirv.BitwiseAnd %" << pfx << "_w1, %mask32 : i32\n"
         << "                %" << pfx << "_q0 = spirv.BitwiseOr %" << pfx << "_w0, %" << pfx << "_h0 : i32\n"
         << "                %" << pfx << "_n0 = spirv.INotEqual %" << pfx << "_q0, %c0 : i32\n"
         << "                %" << pfx << "_c0 = spirv.Select %" << pfx << "_n0, %c1, %c0 : i1, i32\n"
         << "                %" << pfx << "_h1 = spirv.BitwiseAnd %" << pfx << "_w3, %mask32 : i32\n"
         << "                %" << pfx << "_q1 = spirv.BitwiseOr %" << pfx << "_w2, %" << pfx << "_h1 : i32\n"
         << "                %" << pfx << "_n1 = spirv.INotEqual %" << pfx << "_q1, %c0 : i32\n"
         << "                %" << pfx << "_c1 = spirv.Select %" << pfx << "_n1, %c1, %c0 : i1, i32\n"
         << "                " << out_cnt << " = spirv.IAdd %" << pfx << "_c0, %" << pfx << "_c1 : i32\n";
    }
  };

  // Helper: build exact bitmask (16/8/4/2 bits) and popcount from vector<4xi32>
  auto emit_v4_mask_cnt = [&](const std::string& pfx, int eb_c, const std::string& v_ssa,
                              const std::string& out_m, const std::string& out_c) {
    for (int w = 0; w < 4; ++w) {
      hs << "                %" << pfx << "_w" << w << " = spirv.CompositeExtract " << v_ssa
         << "[" << w << " : i32] : vector<4xi32>\n";
    }
    if (eb_c == 1) {
      for (int w = 0; w < 4; ++w) {
        const std::string ws = pfx + "_b" + std::to_string(w);
        hs << "                %" << ws << "_h = spirv.BitwiseAnd %" << pfx << "_w" << w << ", %c_80b : i32\n"
           << "                %" << ws << "_l0 = spirv.BitwiseAnd %" << pfx << "_w" << w << ", %c_7fb : i32\n"
           << "                %" << ws << "_l1 = spirv.IAdd %" << ws << "_l0, %c_7fb : i32\n"
           << "                %" << ws << "_o = spirv.BitwiseOr %" << ws << "_h, %" << ws << "_l1 : i32\n"
           << "                %" << ws << "_7 = spirv.BitwiseAnd %" << ws << "_o, %c_80b : i32\n"
           << "                %" << ws << "_x = spirv.ShiftRightLogical %" << ws << "_7, %c7 : i32, i32\n"
           << "                %" << ws << "_p = spirv.IMul %" << ws << "_x, %c_nibmul : i32\n"
           << "                %" << ws << "_n0 = spirv.ShiftRightLogical %" << ws << "_p, %c24 : i32, i32\n"
           << "                %" << ws << "_n = spirv.BitwiseAnd %" << ws << "_n0, %c15 : i32\n";
      }
      hs << "                %" << pfx << "_s1 = spirv.ShiftLeftLogical %" << pfx << "_b1_n, %c4 : i32, i32\n"
         << "                %" << pfx << "_s2 = spirv.ShiftLeftLogical %" << pfx << "_b2_n, %c8 : i32, i32\n"
         << "                %" << pfx << "_s3 = spirv.ShiftLeftLogical %" << pfx << "_b3_n, %c12 : i32, i32\n"
         << "                %" << pfx << "_m01 = spirv.BitwiseOr %" << pfx << "_b0_n, %" << pfx << "_s1 : i32\n"
         << "                %" << pfx << "_m23 = spirv.BitwiseOr %" << pfx << "_s2, %" << pfx << "_s3 : i32\n"
         << "                " << out_m << " = spirv.BitwiseOr %" << pfx << "_m01, %" << pfx << "_m23 : i32\n";
      emit_popcnt16(pfx + "_pc", out_m, out_c);
    } else if (eb_c == 2) {
      std::string bits[8];
      for (int w = 0; w < 4; ++w) {
        const std::string ws = pfx + "_h" + std::to_string(w);
        hs << "                %" << ws << "_m = spirv.BitwiseAnd %" << pfx << "_w" << w << ", %mask16x2 : i32\n"
           << "                %" << ws << "_lo = spirv.BitwiseAnd %" << ws << "_m, %c_ffff : i32\n"
           << "                %" << ws << "_hi = spirv.ShiftRightLogical %" << ws << "_m, %c16 : i32, i32\n"
           << "                %" << ws << "_n0 = spirv.INotEqual %" << ws << "_lo, %c0 : i32\n"
           << "                %" << ws << "_n1 = spirv.INotEqual %" << ws << "_hi, %c0 : i32\n"
           << "                %" << ws << "_c0 = spirv.Select %" << ws << "_n0, %c1, %c0 : i1, i32\n"
           << "                %" << ws << "_c1 = spirv.Select %" << ws << "_n1, %c1, %c0 : i1, i32\n";
        bits[2 * w] = "%" + ws + "_c0";
        bits[2 * w + 1] = "%" + ws + "_c1";
      }
      hs << "                %" << pfx << "_mk0 = spirv.IAdd " << bits[0] << ", %c0 : i32\n";
      std::string cm = "%" + pfx + "_mk0";
      for (int b = 1; b < 8; ++b) {
        hs << "                %" << pfx << "_sh" << b << " = spirv.ShiftLeftLogical " << bits[b]
           << ", %c" << b << " : i32, i32\n"
           << "                %" << pfx << "_mo" << b << " = spirv.BitwiseOr " << cm
           << ", %" << pfx << "_sh" << b << " : i32\n";
        cm = "%" + pfx + "_mo" + std::to_string(b);
      }
      hs << "                " << out_m << " = spirv.IAdd " << cm << ", %c0 : i32\n"
         << "                %" << pfx << "_ca = spirv.IAdd " << bits[0] << ", " << bits[1] << " : i32\n"
         << "                %" << pfx << "_cb = spirv.IAdd " << bits[2] << ", " << bits[3] << " : i32\n"
         << "                %" << pfx << "_cc = spirv.IAdd " << bits[4] << ", " << bits[5] << " : i32\n"
         << "                %" << pfx << "_cd = spirv.IAdd " << bits[6] << ", " << bits[7] << " : i32\n"
         << "                %" << pfx << "_cab = spirv.IAdd %" << pfx << "_ca, %" << pfx << "_cb : i32\n"
         << "                %" << pfx << "_ccd = spirv.IAdd %" << pfx << "_cc, %" << pfx << "_cd : i32\n"
         << "                " << out_c << " = spirv.IAdd %" << pfx << "_cab, %" << pfx << "_ccd : i32\n";
    } else if (eb_c == 4) {
      for (int w = 0; w < 4; ++w) {
        hs << "                %" << pfx << "_m" << w << " = spirv.BitwiseAnd %" << pfx << "_w" << w << ", %mask32 : i32\n"
           << "                %" << pfx << "_n" << w << " = spirv.INotEqual %" << pfx << "_m" << w << ", %c0 : i32\n"
           << "                %" << pfx << "_c" << w << " = spirv.Select %" << pfx << "_n" << w << ", %c1, %c0 : i1, i32\n";
      }
      hs << "                %" << pfx << "_s1 = spirv.ShiftLeftLogical %" << pfx << "_c1, %c1 : i32, i32\n"
         << "                %" << pfx << "_s2 = spirv.ShiftLeftLogical %" << pfx << "_c2, %c2 : i32, i32\n"
         << "                %" << pfx << "_s3 = spirv.ShiftLeftLogical %" << pfx << "_c3, %c3 : i32, i32\n"
         << "                %" << pfx << "_o01 = spirv.BitwiseOr %" << pfx << "_c0, %" << pfx << "_s1 : i32\n"
         << "                %" << pfx << "_o23 = spirv.BitwiseOr %" << pfx << "_s2, %" << pfx << "_s3 : i32\n"
         << "                " << out_m << " = spirv.BitwiseOr %" << pfx << "_o01, %" << pfx << "_o23 : i32\n"
         << "                %" << pfx << "_a01 = spirv.IAdd %" << pfx << "_c0, %" << pfx << "_c1 : i32\n"
         << "                %" << pfx << "_a23 = spirv.IAdd %" << pfx << "_c2, %" << pfx << "_c3 : i32\n"
         << "                " << out_c << " = spirv.IAdd %" << pfx << "_a01, %" << pfx << "_a23 : i32\n";
    } else {
      hs << "                %" << pfx << "_h0 = spirv.BitwiseAnd %" << pfx << "_w1, %mask32 : i32\n"
         << "                %" << pfx << "_q0 = spirv.BitwiseOr %" << pfx << "_w0, %" << pfx << "_h0 : i32\n"
         << "                %" << pfx << "_n0 = spirv.INotEqual %" << pfx << "_q0, %c0 : i32\n"
         << "                %" << pfx << "_c0 = spirv.Select %" << pfx << "_n0, %c1, %c0 : i1, i32\n"
         << "                %" << pfx << "_h1 = spirv.BitwiseAnd %" << pfx << "_w3, %mask32 : i32\n"
         << "                %" << pfx << "_q1 = spirv.BitwiseOr %" << pfx << "_w2, %" << pfx << "_h1 : i32\n"
         << "                %" << pfx << "_n1 = spirv.INotEqual %" << pfx << "_q1, %c0 : i32\n"
         << "                %" << pfx << "_c1 = spirv.Select %" << pfx << "_n1, %c1, %c0 : i1, i32\n"
         << "                %" << pfx << "_s1 = spirv.ShiftLeftLogical %" << pfx << "_c1, %c1 : i32, i32\n"
         << "                " << out_m << " = spirv.BitwiseOr %" << pfx << "_c0, %" << pfx << "_s1 : i32\n"
         << "                " << out_c << " = spirv.IAdd %" << pfx << "_c0, %" << pfx << "_c1 : i32\n";
    }
  };

  // Helper: scalar single-element nonzero test (returns 0 or 1 in out_nz)
  auto emit_scalar_nz = [&](const std::string& pfx, const std::string& idx_ssa,
                            const std::string& out_nz) {
    auto load_b = [&](const std::string& t, const std::string& bo, const std::string& dst) {
      hs << "                %bp_" << t << " = spirv.AccessChain %b1[%c0, " << bo << "] : " << t_b1
         << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
         << "                %bv_" << t << " = spirv.Load \"StorageBuffer\" %bp_" << t << " : i8\n"
         << "                " << dst << " = spirv.UConvert %bv_" << t << " : i8 to i32\n";
    };
    auto load_u32 = [&](const std::string& t, const std::string& bo, const std::string& dst) {
      hs << "                %o1_" << t << " = spirv.IAdd " << bo << ", %c1 : i32\n"
         << "                %o2_" << t << " = spirv.IAdd " << bo << ", %c2 : i32\n"
         << "                %o3_" << t << " = spirv.IAdd " << bo << ", %c3 : i32\n";
      load_b(t + "_0", bo, "%u0_" + t);
      load_b(t + "_1", "%o1_" + t, "%u1_" + t);
      load_b(t + "_2", "%o2_" + t, "%u2_" + t);
      load_b(t + "_3", "%o3_" + t, "%u3_" + t);
      hs << "                %s1_" << t << " = spirv.ShiftLeftLogical %u1_" << t << ", %c8 : i32, i32\n"
         << "                %s2_" << t << " = spirv.ShiftLeftLogical %u2_" << t << ", %c16 : i32, i32\n"
         << "                %s3_" << t << " = spirv.ShiftLeftLogical %u3_" << t << ", %c24 : i32, i32\n"
         << "                %w01_" << t << " = spirv.BitwiseOr %u0_" << t << ", %s1_" << t << " : i32\n"
         << "                %w23_" << t << " = spirv.BitwiseOr %s2_" << t << ", %s3_" << t << " : i32\n"
         << "                " << dst << " = spirv.BitwiseOr %w01_" << t << ", %w23_" << t << " : i32\n";
    };
    hs << "                spirv.Store \"Function\" %v_nz, %c0 : i32\n"
       << "                spirv.mlir.selection {\n"
       << "                  spirv.BranchConditional %eb1, ^" << pfx << "_e1, ^" << pfx << "_e248\n"
       << "                ^" << pfx << "_e1:\n";
    load_b(pfx + "_b1", idx_ssa, "%" + pfx + "_v1");
    hs << "                  %" << pfx << "_f1 = spirv.INotEqual %" << pfx << "_v1, %c0 : i32\n"
       << "                  %" << pfx << "_r1 = spirv.Select %" << pfx << "_f1, %c1, %c0 : i1, i32\n"
       << "                  spirv.Store \"Function\" %v_nz, %" << pfx << "_r1 : i32\n"
       << "                  spirv.Branch ^" << pfx << "_ed\n"
       << "                ^" << pfx << "_e248:\n"
       << "                  spirv.mlir.selection {\n"
       << "                    spirv.BranchConditional %eb2, ^" << pfx << "_e2, ^" << pfx << "_e48\n"
       << "                  ^" << pfx << "_e2:\n"
       << "                    %" << pfx << "_bo2 = spirv.ShiftLeftLogical " << idx_ssa << ", %c1 : i32, i32\n"
       << "                    %" << pfx << "_bo2b = spirv.IAdd %" << pfx << "_bo2, %c1 : i32\n";
    load_b(pfx + "_h0", "%" + pfx + "_bo2", "%" + pfx + "_hu0");
    load_b(pfx + "_h1", "%" + pfx + "_bo2b", "%" + pfx + "_hu1");
    hs << "                    %" << pfx << "_hs1 = spirv.ShiftLeftLogical %" << pfx << "_hu1, %c8 : i32, i32\n"
       << "                    %" << pfx << "_h16 = spirv.BitwiseOr %" << pfx << "_hu0, %" << pfx << "_hs1 : i32\n"
       << "                    %" << pfx << "_hm = spirv.BitwiseAnd %" << pfx << "_h16, %mask16 : i32\n"
       << "                    %" << pfx << "_f2 = spirv.INotEqual %" << pfx << "_hm, %c0 : i32\n"
       << "                    %" << pfx << "_r2 = spirv.Select %" << pfx << "_f2, %c1, %c0 : i1, i32\n"
       << "                    spirv.Store \"Function\" %v_nz, %" << pfx << "_r2 : i32\n"
       << "                    spirv.Branch ^" << pfx << "_e2d\n"
       << "                  ^" << pfx << "_e48:\n"
       << "                    spirv.mlir.selection {\n"
       << "                      spirv.BranchConditional %eb4, ^" << pfx << "_e4, ^" << pfx << "_e8\n"
       << "                    ^" << pfx << "_e4:\n"
       << "                      %" << pfx << "_bo4 = spirv.ShiftLeftLogical " << idx_ssa << ", %c2 : i32, i32\n";
    load_u32(pfx + "_u4", "%" + pfx + "_bo4", "%" + pfx + "_v4");
    hs << "                      %" << pfx << "_wm = spirv.BitwiseAnd %" << pfx << "_v4, %mask32 : i32\n"
       << "                      %" << pfx << "_f4 = spirv.INotEqual %" << pfx << "_wm, %c0 : i32\n"
       << "                      %" << pfx << "_r4 = spirv.Select %" << pfx << "_f4, %c1, %c0 : i1, i32\n"
       << "                      spirv.Store \"Function\" %v_nz, %" << pfx << "_r4 : i32\n"
       << "                      spirv.Branch ^" << pfx << "_e4d\n"
       << "                    ^" << pfx << "_e8:\n"
       << "                      %" << pfx << "_bo8 = spirv.ShiftLeftLogical " << idx_ssa << ", %c3 : i32, i32\n"
       << "                      %" << pfx << "_bo8h = spirv.IAdd %" << pfx << "_bo8, %c4 : i32\n";
    load_u32(pfx + "_ql", "%" + pfx + "_bo8", "%" + pfx + "_qlo");
    load_u32(pfx + "_qh", "%" + pfx + "_bo8h", "%" + pfx + "_qhi");
    hs << "                      %" << pfx << "_qhm = spirv.BitwiseAnd %" << pfx << "_qhi, %mask32 : i32\n"
       << "                      %" << pfx << "_qor = spirv.BitwiseOr %" << pfx << "_qlo, %" << pfx << "_qhm : i32\n"
       << "                      %" << pfx << "_f8 = spirv.INotEqual %" << pfx << "_qor, %c0 : i32\n"
       << "                      %" << pfx << "_r8 = spirv.Select %" << pfx << "_f8, %c1, %c0 : i1, i32\n"
       << "                      spirv.Store \"Function\" %v_nz, %" << pfx << "_r8 : i32\n"
       << "                      spirv.Branch ^" << pfx << "_e4d\n"
       << "                    ^" << pfx << "_e4d:\n"
       << "                      spirv.mlir.merge\n"
       << "                    }\n"
       << "                    spirv.Branch ^" << pfx << "_e2d\n"
       << "                  ^" << pfx << "_e2d:\n"
       << "                    spirv.mlir.merge\n"
       << "                  }\n"
       << "                  spirv.Branch ^" << pfx << "_ed\n"
       << "                ^" << pfx << "_ed:\n"
       << "                  spirv.mlir.merge\n"
       << "                }\n"
       << "                " << out_nz << " = spirv.Load \"Function\" %v_nz : i32\n";
  };

  // Helper: Wave32/Wave64 inclusive prefix sum via GroupNonUniformShuffle -> out_inc, out_exc
  auto emit_wave_scan = [&](const std::string& pfx, const std::string& in_val,
                            const std::string& out_inc, const std::string& out_exc) {
    std::string cur = in_val;
    const int steps[5] = {1, 2, 4, 8, 16};
    for (int st : steps) {
      const std::string sp = pfx + "_s" + std::to_string(st);
      hs << "                %" << sp << "_d = spirv.Constant " << st << " : i32\n"
         << "                %" << sp << "_sub = spirv.ISub %lane, %" << sp << "_d : i32\n"
         << "                %" << sp << "_ok = spirv.UGreaterThanEqual %lane, %" << sp << "_d : i32\n"
         << "                %" << sp << "_src = spirv.Select %" << sp << "_ok, %" << sp << "_sub, %c0 : i1, i32\n"
         << "                %" << sp << "_v = spirv.GroupNonUniformShuffle <Subgroup> " << cur
         << ", %" << sp << "_src : i32, i32\n"
         << "                %" << sp << "_a = spirv.IAdd " << cur << ", %" << sp << "_v : i32\n"
         << "                %" << sp << "_n = spirv.Select %" << sp << "_ok, %" << sp << "_a, " << cur << " : i1, i32\n";
      cur = "%" + sp + "_n";
    }
    hs << "                spirv.Store \"Function\" %v_sc0, " << cur << " : i32\n"
       << "                spirv.mlir.selection {\n"
       << "                  spirv.BranchConditional %is_sg64, ^" << pfx << "_64, ^" << pfx << "_64d\n"
       << "                ^" << pfx << "_64:\n"
       << "                  %" << pfx << "_64s = spirv.ISub %lane, %c32 : i32\n"
       << "                  %" << pfx << "_64ok = spirv.UGreaterThanEqual %lane, %c32 : i32\n"
       << "                  %" << pfx << "_64src = spirv.Select %" << pfx << "_64ok, %" << pfx << "_64s, %c0 : i1, i32\n"
       << "                  %" << pfx << "_64v = spirv.GroupNonUniformShuffle <Subgroup> " << cur
       << ", %" << pfx << "_64src : i32, i32\n"
       << "                  %" << pfx << "_64a = spirv.IAdd " << cur << ", %" << pfx << "_64v : i32\n"
       << "                  %" << pfx << "_64n = spirv.Select %" << pfx << "_64ok, %" << pfx << "_64a, " << cur << " : i1, i32\n"
       << "                  spirv.Store \"Function\" %v_sc0, %" << pfx << "_64n : i32\n"
       << "                  spirv.Branch ^" << pfx << "_64d\n"
       << "                ^" << pfx << "_64d:\n"
       << "                  spirv.mlir.merge\n"
       << "                }\n"
       << "                " << out_inc << " = spirv.Load \"Function\" %v_sc0 : i32\n"
       << "                " << out_exc << " = spirv.ISub " << out_inc << ", " << in_val << " : i32\n";
  };

  hs << "        spirv.mlir.selection {\n"
     << "          spirv.BranchConditional %is_cnt, ^m11_cnt, ^m11_sel\n"
     // =========================================================================
     // sub == 1: Parallel 4x-unrolled 16B coalesced nonzero count (0 barriers in loop)
     // =========================================================================
     << "        ^m11_cnt:\n"
     << "          spirv.Store \"Function\" %v_acc, %c0 : i32\n";
  auto emit_cnt_eb = [&](const std::string& pfx, int eb_c, int sh_epv) {
    hs << "            %" << pfx << "_fv = spirv.ShiftRightLogical %a4, %c" << sh_epv << " : i32, i32\n"
       << "            %" << pfx << "_tail0 = spirv.ShiftLeftLogical %" << pfx << "_fv, %c" << sh_epv << " : i32, i32\n"
       << "            spirv.Store \"Function\" %v_i, %c0 : i32\n"
       << "            spirv.mlir.loop {\n"
       << "              spirv.Branch ^" << pfx << "_u4h\n"
       << "            ^" << pfx << "_u4h:\n"
       << "              %" << pfx << "_vi = spirv.Load \"Function\" %v_i : i32\n"
       << "              %" << pfx << "_rem = spirv.ISub %" << pfx << "_fv, %" << pfx << "_vi : i32\n"
       << "              %" << pfx << "_ok = spirv.UGreaterThanEqual %" << pfx << "_rem, %c_bdim4 : i32\n"
       << "              spirv.BranchConditional %" << pfx << "_ok, ^" << pfx << "_u4b, ^" << pfx << "_u4e\n"
       << "            ^" << pfx << "_u4b:\n"
       << "              %" << pfx << "_a0 = spirv.IAdd %" << pfx << "_vi, %tid : i32\n"
       << "              %" << pfx << "_a1 = spirv.IAdd %" << pfx << "_a0, %c_bdim : i32\n"
       << "              %" << pfx << "_a2 = spirv.IAdd %" << pfx << "_a0, %c_bdim2 : i32\n"
       << "              %" << pfx << "_a3 = spirv.IAdd %" << pfx << "_a0, %c_bdim3 : i32\n"
       << "              %" << pfx << "_p0 = spirv.AccessChain %b1_v4[%c0, %" << pfx << "_a0] : " << sb_v4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
       << "              %" << pfx << "_p1 = spirv.AccessChain %b1_v4[%c0, %" << pfx << "_a1] : " << sb_v4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
       << "              %" << pfx << "_p2 = spirv.AccessChain %b1_v4[%c0, %" << pfx << "_a2] : " << sb_v4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
       << "              %" << pfx << "_p3 = spirv.AccessChain %b1_v4[%c0, %" << pfx << "_a3] : " << sb_v4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
       << "              %" << pfx << "_v0 = spirv.Load \"StorageBuffer\" %" << pfx << "_p0 : vector<4xi32>\n"
       << "              %" << pfx << "_v1 = spirv.Load \"StorageBuffer\" %" << pfx << "_p1 : vector<4xi32>\n"
       << "              %" << pfx << "_v2 = spirv.Load \"StorageBuffer\" %" << pfx << "_p2 : vector<4xi32>\n"
       << "              %" << pfx << "_v3 = spirv.Load \"StorageBuffer\" %" << pfx << "_p3 : vector<4xi32>\n";
    emit_v4_cnt(pfx + "_0", eb_c, "%" + pfx + "_v0", "%" + pfx + "_c0");
    emit_v4_cnt(pfx + "_1", eb_c, "%" + pfx + "_v1", "%" + pfx + "_c1");
    emit_v4_cnt(pfx + "_2", eb_c, "%" + pfx + "_v2", "%" + pfx + "_c2");
    emit_v4_cnt(pfx + "_3", eb_c, "%" + pfx + "_v3", "%" + pfx + "_c3");
    hs << "              %" << pfx << "_s01 = spirv.IAdd %" << pfx << "_c0, %" << pfx << "_c1 : i32\n"
       << "              %" << pfx << "_s23 = spirv.IAdd %" << pfx << "_c2, %" << pfx << "_c3 : i32\n"
       << "              %" << pfx << "_sa = spirv.IAdd %" << pfx << "_s01, %" << pfx << "_s23 : i32\n"
       << "              %" << pfx << "_ap = spirv.Load \"Function\" %v_acc : i32\n"
       << "              %" << pfx << "_an = spirv.IAdd %" << pfx << "_ap, %" << pfx << "_sa : i32\n"
       << "              spirv.Store \"Function\" %v_acc, %" << pfx << "_an : i32\n"
       << "              %" << pfx << "_vn = spirv.IAdd %" << pfx << "_vi, %c_bdim4 : i32\n"
       << "              spirv.Store \"Function\" %v_i, %" << pfx << "_vn : i32\n"
       << "              spirv.Branch ^" << pfx << "_u4c\n"
       << "            ^" << pfx << "_u4c:\n"
       << "              spirv.Branch ^" << pfx << "_u4h\n"
       << "            ^" << pfx << "_u4e:\n"
       << "              spirv.mlir.merge\n"
       << "            }\n"
       << "            spirv.mlir.loop {\n"
       << "              spirv.Branch ^" << pfx << "_u1h\n"
       << "            ^" << pfx << "_u1h:\n"
       << "              %" << pfx << "_rvi = spirv.Load \"Function\" %v_i : i32\n"
       << "              %" << pfx << "_ra = spirv.IAdd %" << pfx << "_rvi, %tid : i32\n"
       << "              %" << pfx << "_rok = spirv.ULessThan %" << pfx << "_ra, %" << pfx << "_fv : i32\n"
       << "              spirv.BranchConditional %" << pfx << "_rok, ^" << pfx << "_u1b, ^" << pfx << "_u1e\n"
       << "            ^" << pfx << "_u1b:\n"
       << "              %" << pfx << "_rp = spirv.AccessChain %b1_v4[%c0, %" << pfx << "_ra] : " << sb_v4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
       << "              %" << pfx << "_rv = spirv.Load \"StorageBuffer\" %" << pfx << "_rp : vector<4xi32>\n";
    emit_v4_cnt(pfx + "_r", eb_c, "%" + pfx + "_rv", "%" + pfx + "_rc");
    hs << "              %" << pfx << "_rap = spirv.Load \"Function\" %v_acc : i32\n"
       << "              %" << pfx << "_ran = spirv.IAdd %" << pfx << "_rap, %" << pfx << "_rc : i32\n"
       << "              spirv.Store \"Function\" %v_acc, %" << pfx << "_ran : i32\n"
       << "              %" << pfx << "_rvn = spirv.IAdd %" << pfx << "_rvi, %c_bdim : i32\n"
       << "              spirv.Store \"Function\" %v_i, %" << pfx << "_rvn : i32\n"
       << "              spirv.Branch ^" << pfx << "_u1c\n"
       << "            ^" << pfx << "_u1c:\n"
       << "              spirv.Branch ^" << pfx << "_u1h\n"
       << "            ^" << pfx << "_u1e:\n"
       << "              spirv.mlir.merge\n"
       << "            }\n"
       << "            spirv.Store \"Function\" %v_tot, %" << pfx << "_tail0 : i32\n";
  };

  hs << "          spirv.mlir.selection {\n"
     << "            spirv.BranchConditional %eb1, ^cnt_e1, ^cnt_e248\n"
     << "          ^cnt_e1:\n";
  emit_cnt_eb("c1", 1, 4);
  hs << "            spirv.Branch ^cnt_ebd\n"
     << "          ^cnt_e248:\n"
     << "            spirv.mlir.selection {\n"
     << "              spirv.BranchConditional %eb2, ^cnt_e2, ^cnt_e48\n"
     << "            ^cnt_e2:\n";
  emit_cnt_eb("c2", 2, 3);
  hs << "              spirv.Branch ^cnt_e2d\n"
     << "            ^cnt_e48:\n"
     << "              spirv.mlir.selection {\n"
     << "                spirv.BranchConditional %eb4, ^cnt_e4, ^cnt_e8\n"
     << "              ^cnt_e4:\n";
  emit_cnt_eb("c4", 4, 2);
  hs << "                spirv.Branch ^cnt_e4d\n"
     << "              ^cnt_e8:\n";
  emit_cnt_eb("c8", 8, 1);
  hs << "                spirv.Branch ^cnt_e4d\n"
     << "              ^cnt_e4d:\n"
     << "                spirv.mlir.merge\n"
     << "              }\n"
     << "              spirv.Branch ^cnt_e2d\n"
     << "            ^cnt_e2d:\n"
     << "              spirv.mlir.merge\n"
     << "            }\n"
     << "            spirv.Branch ^cnt_ebd\n"
     << "          ^cnt_ebd:\n"
     << "            spirv.mlir.merge\n"
     << "          }\n"
     // Tail < 16 elements: thread tid handles tail0 + tid if < a4
     << "          %ct_t0 = spirv.Load \"Function\" %v_tot : i32\n"
     << "          %ct_ti = spirv.IAdd %ct_t0, %tid : i32\n"
     << "          %ct_tok = spirv.ULessThan %ct_ti, %a4 : i32\n"
     << "          spirv.mlir.selection {\n"
     << "            spirv.BranchConditional %ct_tok, ^ct_tl, ^ct_tld\n"
     << "          ^ct_tl:\n";
  emit_scalar_nz("ctt", "%ct_ti", "%ct_nz");
  hs << "            %ct_ap = spirv.Load \"Function\" %v_acc : i32\n"
     << "            %ct_an = spirv.IAdd %ct_ap, %ct_nz : i32\n"
     << "            spirv.Store \"Function\" %v_acc, %ct_an : i32\n"
     << "            spirv.Branch ^ct_tld\n"
     << "          ^ct_tld:\n"
     << "            spirv.mlir.merge\n"
     << "          }\n"
     // Wave32/Wave64 butterfly reduce via GroupNonUniformShuffleXor + LDS
     << "          %cr0 = spirv.Load \"Function\" %v_acc : i32\n"
     << "          %cr_x16 = spirv.GroupNonUniformShuffleXor <Subgroup> %cr0, %c16 : i32, i32\n"
     << "          %cr1 = spirv.IAdd %cr0, %cr_x16 : i32\n"
     << "          %cr_x8 = spirv.GroupNonUniformShuffleXor <Subgroup> %cr1, %c8 : i32, i32\n"
     << "          %cr2 = spirv.IAdd %cr1, %cr_x8 : i32\n"
     << "          %cr_x4 = spirv.GroupNonUniformShuffleXor <Subgroup> %cr2, %c4 : i32, i32\n"
     << "          %cr3 = spirv.IAdd %cr2, %cr_x4 : i32\n"
     << "          %cr_x2 = spirv.GroupNonUniformShuffleXor <Subgroup> %cr3, %c2 : i32, i32\n"
     << "          %cr4 = spirv.IAdd %cr3, %cr_x2 : i32\n"
     << "          %cr_x1 = spirv.GroupNonUniformShuffleXor <Subgroup> %cr4, %c1 : i32, i32\n"
     << "          %cr5 = spirv.IAdd %cr4, %cr_x1 : i32\n"
     << "          spirv.Store \"Function\" %v_acc, %cr5 : i32\n"
     << "          spirv.mlir.selection {\n"
     << "            spirv.BranchConditional %is_sg64, ^cr64, ^cr64d\n"
     << "          ^cr64:\n"
     << "            %cr_x32 = spirv.GroupNonUniformShuffleXor <Subgroup> %cr5, %c32 : i32, i32\n"
     << "            %cr6 = spirv.IAdd %cr5, %cr_x32 : i32\n"
     << "            spirv.Store \"Function\" %v_acc, %cr6 : i32\n"
     << "            spirv.Branch ^cr64d\n"
     << "          ^cr64d:\n"
     << "            spirv.mlir.merge\n"
     << "          }\n"
     << "          %cr_wsum = spirv.Load \"Function\" %v_acc : i32\n"
     << "          spirv.mlir.selection {\n"
     << "            spirv.BranchConditional %is_ln0, ^cr_st, ^cr_std\n"
     << "          ^cr_st:\n"
     << "            %cr_wp = spirv.AccessChain %lds_ws[%wave] : " << wg_ws_ty << ", i32 -> " << p_wg_i32 << "\n"
     << "            spirv.Store \"Workgroup\" %cr_wp, %cr_wsum : i32\n"
     << "            spirv.Branch ^cr_std\n"
     << "          ^cr_std:\n"
     << "            spirv.mlir.merge\n"
     << "          }\n"
     << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
     << "          %ct_t0_eq = spirv.IEqual %tid, %c0 : i32\n"
     << "          spirv.mlir.selection {\n"
     << "            spirv.BranchConditional %ct_t0_eq, ^ct_wr, ^ct_wrd\n"
     << "          ^ct_wr:\n"
     << "            spirv.Store \"Function\" %v_tot, %c0 : i32\n"
     << "            spirv.Store \"Function\" %v_k, %c0 : i32\n"
     << "            spirv.mlir.loop {\n"
     << "              spirv.Branch ^ct_rh\n"
     << "            ^ct_rh:\n"
     << "              %ct_wk = spirv.Load \"Function\" %v_k : i32\n"
     << "              %ct_wlt = spirv.ULessThan %ct_wk, %nw : i32\n"
     << "              spirv.BranchConditional %ct_wlt, ^ct_rb, ^ct_re\n"
     << "            ^ct_rb:\n"
     << "              %ct_wp = spirv.AccessChain %lds_ws[%ct_wk] : " << wg_ws_ty << ", i32 -> " << p_wg_i32 << "\n"
     << "              %ct_wv = spirv.Load \"Workgroup\" %ct_wp : i32\n"
     << "              %ct_tp = spirv.Load \"Function\" %v_tot : i32\n"
     << "              %ct_tn = spirv.IAdd %ct_tp, %ct_wv : i32\n"
     << "              spirv.Store \"Function\" %v_tot, %ct_tn : i32\n"
     << "              %ct_wkn = spirv.IAdd %ct_wk, %c1 : i32\n"
     << "              spirv.Store \"Function\" %v_k, %ct_wkn : i32\n"
     << "              spirv.Branch ^ct_rc\n"
     << "            ^ct_rc:\n"
     << "              spirv.Branch ^ct_rh\n"
     << "            ^ct_re:\n"
     << "              spirv.mlir.merge\n"
     << "            }\n"
     << "            %ct_fin = spirv.Load \"Function\" %v_tot : i32\n"
     << "            %ct_op0 = spirv.AccessChain %b0_i32[%c0, %c0] : " << sb_i32 << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
     << "            spirv.Store \"StorageBuffer\" %ct_op0, %ct_fin : i32\n"
     << "            spirv.mlir.selection {\n"
     << "              spirv.BranchConditional %cnt64, ^ct_w64, ^ct_w64d\n"
     << "            ^ct_w64:\n"
     << "              %ct_op1 = spirv.AccessChain %b0_i32[%c0, %c1] : " << sb_i32 << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
     << "              spirv.Store \"StorageBuffer\" %ct_op1, %c0 : i32\n"
     << "              spirv.Branch ^ct_w64d\n"
     << "            ^ct_w64d:\n"
     << "              spirv.mlir.merge\n"
     << "            }\n"
     << "            spirv.Branch ^ct_wrd\n"
     << "          ^ct_wrd:\n"
     << "            spirv.mlir.merge\n"
     << "          }\n"
     << "          spirv.Branch ^b0_s01d\n"
     // =========================================================================
     // sub == 0: Parallel coalesced-load + 2x16b SWAR wave scan + 1-barrier direct v2i store
     // =========================================================================
     << "        ^m11_sel:\n"
     << "          spirv.Store \"Function\" %v_tot, %c0 : i32\n"
     << "          spirv.Store \"Function\" %v_i, %c0 : i32\n"
     << "          spirv.Store \"Function\" %v_bnk, %c0 : i32\n";

  // Helper: emit 1-barrier SWAR-paired full-chunk loop (eb1: 4x16=8192, eb2: 4x8=4096, eb4: 8x4=4096, eb8: 8x2=2048)
  auto emit_sel_eb = [&](const std::string& pfx, int eb_c, int n_sub, int epv) {
    const int n_pairs = n_sub / 2;
    const std::uint32_t sub_elems = static_cast<std::uint32_t>(epv) * bdim_u;
    const std::uint32_t chunk_elems = static_cast<std::uint32_t>(n_sub) * sub_elems;
    const std::uint32_t vec_step = static_cast<std::uint32_t>(n_sub) * bdim_u;
    hs << "            %" << pfx << "_ce = spirv.Constant " << chunk_elems << " : i32\n"
       << "            %" << pfx << "_vs = spirv.Constant " << vec_step << " : i32\n"
       << "            %" << pfx << "_te = spirv.IMul %tid, %c" << epv << " : i32\n"
       << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
       << "            spirv.mlir.loop {\n"
       << "              spirv.Branch ^" << pfx << "_ch\n"
       << "            ^" << pfx << "_ch:\n"
       << "              %" << pfx << "_cb = spirv.Load \"Function\" %v_i : i32\n"
       << "              %" << pfx << "_rem = spirv.ISub %a4, %" << pfx << "_cb : i32\n"
       << "              %" << pfx << "_ok = spirv.UGreaterThanEqual %" << pfx << "_rem, %" << pfx << "_ce : i32\n"
       << "              spirv.BranchConditional %" << pfx << "_ok, ^" << pfx << "_cbdy, ^" << pfx << "_cext\n"
       << "            ^" << pfx << "_cbdy:\n"
       << "              %" << pfx << "_vb = spirv.Load \"Function\" %v_j : i32\n"
       << "              %" << pfx << "_bnk = spirv.Load \"Function\" %v_bnk : i32\n";
    // Load & 2x16-bit SWAR wave-scan in pairs (2x fewer shuffles, 2x fewer LDS wave sums, low VGPRs)
    for (int p = 0; p < n_pairs; ++p) {
      const int s0 = 2 * p;
      const int s1 = 2 * p + 1;
      const std::string sp0 = pfx + "_s" + std::to_string(s0);
      const std::string sp1 = pfx + "_s" + std::to_string(s1);
      const std::string pp = pfx + "_p" + std::to_string(p);
      for (int k = 0; k < 2; ++k) {
        const int s = (k == 0) ? s0 : s1;
        const std::string& sp = (k == 0) ? sp0 : sp1;
        if (s == 0) {
          hs << "              %" << sp << "_va = spirv.IAdd %" << pfx << "_vb, %tid : i32\n";
        } else {
          hs << "              %" << sp << "_bo = spirv.Constant " << (static_cast<std::uint32_t>(s) * bdim_u) << " : i32\n"
             << "              %" << sp << "_v0 = spirv.IAdd %" << pfx << "_vb, %" << sp << "_bo : i32\n"
             << "              %" << sp << "_va = spirv.IAdd %" << sp << "_v0, %tid : i32\n";
        }
        hs << "              %" << sp << "_vp = spirv.AccessChain %b1_v4[%c0, %" << sp << "_va] : " << sb_v4
           << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
           << "              %" << sp << "_vv = spirv.Load \"StorageBuffer\" %" << sp << "_vp : vector<4xi32>\n";
      }
      emit_v4_mask_cnt(sp0 + "_mc", eb_c, "%" + sp0 + "_vv", "%" + sp0 + "_m", "%" + sp0 + "_c");
      emit_v4_mask_cnt(sp1 + "_mc", eb_c, "%" + sp1 + "_vv", "%" + sp1 + "_m", "%" + sp1 + "_c");
      hs << "              %" << pp << "_hi = spirv.ShiftLeftLogical %" << sp1 << "_c, %c16 : i32, i32\n"
         << "              %" << pp << "_pk = spirv.BitwiseOr %" << sp0 << "_c, %" << pp << "_hi : i32\n";
      emit_wave_scan(pp + "_sc", "%" + pp + "_pk", "%" + pp + "_inc", "%" + pp + "_exc");
      hs << "              spirv.mlir.selection {\n"
         << "                spirv.BranchConditional %is_last_ln, ^" << pp << "_ws, ^" << pp << "_wsd\n"
         << "              ^" << pp << "_ws:\n";
      if (p == 0) {
        hs << "                %" << pp << "_wi = spirv.IAdd %" << pfx << "_bnk, %wave : i32\n";
      } else {
        hs << "                %" << pp << "_woc = spirv.Constant " << (static_cast<std::uint32_t>(p) * max_nw) << " : i32\n"
           << "                %" << pp << "_wbo = spirv.IAdd %" << pfx << "_bnk, %" << pp << "_woc : i32\n"
           << "                %" << pp << "_wi = spirv.IAdd %" << pp << "_wbo, %wave : i32\n";
      }
      hs << "                %" << pp << "_wp = spirv.AccessChain %lds_ws[%" << pp << "_wi] : " << wg_ws_ty
         << ", i32 -> " << p_wg_i32 << "\n"
         << "                spirv.Store \"Workgroup\" %" << pp << "_wp, %" << pp << "_inc : i32\n"
         << "                spirv.Branch ^" << pp << "_wsd\n"
         << "              ^" << pp << "_wsd:\n"
         << "                spirv.mlir.merge\n"
         << "              }\n";
    }
    // Single Barrier A per chunk: all SWAR wave sums visible in lds_ws[bank]
    hs << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    // Compute per-sub-pass offsets and total wgt across all n_pairs SWAR pairs
    std::string run_sub_tot = "%c0";
    for (int p = 0; p < n_pairs; ++p) {
      const int s0 = 2 * p;
      const int s1 = 2 * p + 1;
      const std::string sp0 = pfx + "_s" + std::to_string(s0);
      const std::string sp1 = pfx + "_s" + std::to_string(s1);
      const std::string pp = pfx + "_p" + std::to_string(p);
      if (p == 0) {
        hs << "              %" << pp << "_sb = spirv.IAdd %" << pfx << "_bnk, %c0 : i32\n";
      } else {
        hs << "              %" << pp << "_sbc = spirv.Constant " << (static_cast<std::uint32_t>(p) * max_nw) << " : i32\n"
           << "              %" << pp << "_sb = spirv.IAdd %" << pfx << "_bnk, %" << pp << "_sbc : i32\n";
      }
      std::string pfx_w = "%c0";
      std::string tot_w = "%c0";
      for (std::uint32_t w = 0U; w < max_nw; ++w) {
        const std::string wp = pp + "_wv" + std::to_string(w);
        hs << "              %" << wp << "_c = spirv.Constant " << w << " : i32\n"
           << "              %" << wp << "_i = spirv.IAdd %" << pp << "_sb, %" << wp << "_c : i32\n"
           << "              %" << wp << "_p = spirv.AccessChain %lds_ws[%" << wp << "_i] : " << wg_ws_ty
           << ", i32 -> " << p_wg_i32 << "\n"
           << "              %" << wp << "_raw = spirv.Load \"Workgroup\" %" << wp << "_p : i32\n"
           << "              %" << wp << "_vld = spirv.ULessThan %" << wp << "_c, %nw : i32\n"
           << "              %" << wp << "_v = spirv.Select %" << wp << "_vld, %" << wp << "_raw, %c0 : i1, i32\n"
           << "              %" << wp << "_lt = spirv.ULessThan %" << wp << "_c, %wave : i32\n"
           << "              %" << wp << "_add = spirv.Select %" << wp << "_lt, %" << wp << "_v, %c0 : i1, i32\n"
           << "              %" << wp << "_np = spirv.IAdd " << pfx_w << ", %" << wp << "_add : i32\n"
           << "              %" << wp << "_nt = spirv.IAdd " << tot_w << ", %" << wp << "_v : i32\n";
        pfx_w = "%" + wp + "_np";
        tot_w = "%" + wp + "_nt";
      }
      hs << "              %" << pp << "_plo = spirv.BitwiseAnd " << pfx_w << ", %c_ffff : i32\n"
         << "              %" << pp << "_phi = spirv.ShiftRightLogical " << pfx_w << ", %c16 : i32, i32\n"
         << "              %" << pp << "_tlo = spirv.BitwiseAnd " << tot_w << ", %c_ffff : i32\n"
         << "              %" << pp << "_thi = spirv.ShiftRightLogical " << tot_w << ", %c16 : i32, i32\n"
         << "              %" << pp << "_elo = spirv.BitwiseAnd %" << pp << "_exc, %c_ffff : i32\n"
         << "              %" << pp << "_ehi = spirv.ShiftRightLogical %" << pp << "_exc, %c16 : i32, i32\n"
         << "              %" << sp0 << "_o0 = spirv.IAdd " << run_sub_tot << ", %" << pp << "_plo : i32\n"
         << "              %" << sp0 << "_off = spirv.IAdd %" << sp0 << "_o0, %" << pp << "_elo : i32\n"
         << "              %" << pp << "_mid = spirv.IAdd " << run_sub_tot << ", %" << pp << "_tlo : i32\n"
         << "              %" << sp1 << "_o0 = spirv.IAdd %" << pp << "_mid, %" << pp << "_phi : i32\n"
         << "              %" << sp1 << "_off = spirv.IAdd %" << sp1 << "_o0, %" << pp << "_ehi : i32\n"
         << "              %" << pp << "_end = spirv.IAdd %" << pp << "_mid, %" << pp << "_thi : i32\n";
      run_sub_tot = "%" + pp + "_end";
    }
    hs << "              %" << pfx << "_wgt = spirv.IAdd " << run_sub_tot << ", %c0 : i32\n"
       << "              %" << pfx << "_any = spirv.INotEqual %" << pfx << "_wgt, %c0 : i32\n"
       << "              spirv.mlir.selection {\n"
       << "                spirv.BranchConditional %" << pfx << "_any, ^" << pfx << "_fl, ^" << pfx << "_fld\n"
       << "              ^" << pfx << "_fl:\n"
       << "                %" << pfx << "_rt = spirv.Load \"Function\" %v_tot : i32\n"
       << "                %" << pfx << "_full = spirv.IEqual %" << pfx << "_wgt, %" << pfx << "_ce : i32\n"
       << "                spirv.mlir.selection {\n"
       << "                  spirv.BranchConditional %" << pfx << "_full, ^" << pfx << "_dn, ^" << pfx << "_sp\n"
       // 100% dense fast path: ZERO FindILsb, 100% coalesced sequential v2i stores!
       << "                ^" << pfx << "_dn:\n"
       << "                  spirv.Store \"Function\" %v_k, %tid : i32\n"
       << "                  spirv.mlir.loop {\n"
       << "                    spirv.Branch ^" << pfx << "_dh\n"
       << "                  ^" << pfx << "_dh:\n"
       << "                    %" << pfx << "_dk = spirv.Load \"Function\" %v_k : i32\n"
       << "                    %" << pfx << "_dlt = spirv.ULessThan %" << pfx << "_dk, %" << pfx << "_ce : i32\n"
       << "                    spirv.BranchConditional %" << pfx << "_dlt, ^" << pfx << "_db, ^" << pfx << "_de\n"
       << "                  ^" << pfx << "_db:\n"
       << "                    %" << pfx << "_del = spirv.IAdd %" << pfx << "_cb, %" << pfx << "_dk : i32\n"
       << "                    %" << pfx << "_dvlo = spirv.IAdd %a6, %" << pfx << "_del : i32\n"
       << "                    %" << pfx << "_dcry = spirv.ULessThan %" << pfx << "_dvlo, %a6 : i32\n"
       << "                    %" << pfx << "_dci = spirv.Select %" << pfx << "_dcry, %c1, %c0 : i1, i32\n"
       << "                    %" << pfx << "_dvhi = spirv.IAdd %a7, %" << pfx << "_dci : i32\n"
       << "                    %" << pfx << "_dov = spirv.CompositeConstruct %" << pfx << "_dvlo, %" << pfx << "_dvhi : (i32, i32) -> vector<2xi32>\n"
       << "                    %" << pfx << "_ddi = spirv.IAdd %" << pfx << "_rt, %" << pfx << "_dk : i32\n"
       << "                    %" << pfx << "_ddp = spirv.AccessChain %b0_v2[%c0, %" << pfx << "_ddi] : " << sb_v2
       << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
       << "                    spirv.Store \"StorageBuffer\" %" << pfx << "_ddp, %" << pfx << "_dov : vector<2xi32>\n"
       << "                    %" << pfx << "_dkn = spirv.IAdd %" << pfx << "_dk, %c_bdim : i32\n"
       << "                    spirv.Store \"Function\" %v_k, %" << pfx << "_dkn : i32\n"
       << "                    spirv.Branch ^" << pfx << "_dc\n"
       << "                  ^" << pfx << "_dc:\n"
       << "                    spirv.Branch ^" << pfx << "_dh\n"
       << "                  ^" << pfx << "_de:\n"
       << "                    spirv.mlir.merge\n"
       << "                  }\n"
       << "                  spirv.Branch ^" << pfx << "_dspd\n"
       // General sparse/partial density path: direct L1 write-combining v2i stores (ZERO Barrier B!)
       << "                ^" << pfx << "_sp:\n";
    for (int s = 0; s < n_sub; ++s) {
      const std::string sp = pfx + "_s" + std::to_string(s);
      hs << "                  %" << sp << "_hnz = spirv.INotEqual %" << sp << "_m, %c0 : i32\n"
         << "                  spirv.mlir.selection {\n"
         << "                    spirv.BranchConditional %" << sp << "_hnz, ^" << sp << "_sc, ^" << sp << "_scd\n"
         << "                  ^" << sp << "_sc:\n";
      if (s == 0) {
        hs << "                    %" << sp << "_eb = spirv.IAdd %" << pfx << "_cb, %" << pfx << "_te : i32\n";
      } else {
        hs << "                    %" << sp << "_soc = spirv.Constant " << (static_cast<std::uint32_t>(s) * sub_elems) << " : i32\n"
           << "                    %" << sp << "_sb1 = spirv.IAdd %" << pfx << "_cb, %" << sp << "_soc : i32\n"
           << "                    %" << sp << "_eb = spirv.IAdd %" << sp << "_sb1, %" << pfx << "_te : i32\n";
      }
      hs << "                    %" << sp << "_gd0 = spirv.IAdd %" << pfx << "_rt, %" << sp << "_off : i32\n"
         << "                    spirv.Store \"Function\" %v_dst, %" << sp << "_gd0 : i32\n"
         << "                    spirv.Store \"Function\" %v_msk, %" << sp << "_m : i32\n"
         << "                    spirv.mlir.loop {\n"
         << "                      spirv.Branch ^" << sp << "_lh\n"
         << "                    ^" << sp << "_lh:\n"
         << "                      %" << sp << "_cm = spirv.Load \"Function\" %v_msk : i32\n"
         << "                      %" << sp << "_cnz = spirv.INotEqual %" << sp << "_cm, %c0 : i32\n"
         << "                      spirv.BranchConditional %" << sp << "_cnz, ^" << sp << "_lb, ^" << sp << "_le\n"
         << "                    ^" << sp << "_lb:\n"
         << "                      %" << sp << "_bit = spirv.GL.FindILsb %" << sp << "_cm : i32\n"
         << "                      %" << sp << "_idx = spirv.IAdd %" << sp << "_eb, %" << sp << "_bit : i32\n"
         << "                      %" << sp << "_vlo = spirv.IAdd %a6, %" << sp << "_idx : i32\n"
         << "                      %" << sp << "_cry = spirv.ULessThan %" << sp << "_vlo, %a6 : i32\n"
         << "                      %" << sp << "_ci = spirv.Select %" << sp << "_cry, %c1, %c0 : i1, i32\n"
         << "                      %" << sp << "_vhi = spirv.IAdd %a7, %" << sp << "_ci : i32\n"
         << "                      %" << sp << "_ov = spirv.CompositeConstruct %" << sp << "_vlo, %" << sp << "_vhi : (i32, i32) -> vector<2xi32>\n"
         << "                      %" << sp << "_cd = spirv.Load \"Function\" %v_dst : i32\n"
         << "                      %" << sp << "_gp = spirv.AccessChain %b0_v2[%c0, %" << sp << "_cd] : " << sb_v2
         << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
         << "                      spirv.Store \"StorageBuffer\" %" << sp << "_gp, %" << sp << "_ov : vector<2xi32>\n"
         << "                      %" << sp << "_nd = spirv.IAdd %" << sp << "_cd, %c1 : i32\n"
         << "                      spirv.Store \"Function\" %v_dst, %" << sp << "_nd : i32\n"
         << "                      %" << sp << "_m1 = spirv.ISub %" << sp << "_cm, %c1 : i32\n"
         << "                      %" << sp << "_nm = spirv.BitwiseAnd %" << sp << "_cm, %" << sp << "_m1 : i32\n"
         << "                      spirv.Store \"Function\" %v_msk, %" << sp << "_nm : i32\n"
         << "                      spirv.Branch ^" << sp << "_lc\n"
         << "                    ^" << sp << "_lc:\n"
         << "                      spirv.Branch ^" << sp << "_lh\n"
         << "                    ^" << sp << "_le:\n"
         << "                      spirv.mlir.merge\n"
         << "                    }\n"
         << "                    spirv.Branch ^" << sp << "_scd\n"
         << "                  ^" << sp << "_scd:\n"
         << "                    spirv.mlir.merge\n"
         << "                  }\n";
    }
    hs << "                  spirv.Branch ^" << pfx << "_dspd\n"
       << "                ^" << pfx << "_dspd:\n"
       << "                  spirv.mlir.merge\n"
       << "                }\n"
       << "                %" << pfx << "_rtn = spirv.IAdd %" << pfx << "_rt, %" << pfx << "_wgt : i32\n"
       << "                spirv.Store \"Function\" %v_tot, %" << pfx << "_rtn : i32\n"
       << "                spirv.Branch ^" << pfx << "_fld\n"
       << "              ^" << pfx << "_fld:\n"
       << "                spirv.mlir.merge\n"
       << "              }\n"
       << "              %" << pfx << "_bnkn = spirv.BitwiseXor %" << pfx << "_bnk, %c32 : i32\n"
       << "              spirv.Store \"Function\" %v_bnk, %" << pfx << "_bnkn : i32\n"
       << "              %" << pfx << "_cbn = spirv.IAdd %" << pfx << "_cb, %" << pfx << "_ce : i32\n"
       << "              spirv.Store \"Function\" %v_i, %" << pfx << "_cbn : i32\n"
       << "              %" << pfx << "_vbn = spirv.IAdd %" << pfx << "_vb, %" << pfx << "_vs : i32\n"
       << "              spirv.Store \"Function\" %v_j, %" << pfx << "_vbn : i32\n"
       << "              spirv.Branch ^" << pfx << "_cc\n"
       << "            ^" << pfx << "_cc:\n"
       << "              spirv.Branch ^" << pfx << "_ch\n"
       << "            ^" << pfx << "_cext:\n"
       << "              spirv.mlir.merge\n"
       << "            }\n";
  };

  hs << "          spirv.mlir.selection {\n"
     << "            spirv.BranchConditional %eb1, ^sel_e1, ^sel_e248\n"
     << "          ^sel_e1:\n";
  emit_sel_eb("se1", 1, 4, 16);
  hs << "            spirv.Branch ^sel_ebd\n"
     << "          ^sel_e248:\n"
     << "            spirv.mlir.selection {\n"
     << "              spirv.BranchConditional %eb2, ^sel_e2, ^sel_e48\n"
     << "            ^sel_e2:\n";
  emit_sel_eb("se2", 2, 4, 8);
  hs << "              spirv.Branch ^sel_e2d\n"
     << "            ^sel_e48:\n"
     << "              spirv.mlir.selection {\n"
     << "                spirv.BranchConditional %eb4, ^sel_e4, ^sel_e8\n"
     << "              ^sel_e4:\n";
  emit_sel_eb("se4", 4, 8, 4);
  hs << "                spirv.Branch ^sel_e4d\n"
     << "              ^sel_e8:\n";
  emit_sel_eb("se8", 8, 8, 2);
  hs << "                spirv.Branch ^sel_e4d\n"
     << "              ^sel_e4d:\n"
     << "                spirv.mlir.merge\n"
     << "              }\n"
     << "              spirv.Branch ^sel_e2d\n"
     << "            ^sel_e2d:\n"
     << "              spirv.mlir.merge\n"
     << "            }\n"
     << "            spirv.Branch ^sel_ebd\n"
     << "          ^sel_ebd:\n"
     << "            spirv.mlir.merge\n"
     << "          }\n"
     // Parallel tail (< chunk_elems, 128 elems/iter)
     << "          spirv.mlir.loop {\n"
     << "            spirv.Branch ^stl_h\n"
     << "          ^stl_h:\n"
     << "            %stl_b = spirv.Load \"Function\" %v_i : i32\n"
     << "            %stl_go = spirv.ULessThan %stl_b, %a4 : i32\n"
     << "            spirv.BranchConditional %stl_go, ^stl_bdy, ^stl_e\n"
     << "          ^stl_bdy:\n"
     << "            %stl_bnk = spirv.Load \"Function\" %v_bnk : i32\n"
     << "            %stl_idx = spirv.IAdd %stl_b, %tid : i32\n"
     << "            %stl_in = spirv.ULessThan %stl_idx, %a4 : i32\n"
     << "            spirv.Store \"Function\" %v_acc, %c0 : i32\n"
     << "            spirv.mlir.selection {\n"
     << "              spirv.BranchConditional %stl_in, ^stl_ld, ^stl_ldd\n"
     << "            ^stl_ld:\n";
  emit_scalar_nz("st", "%stl_idx", "%stl_nzv");
  hs << "              spirv.Store \"Function\" %v_acc, %stl_nzv : i32\n"
     << "              spirv.Branch ^stl_ldd\n"
     << "            ^stl_ldd:\n"
     << "              spirv.mlir.merge\n"
     << "            }\n"
     << "            %stl_c = spirv.Load \"Function\" %v_acc : i32\n";
  emit_wave_scan("stl_sc", "%stl_c", "%stl_inc", "%stl_exc");
  hs << "            spirv.mlir.selection {\n"
     << "              spirv.BranchConditional %is_last_ln, ^stl_ws, ^stl_wsd\n"
     << "            ^stl_ws:\n"
     << "              %stl_wi = spirv.IAdd %stl_bnk, %wave : i32\n"
     << "              %stl_wp = spirv.AccessChain %lds_ws[%stl_wi] : " << wg_ws_ty << ", i32 -> " << p_wg_i32 << "\n"
     << "              spirv.Store \"Workgroup\" %stl_wp, %stl_inc : i32\n"
     << "              spirv.Branch ^stl_wsd\n"
     << "            ^stl_wsd:\n"
     << "              spirv.mlir.merge\n"
     << "            }\n"
     << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  {
    std::string pw = "%c0", tw = "%c0";
    for (std::uint32_t w = 0U; w < max_nw; ++w) {
      const std::string wp = "stlw_" + std::to_string(w);
      hs << "            %" << wp << "_c = spirv.Constant " << w << " : i32\n"
         << "            %" << wp << "_i = spirv.IAdd %stl_bnk, %" << wp << "_c : i32\n"
         << "            %" << wp << "_p = spirv.AccessChain %lds_ws[%" << wp << "_i] : " << wg_ws_ty
         << ", i32 -> " << p_wg_i32 << "\n"
         << "            %" << wp << "_raw = spirv.Load \"Workgroup\" %" << wp << "_p : i32\n"
         << "            %" << wp << "_vld = spirv.ULessThan %" << wp << "_c, %nw : i32\n"
         << "            %" << wp << "_v = spirv.Select %" << wp << "_vld, %" << wp << "_raw, %c0 : i1, i32\n"
         << "            %" << wp << "_lt = spirv.ULessThan %" << wp << "_c, %wave : i32\n"
         << "            %" << wp << "_a = spirv.Select %" << wp << "_lt, %" << wp << "_v, %c0 : i1, i32\n"
         << "            %" << wp << "_np = spirv.IAdd " << pw << ", %" << wp << "_a : i32\n"
         << "            %" << wp << "_nt = spirv.IAdd " << tw << ", %" << wp << "_v : i32\n";
      pw = "%" + wp + "_np";
      tw = "%" + wp + "_nt";
    }
    hs << "            %stl_rt = spirv.Load \"Function\" %v_tot : i32\n"
       << "            %stl_is = spirv.INotEqual %stl_c, %c0 : i32\n"
       << "            spirv.mlir.selection {\n"
       << "              spirv.BranchConditional %stl_is, ^stl_wr, ^stl_wrd\n"
       << "            ^stl_wr:\n"
       << "              %stl_o0 = spirv.IAdd %stl_rt, " << pw << " : i32\n"
       << "              %stl_di = spirv.IAdd %stl_o0, %stl_exc : i32\n"
       << "              %stl_vlo = spirv.IAdd %a6, %stl_idx : i32\n"
       << "              %stl_cry = spirv.ULessThan %stl_vlo, %a6 : i32\n"
       << "              %stl_ci = spirv.Select %stl_cry, %c1, %c0 : i1, i32\n"
       << "              %stl_vhi = spirv.IAdd %a7, %stl_ci : i32\n"
       << "              %stl_ov = spirv.CompositeConstruct %stl_vlo, %stl_vhi : (i32, i32) -> vector<2xi32>\n"
       << "              %stl_dp = spirv.AccessChain %b0_v2[%c0, %stl_di] : " << sb_v2
       << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
       << "              spirv.Store \"StorageBuffer\" %stl_dp, %stl_ov : vector<2xi32>\n"
       << "              spirv.Branch ^stl_wrd\n"
       << "            ^stl_wrd:\n"
       << "              spirv.mlir.merge\n"
       << "            }\n"
       << "            %stl_rtn = spirv.IAdd %stl_rt, " << tw << " : i32\n"
       << "            spirv.Store \"Function\" %v_tot, %stl_rtn : i32\n";
  }
  hs << "            %stl_bnkn = spirv.BitwiseXor %stl_bnk, %c32 : i32\n"
     << "            spirv.Store \"Function\" %v_bnk, %stl_bnkn : i32\n"
     << "            %stl_bn = spirv.IAdd %stl_b, %c_bdim : i32\n"
     << "            spirv.Store \"Function\" %v_i, %stl_bn : i32\n"
     << "            spirv.Branch ^stl_c\n"
     << "          ^stl_c:\n"
     << "            spirv.Branch ^stl_h\n"
     << "          ^stl_e:\n"
     << "            spirv.mlir.merge\n"
     << "          }\n"
     << "          spirv.Branch ^b0_s01d\n"
     << "        ^b0_s01d:\n"
     << "          spirv.mlir.merge\n"
     << "        }\n"
     << "        spirv.Branch ^b0_dn\n"
     << "      ^b0_dn:\n"
     << "        spirv.mlir.merge\n"
     << "      }\n"
     << "      spirv.Branch ^m11_done\n"
     << "    ^m11_done:\n"
     << "      spirv.mlir.merge\n"
     << "    }\n"
     << "    spirv.Return\n"
     << "  }\n"
     << "}\n";
  return hs.str();
}

void emit_compact_avgpool3s1_inv1d(std::ostringstream& out, const std::string& pfx,
                                   const std::string& o_ssa, const std::string& dim_ssa,
                                   const std::string& pad_ssa, const std::string& dim_ppad_ssa,
                                   const std::string& out_inv_ssa) {
  // Exact 1D reciprocal for 3x3 s=1 p in {0,1} avgpool window along one axis (d in {0,1,2,3}):
  //   count_include_pad=1: d = min(o - pad + 3, dim + pad) - (o - pad)
  //   count_include_pad=0: d = max(min(o - pad + 3, dim) - max(o - pad, 0), 0)
  out << "          %sr_" << pfx << " = spirv.ISub " << o_ssa << ", " << pad_ssa << " : i32\n"
      << "          %er_" << pfx << " = spirv.IAdd %sr_" << pfx << ", %c3 : i32\n"
      << "          %eplt_" << pfx << " = spirv.SLessThan %er_" << pfx << ", " << dim_ppad_ssa
      << " : i32\n"
      << "          %ep_" << pfx << " = spirv.Select %eplt_" << pfx << ", %er_" << pfx << ", "
      << dim_ppad_ssa << " : i1, i32\n"
      << "          %dp_" << pfx << " = spirv.ISub %ep_" << pfx << ", %sr_" << pfx << " : i32\n"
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
      << "          %eq1_" << pfx << " = spirv.IEqual %d_" << pfx << ", %c1 : i32\n"
      << "          %eq2_" << pfx << " = spirv.IEqual %d_" << pfx << ", %c2 : i32\n"
      << "          %eq3_" << pfx << " = spirv.IEqual %d_" << pfx << ", %c3 : i32\n"
      << "          %i0_" << pfx << " = spirv.Select %eq1_" << pfx << ", %one_f, %z_f : i1, f32\n"
      << "          %i1_" << pfx << " = spirv.Select %eq2_" << pfx << ", %half_f, %i0_" << pfx
      << " : i1, f32\n"
      << "          " << out_inv_ssa << " = spirv.Select %eq3_" << pfx << ", %inv3_f, %i1_" << pfx
      << " : i1, f32\n";
}

std::string build_general_maxpool2d_5x5s1_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  // Compact 7-param LDS-tiled MaxPool2d 5x5 s=1 d=1 pad in {0,1,2} fwd/bwd (0 atomics, 0 Float64):
  //   fwd (8,000 B LDS, 2-stage separable 16x32 output tile, 1.41 global loads/output, exact NaN/tie):
  //     arg0 (W): dst (f32/bf16/f16, N*C*oH*oW)
  //     arg1 (W): indices_out (i64 as vector<2xi32>, N*C*oH*oW)
  //     arg2 (R): src (f32/bf16/f16, N*C*H*W)
  //     arg3 (PC): nc_count (N * C)
  //     arg4 (PC): flags (bits[1:0]=dt 0=f32/1=bf16/2=f16, bits[9:8]=padH 0..2, bits[11:10]=padW 0..2)
  //     arg5 (PC): pack_hw = (H << 16) | (W & 0xFFFF)
  //     arg6 (PC): pack_ohw = (oH << 16) | (oW & 0xFFFF)
  //     grid_x = (N * C) * ((oH + 15) / 16) * ((oW + 31) / 32), LocalSize = (128, 1, 1).
  //   bwd (5,760 B LDS, 16x32 input tile, zero-atomic inverse gather from LDS):
  //     arg0 (W): grad_in (f32/bf16/f16, N*C*H*W)
  //     arg1 (R): grad_out (f32/bf16/f16, N*C*oH*oW)
  //     arg2 (R): indices_in (i64; reads lo i32 at 2*oi, N*C*oH*oW)
  //     arg3..6 (PC): nc_count, flags, pack_hw, pack_ohw
  //     grid_x = (N * C) * ((H + 15) / 16) * ((W + 31) / 32), LocalSize = (128, 1, 1).
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbI32Arr =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wgF720 = "!spirv.ptr<!spirv.array<720 x f32>, Workgroup>";
  const char* const wgF640 = "!spirv.ptr<!spirv.array<640 x f32>, Workgroup>";
  const char* const wgI640 = "!spirv.ptr<!spirv.array<640 x i32>, Workgroup>";
  const char* const wgI720 = "!spirv.ptr<!spirv.array<720 x i32>, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";
  const char* const pWgI32 = "!spirv.ptr<i32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  if (!is_bwd) {
    out << "  spirv.GlobalVariable @lds_in : " << wgF720 << "\n"
        << "  spirv.GlobalVariable @lds_hv : " << wgF640 << "\n"
        << "  spirv.GlobalVariable @lds_hi : " << wgI640 << "\n"
        << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << sbI16 << "\n";
  } else {
    out << "  spirv.GlobalVariable @lds_go : " << wgF720 << "\n"
        << "  spirv.GlobalVariable @lds_idx : " << wgI720 << "\n"
        << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << sbI32Arr << "\n";
  }
  out << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lr = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_f0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_i0 = spirv.Variable : !spirv.ptr<i32, Function>\n";
  if (is_bwd) {
    out << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_a0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_a1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_a2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_a3 = spirv.Variable : !spirv.ptr<f32, Function>\n";
  }
  out << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c20 = spirv.Constant 20 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c36 = spirv.Constant 36 : i32\n"
      << "    %c72 = spirv.Constant 72 : i32\n"
      << "    %c108 = spirv.Constant 108 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c720 = spirv.Constant 720 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_ninf_bits = spirv.Constant -8388608 : i32\n"
      << "    %neginf_f = spirv.Bitcast %c_ninf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n";
  if (!is_bwd) {
    out << "    %lds_in = spirv.mlir.addressof @lds_in : " << wgF720 << "\n"
        << "    %lds_hv = spirv.mlir.addressof @lds_hv : " << wgF640 << "\n"
        << "    %lds_hi = spirv.mlir.addressof @lds_hi : " << wgI640 << "\n"
        << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
        << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
        << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n";
  } else {
    out << "    %lds_go = spirv.mlir.addressof @lds_go : " << wgF720 << "\n"
        << "    %lds_idx = spirv.mlir.addressof @lds_idx : " << wgI720 << "\n"
        << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
        << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
        << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << sbI32Arr << "\n";
  }
  const char* const sn[4] = {"nc_count", "flags", "pack_hw", "pack_ohw"};
  for (int i = 0; i < 4; ++i) {
    out << "    %p" << (3 + i) << " = spirv.mlir.addressof @arg" << (3 + i) << " : " << sbI32 << "\n"
        << "    %p" << (3 + i) << "_0 = spirv.AccessChain %p" << (3 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (3 + i) << "_0 : i32\n";
  }
  out << "    %H = spirv.ShiftRightLogical %pack_hw, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %pack_hw, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %pack_ohw, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %pack_ohw, %c_ffff : i32\n"
      << "    %h_nz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %w_nz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %oh_nz = spirv.INotEqual %oH, %c0 : i32\n"
      << "    %ow_nz = spirv.INotEqual %oW, %c0 : i32\n"
      << "    %nc_nz = spirv.INotEqual %nc_count, %c0 : i32\n"
      << "    %d0_ok = spirv.LogicalAnd %h_nz, %w_nz : i1\n"
      << "    %d1_ok = spirv.LogicalAnd %oh_nz, %ow_nz : i1\n"
      << "    %d2_ok = spirv.LogicalAnd %d0_ok, %d1_ok : i1\n"
      << "    %d_ok = spirv.LogicalAnd %d2_ok, %nc_nz : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %d_ok, ^go_dims, ^end_all\n"
      << "    ^go_dims:\n"
      << "      %outH = spirv.IAdd " << (is_bwd ? "%H" : "%oH") << ", %c0 : i32\n"
      << "      %outW = spirv.IAdd " << (is_bwd ? "%W" : "%oW") << ", %c0 : i32\n"
      << "      %owp31 = spirv.IAdd %outW, %c31 : i32\n"
      << "      %tx_n = spirv.ShiftRightLogical %owp31, %c5 : i32, i32\n"
      << "      %ohp15 = spirv.IAdd %outH, %c15 : i32\n"
      << "      %ty_n = spirv.ShiftRightLogical %ohp15, %c4 : i32, i32\n"
      << "      %txy_n = spirv.IMul %tx_n, %ty_n : i32\n"
      << "      %tot_wg = spirv.IMul %nc_count, %txy_n : i32\n"
      << "      %wg_ok = spirv.ULessThan %wid, %tot_wg : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %wg_ok, ^go_wg, ^end_dims\n"
      << "      ^go_wg:\n"
      << "        %tx_t = spirv.UMod %wid, %tx_n : i32\n"
      << "        %wt0 = spirv.UDiv %wid, %tx_n : i32\n"
      << "        %ty_t = spirv.UMod %wt0, %ty_n : i32\n"
      << "        %nc = spirv.UDiv %wt0, %ty_n : i32\n"
      << "        %h_tile = spirv.ShiftLeftLogical %ty_t, %c4 : i32, i32\n"
      << "        %w_tile = spirv.ShiftLeftLogical %tx_t, %c5 : i32, i32\n"
      << "        %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "        %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "        %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "        %ph_s = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "        %padH = spirv.BitwiseAnd %ph_s, %c3 : i32\n"
      << "        %pw_s = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "        %padW = spirv.BitwiseAnd %pw_s, %c3 : i32\n"
      << "        %HW = spirv.IMul %H, %W : i32\n"
      << "        %oHW = spirv.IMul %oH, %oW : i32\n"
      << "        %ip_base = spirv.IMul %nc, %HW : i32\n"
      << "        %op_base = spirv.IMul %nc, %oHW : i32\n"
      << "        %tx = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "        %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "        %ty_base = spirv.ShiftLeftLogical %warp, %c2 : i32, i32\n"
      // Initial (lr0, lc0) for k = tid in 0..127 with TW_IN = 36 (0 UDiv!)
      << "        %ge36 = spirv.UGreaterThanEqual %tid, %c36 : i32\n"
      << "        %ge72 = spirv.UGreaterThanEqual %tid, %c72 : i32\n"
      << "        %ge108 = spirv.UGreaterThanEqual %tid, %c108 : i32\n"
      << "        %r0_a = spirv.Select %ge36, %c1, %c0 : i1, i32\n"
      << "        %r0_b = spirv.Select %ge72, %c2, %r0_a : i1, i32\n"
      << "        %lr0 = spirv.Select %ge108, %c3, %r0_b : i1, i32\n"
      << "        %lr0_36 = spirv.IMul %lr0, %c36 : i32\n"
      << "        %lc0 = spirv.ISub %tid, %lr0_36 : i32\n";

  if (!is_bwd) {
    out << "        %ih_base = spirv.ISub %h_tile, %padH : i32\n"
        << "        %iw_base = spirv.ISub %w_tile, %padW : i32\n";
    auto emit_mp5_merge = [&](const std::string& pfx, const std::string& av, const std::string& ai,
                              const std::string& bv, const std::string& bi,
                              const std::string& ov, const std::string& oi) {
      out << "          %bok_" << pfx << " = spirv.SGreaterThanEqual " << bi << ", %c0 : i32\n"
          << "          %abd_" << pfx << " = spirv.SLessThan " << ai << ", %c0 : i32\n"
          << "          %gt_" << pfx << " = spirv.FOrdGreaterThan " << bv << ", " << av << " : f32\n"
          << "          %bn_" << pfx << " = spirv.FUnordNotEqual " << bv << ", " << bv << " : f32\n"
          << "          %ao_" << pfx << " = spirv.FOrdEqual " << av << ", " << av << " : f32\n"
          << "          %fn_" << pfx << " = spirv.LogicalAnd %bn_" << pfx << ", %ao_" << pfx << " : i1\n"
          << "          %o0_" << pfx << " = spirv.LogicalOr %abd_" << pfx << ", %gt_" << pfx << " : i1\n"
          << "          %o1_" << pfx << " = spirv.LogicalOr %o0_" << pfx << ", %fn_" << pfx << " : i1\n"
          << "          %tb_" << pfx << " = spirv.LogicalAnd %bok_" << pfx << ", %o1_" << pfx << " : i1\n"
          << "          " << ov << " = spirv.Select %tb_" << pfx << ", " << bv << ", " << av << " : i1, f32\n"
          << "          " << oi << " = spirv.Select %tb_" << pfx << ", " << bi << ", " << ai << " : i1, i32\n";
    };
    auto emit_fwd_dt = [&](const std::string& dtag, int dt_mode) {
      // Stage 1: Cooperative load 20x36 = 720 inputs into lds_in
      out << "          spirv.Store \"Function\" %v_k, %tid : i32\n"
          << "          spirv.Store \"Function\" %v_lr, %lr0 : i32\n"
          << "          spirv.Store \"Function\" %v_lc, %lc0 : i32\n"
          << "          spirv.mlir.loop {\n"
          << "            spirv.Branch ^l1h_" << dtag << "\n"
          << "          ^l1h_" << dtag << ":\n"
          << "            %k1_" << dtag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "            %lt1_" << dtag << " = spirv.ULessThan %k1_" << dtag << ", %c720 : i32\n"
          << "            spirv.BranchConditional %lt1_" << dtag << ", ^l1b_" << dtag << ", ^l1e_" << dtag << "\n"
          << "          ^l1b_" << dtag << ":\n"
          << "            %lr1_" << dtag << " = spirv.Load \"Function\" %v_lr : i32\n"
          << "            %lc1_" << dtag << " = spirv.Load \"Function\" %v_lc : i32\n"
          << "            %ih1_" << dtag << " = spirv.IAdd %ih_base, %lr1_" << dtag << " : i32\n"
          << "            %iw1_" << dtag << " = spirv.IAdd %iw_base, %lc1_" << dtag << " : i32\n"
          << "            %hok1_" << dtag << " = spirv.ULessThan %ih1_" << dtag << ", %H : i32\n"
          << "            %wok1_" << dtag << " = spirv.ULessThan %iw1_" << dtag << ", %W : i32\n"
          << "            %in1_" << dtag << " = spirv.LogicalAnd %hok1_" << dtag << ", %wok1_" << dtag << " : i1\n"
          << "            spirv.Store \"Function\" %v_f0, %neginf_f : f32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %in1_" << dtag << ", ^ld1_" << dtag << ", ^ld1d_" << dtag << "\n"
          << "            ^ld1_" << dtag << ":\n"
          << "              %hw1_" << dtag << " = spirv.IMul %ih1_" << dtag << ", %W : i32\n"
          << "              %e0_" << dtag << " = spirv.IAdd %ip_base, %hw1_" << dtag << " : i32\n"
          << "              %el1_" << dtag << " = spirv.IAdd %e0_" << dtag << ", %iw1_" << dtag << " : i32\n";
      emit_compact_p2_load_sc(out, dtag + "_s1", dt_mode, "%b2_f32", "%b2_i16", "%el1_" + dtag, "%lv1_" + dtag);
      out << "              spirv.Store \"Function\" %v_f0, %lv1_" << dtag << " : f32\n"
          << "              spirv.Branch ^ld1d_" << dtag << "\n"
          << "            ^ld1d_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %sv1_" << dtag << " = spirv.Load \"Function\" %v_f0 : f32\n"
          << "            %lp1_" << dtag << " = spirv.AccessChain %lds_in[%k1_" << dtag << "] : " << wgF720
          << ", i32 -> " << pWgF32 << "\n"
          << "            spirv.Store \"Workgroup\" %lp1_" << dtag << ", %sv1_" << dtag << " : f32\n"
          << "            %kn1_" << dtag << " = spirv.IAdd %k1_" << dtag << ", %c128 : i32\n"
          << "            %lcn0_" << dtag << " = spirv.IAdd %lc1_" << dtag << ", %c20 : i32\n"
          << "            %lcg_" << dtag << " = spirv.UGreaterThanEqual %lcn0_" << dtag << ", %c36 : i32\n"
          << "            %lcn1_" << dtag << " = spirv.ISub %lcn0_" << dtag << ", %c36 : i32\n"
          << "            %lcn_" << dtag << " = spirv.Select %lcg_" << dtag << ", %lcn1_" << dtag << ", %lcn0_" << dtag << " : i1, i32\n"
          << "            %lrinc_" << dtag << " = spirv.Select %lcg_" << dtag << ", %c4, %c3 : i1, i32\n"
          << "            %lrn_" << dtag << " = spirv.IAdd %lr1_" << dtag << ", %lrinc_" << dtag << " : i32\n"
          << "            spirv.Store \"Function\" %v_k, %kn1_" << dtag << " : i32\n"
          << "            spirv.Store \"Function\" %v_lr, %lrn_" << dtag << " : i32\n"
          << "            spirv.Store \"Function\" %v_lc, %lcn_" << dtag << " : i32\n"
          << "            spirv.Branch ^l1c_" << dtag << "\n"
          << "          ^l1c_" << dtag << ":\n"
          << "            spirv.Branch ^l1h_" << dtag << "\n"
          << "          ^l1e_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";

      // Stage 2: Horizontal 5-wide max in LDS (20x32 = 640 -> exactly 5 rows per thread!)
      out << "          spirv.Store \"Function\" %v_k, %c0 : i32\n"
          << "          spirv.mlir.loop {\n"
          << "            spirv.Branch ^l2h_" << dtag << "\n"
          << "          ^l2h_" << dtag << ":\n"
          << "            %it2_" << dtag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "            %lt2_" << dtag << " = spirv.ULessThan %it2_" << dtag << ", %c5 : i32\n"
          << "            spirv.BranchConditional %lt2_" << dtag << ", ^l2b_" << dtag << ", ^l2e_" << dtag << "\n"
          << "          ^l2b_" << dtag << ":\n"
          << "            %it4_" << dtag << " = spirv.ShiftLeftLogical %it2_" << dtag << ", %c2 : i32, i32\n"
          << "            %r2_" << dtag << " = spirv.IAdd %it4_" << dtag << ", %warp : i32\n"
          << "            %ih2_" << dtag << " = spirv.IAdd %ih_base, %r2_" << dtag << " : i32\n"
          << "            %ihok2_" << dtag << " = spirv.ULessThan %ih2_" << dtag << ", %H : i32\n"
          << "            %hpos_" << dtag << " = spirv.ShiftLeftLogical %r2_" << dtag << ", %c5 : i32, i32\n"
          << "            %hidx_" << dtag << " = spirv.IAdd %hpos_" << dtag << ", %tx : i32\n"
          << "            spirv.Store \"Function\" %v_f0, %neginf_f : f32\n"
          << "            spirv.Store \"Function\" %v_i0, %c_m1 : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ihok2_" << dtag << ", ^h2g_" << dtag << ", ^h2d_" << dtag << "\n"
          << "            ^h2g_" << dtag << ":\n"
          << "              %ihw2_" << dtag << " = spirv.IMul %ih2_" << dtag << ", %W : i32\n"
          << "              %r36_" << dtag << " = spirv.IMul %r2_" << dtag << ", %c36 : i32\n"
          << "              %inb2_" << dtag << " = spirv.IAdd %r36_" << dtag << ", %tx : i32\n"
          << "              %iw0_" << dtag << " = spirv.IAdd %iw_base, %tx : i32\n";
      std::string bv = "%neginf_f", bi = "%c_m1";
      for (int kw = 0; kw < 5; ++kw) {
        const std::string tp = dtag + "_h" + std::to_string(kw);
        if (kw == 0) {
          out << "              %li_" << tp << " = spirv.IAdd %inb2_" << dtag << ", %c0 : i32\n"
              << "              %iw_" << tp << " = spirv.IAdd %iw0_" << dtag << ", %c0 : i32\n";
        } else {
          out << "              %li_" << tp << " = spirv.IAdd %inb2_" << dtag << ", %c" << kw << " : i32\n"
              << "              %iw_" << tp << " = spirv.IAdd %iw0_" << dtag << ", %c" << kw << " : i32\n";
        }
        out << "              %lp_" << tp << " = spirv.AccessChain %lds_in[%li_" << tp << "] : " << wgF720
            << ", i32 -> " << pWgF32 << "\n"
            << "              %vl_" << tp << " = spirv.Load \"Workgroup\" %lp_" << tp << " : f32\n"
            << "              %wok_" << tp << " = spirv.ULessThan %iw_" << tp << ", %W : i32\n"
            << "              %idx0_" << tp << " = spirv.IAdd %ihw2_" << dtag << ", %iw_" << tp << " : i32\n"
            << "              %idx_" << tp << " = spirv.Select %wok_" << tp << ", %idx0_" << tp << ", %c_m1 : i1, i32\n";
        if (kw == 0) {
          bv = "%vl_" + tp;
          bi = "%idx_" + tp;
        } else {
          emit_mp5_merge(tp, bv, bi, "%vl_" + tp, "%idx_" + tp, "%nv_" + tp, "%ni_" + tp);
          bv = "%nv_" + tp;
          bi = "%ni_" + tp;
        }
      }
      out << "              spirv.Store \"Function\" %v_f0, " << bv << " : f32\n"
          << "              spirv.Store \"Function\" %v_i0, " << bi << " : i32\n"
          << "              spirv.Branch ^h2d_" << dtag << "\n"
          << "            ^h2d_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %hfv_" << dtag << " = spirv.Load \"Function\" %v_f0 : f32\n"
          << "            %hfi_" << dtag << " = spirv.Load \"Function\" %v_i0 : i32\n"
          << "            %hvp_" << dtag << " = spirv.AccessChain %lds_hv[%hidx_" << dtag << "] : " << wgF640
          << ", i32 -> " << pWgF32 << "\n"
          << "            %hip_" << dtag << " = spirv.AccessChain %lds_hi[%hidx_" << dtag << "] : " << wgI640
          << ", i32 -> " << pWgI32 << "\n"
          << "            spirv.Store \"Workgroup\" %hvp_" << dtag << ", %hfv_" << dtag << " : f32\n"
          << "            spirv.Store \"Workgroup\" %hip_" << dtag << ", %hfi_" << dtag << " : i32\n"
          << "            %it2n_" << dtag << " = spirv.IAdd %it2_" << dtag << ", %c1 : i32\n"
          << "            spirv.Store \"Function\" %v_k, %it2n_" << dtag << " : i32\n"
          << "            spirv.Branch ^l2c_" << dtag << "\n"
          << "          ^l2c_" << dtag << ":\n"
          << "            spirv.Branch ^l2h_" << dtag << "\n"
          << "          ^l2e_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";

      // Stage 3: Vertical 5-wide max with 11-op shared-subtree reuse across 4 output rows/thread!
      out << "          %ow3_" << dtag << " = spirv.IAdd %w_tile, %tx : i32\n"
          << "          %owok3_" << dtag << " = spirv.ULessThan %ow3_" << dtag << ", %oW : i32\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %owok3_" << dtag << ", ^s3g_" << dtag << ", ^s3d_" << dtag << "\n"
          << "          ^s3g_" << dtag << ":\n"
          << "            %tb32_" << dtag << " = spirv.ShiftLeftLogical %ty_base, %c5 : i32, i32\n"
          << "            %vb0_" << dtag << " = spirv.IAdd %tb32_" << dtag << ", %tx : i32\n";
      for (int r = 0; r < 8; ++r) {
        const std::string rp = dtag + "_vr" + std::to_string(r);
        if (r == 0) {
          out << "            %vi_" << rp << " = spirv.IAdd %vb0_" << dtag << ", %c0 : i32\n";
        } else {
          out << "            %c32_" << rp << " = spirv.Constant " << (r * 32) << " : i32\n"
              << "            %vi_" << rp << " = spirv.IAdd %vb0_" << dtag << ", %c32_" << rp << " : i32\n";
        }
        out << "            %vp_" << rp << " = spirv.AccessChain %lds_hv[%vi_" << rp << "] : " << wgF640
            << ", i32 -> " << pWgF32 << "\n"
            << "            %ip_" << rp << " = spirv.AccessChain %lds_hi[%vi_" << rp << "] : " << wgI640
            << ", i32 -> " << pWgI32 << "\n"
            << "            %rv_" << rp << " = spirv.Load \"Workgroup\" %vp_" << rp << " : f32\n"
            << "            %ri_" << rp << " = spirv.Load \"Workgroup\" %ip_" << rp << " : i32\n";
      }
      auto rv = [&](int r) { return "%rv_" + dtag + "_vr" + std::to_string(r); };
      auto ri = [&](int r) { return "%ri_" + dtag + "_vr" + std::to_string(r); };
      emit_mp5_merge(dtag + "_m01", rv(0), ri(0), rv(1), ri(1), "%m01v_" + dtag, "%m01i_" + dtag);
      emit_mp5_merge(dtag + "_m23", rv(2), ri(2), rv(3), ri(3), "%m23v_" + dtag, "%m23i_" + dtag);
      emit_mp5_merge(dtag + "_m234", "%m23v_" + dtag, "%m23i_" + dtag, rv(4), ri(4), "%m234v_" + dtag, "%m234i_" + dtag);
      emit_mp5_merge(dtag + "_m2345", "%m234v_" + dtag, "%m234i_" + dtag, rv(5), ri(5), "%m2345v_" + dtag, "%m2345i_" + dtag);
      emit_mp5_merge(dtag + "_m34", rv(3), ri(3), rv(4), ri(4), "%m34v_" + dtag, "%m34i_" + dtag);
      emit_mp5_merge(dtag + "_m345", "%m34v_" + dtag, "%m34i_" + dtag, rv(5), ri(5), "%m345v_" + dtag, "%m345i_" + dtag);
      emit_mp5_merge(dtag + "_m67", rv(6), ri(6), rv(7), ri(7), "%m67v_" + dtag, "%m67i_" + dtag);
      emit_mp5_merge(dtag + "_o0", "%m01v_" + dtag, "%m01i_" + dtag, "%m234v_" + dtag, "%m234i_" + dtag, "%o0v_" + dtag, "%o0i_" + dtag);
      emit_mp5_merge(dtag + "_o1", rv(1), ri(1), "%m2345v_" + dtag, "%m2345i_" + dtag, "%o1v_" + dtag, "%o1i_" + dtag);
      emit_mp5_merge(dtag + "_o2", "%m2345v_" + dtag, "%m2345i_" + dtag, rv(6), ri(6), "%o2v_" + dtag, "%o2i_" + dtag);
      emit_mp5_merge(dtag + "_o3", "%m345v_" + dtag, "%m345i_" + dtag, "%m67v_" + dtag, "%m67i_" + dtag, "%o3v_" + dtag, "%o3i_" + dtag);
      out << "            %oh0_" << dtag << " = spirv.IAdd %h_tile, %ty_base : i32\n";
      for (int q = 0; q < 4; ++q) {
        const std::string qp = dtag + "_q" + std::to_string(q);
        if (q == 0) {
          out << "            %oh_" << qp << " = spirv.IAdd %oh0_" << dtag << ", %c0 : i32\n";
        } else {
          out << "            %oh_" << qp << " = spirv.IAdd %oh0_" << dtag << ", %c" << q << " : i32\n";
        }
        out << "            %ok_" << qp << " = spirv.ULessThan %oh_" << qp << ", %oH : i32\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %ok_" << qp << ", ^st_" << qp << ", ^ste_" << qp << "\n"
            << "            ^st_" << qp << ":\n"
            << "              %or_" << qp << " = spirv.IMul %oh_" << qp << ", %oW : i32\n"
            << "              %o0_" << qp << " = spirv.IAdd %op_base, %or_" << qp << " : i32\n"
            << "              %oi_" << qp << " = spirv.IAdd %o0_" << qp << ", %ow3_" << dtag << " : i32\n";
        emit_compact_p2_store_sc(out, qp, dt_mode, "%oi_" + qp, "%o" + std::to_string(q) + "v_" + dtag);
        out << "              %hi_" << qp << " = spirv.ShiftRightArithmetic %o" << q << "i_" << dtag << ", %c31 : i32, i32\n"
            << "              %iv_" << qp << " = spirv.CompositeConstruct %o" << q << "i_" << dtag << ", %hi_" << qp
            << " : (i32, i32) -> vector<2xi32>\n"
            << "              %ip_" << qp << " = spirv.AccessChain %b1_v2i[%c0, %oi_" << qp << "] : " << sbV2I32
            << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "              spirv.Store \"StorageBuffer\" %ip_" << qp << ", %iv_" << qp << " : vector<2xi32>\n"
            << "              spirv.Branch ^ste_" << qp << "\n"
            << "            ^ste_" << qp << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      }
      out << "            spirv.Branch ^s3d_" << dtag << "\n"
          << "          ^s3d_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^dt_f32, ^dt_16\n"
        << "        ^dt_f32:\n";
    emit_fwd_dt("f32", 0);
    out << "          spirv.Branch ^dt_d\n"
        << "        ^dt_16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^dt_bf, ^dt_f16\n"
        << "          ^dt_bf:\n";
    emit_fwd_dt("bf", 1);
    out << "            spirv.Branch ^dt_16d\n"
        << "          ^dt_f16:\n";
    emit_fwd_dt("f16", 2);
    out << "            spirv.Branch ^dt_16d\n"
        << "          ^dt_16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^dt_d\n"
        << "        ^dt_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  } else {
    // Backward: oh_base = h_tile + padH - 4, ow_base = w_tile + padW - 4
    out << "        %hp_" << "b = spirv.IAdd %h_tile, %padH : i32\n"
        << "        %oh_base = spirv.ISub %hp_b, %c4 : i32\n"
        << "        %wp_b = spirv.IAdd %w_tile, %padW : i32\n"
        << "        %ow_base = spirv.ISub %wp_b, %c4 : i32\n";
    auto emit_bwd_dt = [&](const std::string& dtag, int dt_mode) {
      // Stage 1: Cooperative load 20x36 = 720 (grad_out, idx_lo) into LDS
      out << "          spirv.Store \"Function\" %v_k, %tid : i32\n"
          << "          spirv.Store \"Function\" %v_lr, %lr0 : i32\n"
          << "          spirv.Store \"Function\" %v_lc, %lc0 : i32\n"
          << "          spirv.mlir.loop {\n"
          << "            spirv.Branch ^b1h_" << dtag << "\n"
          << "          ^b1h_" << dtag << ":\n"
          << "            %k1_" << dtag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "            %lt1_" << dtag << " = spirv.ULessThan %k1_" << dtag << ", %c720 : i32\n"
          << "            spirv.BranchConditional %lt1_" << dtag << ", ^b1b_" << dtag << ", ^b1e_" << dtag << "\n"
          << "          ^b1b_" << dtag << ":\n"
          << "            %lr1_" << dtag << " = spirv.Load \"Function\" %v_lr : i32\n"
          << "            %lc1_" << dtag << " = spirv.Load \"Function\" %v_lc : i32\n"
          << "            %oh1_" << dtag << " = spirv.IAdd %oh_base, %lr1_" << dtag << " : i32\n"
          << "            %ow1_" << dtag << " = spirv.IAdd %ow_base, %lc1_" << dtag << " : i32\n"
          << "            %hok1_" << dtag << " = spirv.ULessThan %oh1_" << dtag << ", %oH : i32\n"
          << "            %wok1_" << dtag << " = spirv.ULessThan %ow1_" << dtag << ", %oW : i32\n"
          << "            %in1_" << dtag << " = spirv.LogicalAnd %hok1_" << dtag << ", %wok1_" << dtag << " : i1\n"
          << "            spirv.Store \"Function\" %v_f0, %z_f : f32\n"
          << "            spirv.Store \"Function\" %v_i0, %c_m1 : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %in1_" << dtag << ", ^bd1_" << dtag << ", ^bd1d_" << dtag << "\n"
          << "            ^bd1_" << dtag << ":\n"
          << "              %or1_" << dtag << " = spirv.IMul %oh1_" << dtag << ", %oW : i32\n"
          << "              %o0_" << dtag << " = spirv.IAdd %op_base, %or1_" << dtag << " : i32\n"
          << "              %oi1_" << dtag << " = spirv.IAdd %o0_" << dtag << ", %ow1_" << dtag << " : i32\n";
      emit_compact_p2_load_sc(out, dtag + "_b1", dt_mode, "%b1_f32", "%b1_i16", "%oi1_" + dtag, "%gv1_" + dtag);
      out << "              %i2_" << dtag << " = spirv.ShiftLeftLogical %oi1_" << dtag << ", %c1 : i32, i32\n"
          << "              %ip_" << dtag << " = spirv.AccessChain %b2_i32[%c0, %i2_" << dtag << "] : " << sbI32Arr
          << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "              %iv1_" << dtag << " = spirv.Load \"StorageBuffer\" %ip_" << dtag << " : i32\n"
          << "              spirv.Store \"Function\" %v_f0, %gv1_" << dtag << " : f32\n"
          << "              spirv.Store \"Function\" %v_i0, %iv1_" << dtag << " : i32\n"
          << "              spirv.Branch ^bd1d_" << dtag << "\n"
          << "            ^bd1d_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %sg1_" << dtag << " = spirv.Load \"Function\" %v_f0 : f32\n"
          << "            %si1_" << dtag << " = spirv.Load \"Function\" %v_i0 : i32\n"
          << "            %gp1_" << dtag << " = spirv.AccessChain %lds_go[%k1_" << dtag << "] : " << wgF720
          << ", i32 -> " << pWgF32 << "\n"
          << "            %xp1_" << dtag << " = spirv.AccessChain %lds_idx[%k1_" << dtag << "] : " << wgI720
          << ", i32 -> " << pWgI32 << "\n"
          << "            spirv.Store \"Workgroup\" %gp1_" << dtag << ", %sg1_" << dtag << " : f32\n"
          << "            spirv.Store \"Workgroup\" %xp1_" << dtag << ", %si1_" << dtag << " : i32\n"
          << "            %kn1_" << dtag << " = spirv.IAdd %k1_" << dtag << ", %c128 : i32\n"
          << "            %lcn0_" << dtag << " = spirv.IAdd %lc1_" << dtag << ", %c20 : i32\n"
          << "            %lcg_" << dtag << " = spirv.UGreaterThanEqual %lcn0_" << dtag << ", %c36 : i32\n"
          << "            %lcn1_" << dtag << " = spirv.ISub %lcn0_" << dtag << ", %c36 : i32\n"
          << "            %lcn_" << dtag << " = spirv.Select %lcg_" << dtag << ", %lcn1_" << dtag << ", %lcn0_" << dtag << " : i1, i32\n"
          << "            %lrinc_" << dtag << " = spirv.Select %lcg_" << dtag << ", %c4, %c3 : i1, i32\n"
          << "            %lrn_" << dtag << " = spirv.IAdd %lr1_" << dtag << ", %lrinc_" << dtag << " : i32\n"
          << "            spirv.Store \"Function\" %v_k, %kn1_" << dtag << " : i32\n"
          << "            spirv.Store \"Function\" %v_lr, %lrn_" << dtag << " : i32\n"
          << "            spirv.Store \"Function\" %v_lc, %lcn_" << dtag << " : i32\n"
          << "            spirv.Branch ^b1c_" << dtag << "\n"
          << "          ^b1c_" << dtag << ":\n"
          << "            spirv.Branch ^b1h_" << dtag << "\n"
          << "          ^b1e_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";

      // Stage 2: Zero-atomic inverse gather for 4 vertical input pixels per thread from LDS!
      out << "          %iw2_" << dtag << " = spirv.IAdd %w_tile, %tx : i32\n"
          << "          %wok2_" << dtag << " = spirv.ULessThan %iw2_" << dtag << ", %W : i32\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %wok2_" << dtag << ", ^b2g_" << dtag << ", ^b2d_" << dtag << "\n"
          << "          ^b2g_" << dtag << ":\n"
          << "            %ih0_" << dtag << " = spirv.IAdd %h_tile, %ty_base : i32\n"
          << "            %t0a_" << dtag << " = spirv.IMul %ih0_" << dtag << ", %W : i32\n"
          << "            %tgt0_" << dtag << " = spirv.IAdd %t0a_" << dtag << ", %iw2_" << dtag << " : i32\n"
          << "            %tgt1_" << dtag << " = spirv.IAdd %tgt0_" << dtag << ", %W : i32\n"
          << "            %tgt2_" << dtag << " = spirv.IAdd %tgt1_" << dtag << ", %W : i32\n"
          << "            %tgt3_" << dtag << " = spirv.IAdd %tgt2_" << dtag << ", %W : i32\n"
          << "            spirv.Store \"Function\" %v_a0, %z_f : f32\n"
          << "            spirv.Store \"Function\" %v_a1, %z_f : f32\n"
          << "            spirv.Store \"Function\" %v_a2, %z_f : f32\n"
          << "            spirv.Store \"Function\" %v_a3, %z_f : f32\n"
          << "            %rb0_" << dtag << " = spirv.IMul %ty_base, %c36 : i32\n"
          << "            %rb1_" << dtag << " = spirv.IAdd %rb0_" << dtag << ", %tx : i32\n"
          << "            spirv.Store \"Function\" %v_r, %c0 : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^b2rh_" << dtag << "\n"
          << "            ^b2rh_" << dtag << ":\n"
          << "              %r_" << dtag << " = spirv.Load \"Function\" %v_r : i32\n"
          << "              %rlt_" << dtag << " = spirv.ULessThan %r_" << dtag << ", %c8 : i32\n"
          << "              spirv.BranchConditional %rlt_" << dtag << ", ^b2rb_" << dtag << ", ^b2re_" << dtag << "\n"
          << "            ^b2rb_" << dtag << ":\n"
          << "              %r36_" << dtag << " = spirv.IMul %r_" << dtag << ", %c36 : i32\n"
          << "              %rowb_" << dtag << " = spirv.IAdd %rb1_" << dtag << ", %r36_" << dtag << " : i32\n"
          // Determine which of q=0..3 cover this row r (q <= r && r <= q + 4)
          << "              %ok0_" << dtag << " = spirv.ULessThan %r_" << dtag << ", %c5 : i32\n"
          << "              %rm1_" << dtag << " = spirv.ISub %r_" << dtag << ", %c1 : i32\n"
          << "              %ok1_" << dtag << " = spirv.ULessThan %rm1_" << dtag << ", %c5 : i32\n"
          << "              %rm2_" << dtag << " = spirv.ISub %r_" << dtag << ", %c2 : i32\n"
          << "              %ok2_" << dtag << " = spirv.ULessThan %rm2_" << dtag << ", %c5 : i32\n"
          << "              %rm3_" << dtag << " = spirv.ISub %r_" << dtag << ", %c3 : i32\n"
          << "              %ok3_" << dtag << " = spirv.ULessThan %rm3_" << dtag << ", %c5 : i32\n";
      for (int dc = 0; dc < 5; ++dc) {
        const std::string tp = dtag + "_c" + std::to_string(dc);
        if (dc == 0) {
          out << "              %li_" << tp << " = spirv.IAdd %rowb_" << dtag << ", %c0 : i32\n";
        } else {
          out << "              %li_" << tp << " = spirv.IAdd %rowb_" << dtag << ", %c" << dc << " : i32\n";
        }
        out << "              %ip_" << tp << " = spirv.AccessChain %lds_idx[%li_" << tp << "] : " << wgI720
            << ", i32 -> " << pWgI32 << "\n"
            << "              %gp_" << tp << " = spirv.AccessChain %lds_go[%li_" << tp << "] : " << wgF720
            << ", i32 -> " << pWgF32 << "\n"
            << "              %ix_" << tp << " = spirv.Load \"Workgroup\" %ip_" << tp << " : i32\n"
            << "              %go_" << tp << " = spirv.Load \"Workgroup\" %gp_" << tp << " : f32\n";
        for (int q = 0; q < 4; ++q) {
          const std::string qt = tp + "_q" + std::to_string(q);
          out << "              %eq_" << qt << " = spirv.IEqual %ix_" << tp << ", %tgt" << q << "_" << dtag << " : i32\n"
              << "              %ht_" << qt << " = spirv.LogicalAnd %ok" << q << "_" << dtag << ", %eq_" << qt << " : i1\n"
              << "              %ad_" << qt << " = spirv.Select %ht_" << qt << ", %go_" << tp << ", %z_f : i1, f32\n"
              << "              %ap_" << qt << " = spirv.Load \"Function\" %v_a" << q << " : f32\n"
              << "              %an_" << qt << " = spirv.FAdd %ap_" << qt << ", %ad_" << qt << " : f32\n"
              << "              spirv.Store \"Function\" %v_a" << q << ", %an_" << qt << " : f32\n";
        }
      }
      out << "              %rn_" << dtag << " = spirv.IAdd %r_" << dtag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_r, %rn_" << dtag << " : i32\n"
          << "              spirv.Branch ^b2rc_" << dtag << "\n"
          << "            ^b2rc_" << dtag << ":\n"
          << "              spirv.Branch ^b2rh_" << dtag << "\n"
          << "            ^b2re_" << dtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
      for (int q = 0; q < 4; ++q) {
        const std::string qp = dtag + "_bq" + std::to_string(q);
        if (q == 0) {
          out << "            %ih_" << qp << " = spirv.IAdd %ih0_" << dtag << ", %c0 : i32\n";
        } else {
          out << "            %ih_" << qp << " = spirv.IAdd %ih0_" << dtag << ", %c" << q << " : i32\n";
        }
        out << "            %hok_" << qp << " = spirv.ULessThan %ih_" << qp << ", %H : i32\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %hok_" << qp << ", ^bst_" << qp << ", ^bste_" << qp << "\n"
            << "            ^bst_" << qp << ":\n"
            << "              %gi_" << qp << " = spirv.IAdd %ip_base, %tgt" << q << "_" << dtag << " : i32\n"
            << "              %fv_" << qp << " = spirv.Load \"Function\" %v_a" << q << " : f32\n";
        emit_compact_p2_store_sc(out, qp, dt_mode, "%gi_" + qp, "%fv_" + qp);
        out << "              spirv.Branch ^bste_" << qp << "\n"
            << "            ^bste_" << qp << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      }
      out << "            spirv.Branch ^b2d_" << dtag << "\n"
          << "          ^b2d_" << dtag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^dt_f32, ^dt_16\n"
        << "        ^dt_f32:\n";
    emit_bwd_dt("f32", 0);
    out << "          spirv.Branch ^dt_d\n"
        << "        ^dt_16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^dt_bf, ^dt_f16\n"
        << "          ^dt_bf:\n";
    emit_bwd_dt("bf", 1);
    out << "            spirv.Branch ^dt_16d\n"
        << "          ^dt_f16:\n";
    emit_bwd_dt("f16", 2);
    out << "            spirv.Branch ^dt_16d\n"
        << "          ^dt_16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^dt_d\n"
        << "        ^dt_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }

  out << "        spirv.Branch ^end_dims\n"
      << "      ^end_dims:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^end_all\n"
      << "    ^end_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, ";
  if (!is_bwd) {
    out << "@lds_in, @lds_hv, @lds_hi, @arg0_f32, @arg0_i16, @arg1_v2i, @arg2_f32, @arg2_i16";
  } else {
    out << "@lds_go, @lds_idx, @arg0_f32, @arg0_i16, @arg1_f32, @arg1_i16, @arg2_i32";
  }
  out << ", @arg3, @arg4, @arg5, @arg6\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_general_avgpool2d_3x3s1_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  // Compact 7-param LDS-tiled AvgPool2d 3x3 s=1 pad in {0,1} fwd/bwd (2,448 B LDS, 1 barrier, 0 atomics, 0 FDiv when div_ovr==0):
  //   arg0 (W): dst (fwd) / grad_in (bwd), f32/bf16/f16
  //   arg1 (R): src (fwd) / grad_out (bwd), f32/bf16/f16
  //   arg2 (PC): nc_count (N * C)
  //   arg3 (PC): flags (bits[1:0]=dt 0=f32/1=bf16/2=f16, bit6=count_include_pad, bits[9:8]=padH 0..1, bits[11:10]=padW 0..1)
  //   arg4 (PC): pack_hw = (H << 16) | (W & 0xFFFF)
  //   arg5 (PC): pack_ohw = (oH << 16) | (oW & 0xFFFF)
  //   arg6 (PC): divisor_override (0 = exact PyTorch divisor, >0 = override)
  //   grid_x = (N * C) * ((outH + 15) / 16) * ((outW + 31) / 32), LocalSize = (128, 1, 1).
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wgF612 = "!spirv.ptr<!spirv.array<612 x f32>, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @lds_in : " << wgF612 << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lr = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_f0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_idiv = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c26 = spirv.Constant 26 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c34 = spirv.Constant 34 : i32\n"
      << "    %c68 = spirv.Constant 68 : i32\n"
      << "    %c102 = spirv.Constant 102 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c612 = spirv.Constant 612 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %inv3_bits = spirv.Constant " << compact_p2_f32_bits(1.0f / 3.0f) << " : i32\n"
      << "    %inv3_f = spirv.Bitcast %inv3_bits : i32 to f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %lds_in = spirv.mlir.addressof @lds_in : " << wgF612 << "\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n";
  const char* const sn[5] = {"nc_count", "flags", "pack_hw", "pack_ohw", "div_ovr"};
  for (int i = 0; i < 5; ++i) {
    out << "    %p" << (2 + i) << " = spirv.mlir.addressof @arg" << (2 + i) << " : " << sbI32 << "\n"
        << "    %p" << (2 + i) << "_0 = spirv.AccessChain %p" << (2 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (2 + i) << "_0 : i32\n";
  }
  out << "    %H = spirv.ShiftRightLogical %pack_hw, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %pack_hw, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %pack_ohw, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %pack_ohw, %c_ffff : i32\n"
      << "    %h_nz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %w_nz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %oh_nz = spirv.INotEqual %oH, %c0 : i32\n"
      << "    %ow_nz = spirv.INotEqual %oW, %c0 : i32\n"
      << "    %nc_nz = spirv.INotEqual %nc_count, %c0 : i32\n"
      << "    %d0_ok = spirv.LogicalAnd %h_nz, %w_nz : i1\n"
      << "    %d1_ok = spirv.LogicalAnd %oh_nz, %ow_nz : i1\n"
      << "    %d2_ok = spirv.LogicalAnd %d0_ok, %d1_ok : i1\n"
      << "    %d_ok = spirv.LogicalAnd %d2_ok, %nc_nz : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %d_ok, ^go_dims, ^end_all\n"
      << "    ^go_dims:\n"
      << "      %outH = spirv.IAdd " << (is_bwd ? "%H" : "%oH") << ", %c0 : i32\n"
      << "      %outW = spirv.IAdd " << (is_bwd ? "%W" : "%oW") << ", %c0 : i32\n"
      << "      %owp31 = spirv.IAdd %outW, %c31 : i32\n"
      << "      %tx_n = spirv.ShiftRightLogical %owp31, %c5 : i32, i32\n"
      << "      %ohp15 = spirv.IAdd %outH, %c15 : i32\n"
      << "      %ty_n = spirv.ShiftRightLogical %ohp15, %c4 : i32, i32\n"
      << "      %txy_n = spirv.IMul %tx_n, %ty_n : i32\n"
      << "      %tot_wg = spirv.IMul %nc_count, %txy_n : i32\n"
      << "      %wg_ok = spirv.ULessThan %wid, %tot_wg : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %wg_ok, ^go_wg, ^end_dims\n"
      << "      ^go_wg:\n"
      << "        %tx_t = spirv.UMod %wid, %tx_n : i32\n"
      << "        %wt0 = spirv.UDiv %wid, %tx_n : i32\n"
      << "        %ty_t = spirv.UMod %wt0, %ty_n : i32\n"
      << "        %nc = spirv.UDiv %wt0, %ty_n : i32\n"
      << "        %h_tile = spirv.ShiftLeftLogical %ty_t, %c4 : i32, i32\n"
      << "        %w_tile = spirv.ShiftLeftLogical %tx_t, %c5 : i32, i32\n"
      << "        %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "        %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "        %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "        %cip_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "        %cip_b = spirv.BitwiseAnd %cip_s, %c1 : i32\n"
      << "        %count_inc_pad = spirv.INotEqual %cip_b, %c0 : i32\n"
      << "        %ph_s = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "        %padH = spirv.BitwiseAnd %ph_s, %c3 : i32\n"
      << "        %pw_s = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "        %padW = spirv.BitwiseAnd %pw_s, %c3 : i32\n"
      << "        %has_div_ovr = spirv.INotEqual %div_ovr, %c0 : i32\n"
      << "        %H_ppad = spirv.IAdd %H, %padH : i32\n"
      << "        %W_ppad = spirv.IAdd %W, %padW : i32\n"
      << "        %HW = spirv.IMul %H, %W : i32\n"
      << "        %oHW = spirv.IMul %oH, %oW : i32\n"
      << "        %ip_base = spirv.IMul %nc, %HW : i32\n"
      << "        %op_base = spirv.IMul %nc, %oHW : i32\n"
      << "        %tx = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "        %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "        %ty_base = spirv.ShiftLeftLogical %warp, %c2 : i32, i32\n"
      << "        spirv.Store \"Function\" %v_idiv, %z_f : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %has_div_ovr, ^idv_t, ^idv_e\n"
      << "        ^idv_t:\n"
      << "          %idv_f = spirv.ConvertSToF %div_ovr : i32 to f32\n"
      << "          %idv_r = spirv.FDiv %one_f, %idv_f : f32\n"
      << "          spirv.Store \"Function\" %v_idiv, %idv_r : f32\n"
      << "          spirv.Branch ^idv_e\n"
      << "        ^idv_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %idiv = spirv.Load \"Function\" %v_idiv : f32\n"
      // Initial (lr0, lc0) for k = tid in 0..127 with TW_IN = 34 (0 UDiv!)
      << "        %ge34 = spirv.UGreaterThanEqual %tid, %c34 : i32\n"
      << "        %ge68 = spirv.UGreaterThanEqual %tid, %c68 : i32\n"
      << "        %ge102 = spirv.UGreaterThanEqual %tid, %c102 : i32\n"
      << "        %r0_a = spirv.Select %ge34, %c1, %c0 : i1, i32\n"
      << "        %r0_b = spirv.Select %ge68, %c2, %r0_a : i1, i32\n"
      << "        %lr0 = spirv.Select %ge102, %c3, %r0_b : i1, i32\n"
      << "        %lr0_34 = spirv.IMul %lr0, %c34 : i32\n"
      << "        %lc0 = spirv.ISub %tid, %lr0_34 : i32\n";
  if (!is_bwd) {
    out << "        %src_h0 = spirv.ISub %h_tile, %padH : i32\n"
        << "        %src_w0 = spirv.ISub %w_tile, %padW : i32\n";
  } else {
    out << "        %hp_b = spirv.IAdd %h_tile, %padH : i32\n"
        << "        %src_h0 = spirv.ISub %hp_b, %c2 : i32\n"
        << "        %wp_b = spirv.IAdd %w_tile, %padW : i32\n"
        << "        %src_w0 = spirv.ISub %wp_b, %c2 : i32\n";
  }

  auto emit_ap3_dt = [&](const std::string& dtag, int dt_mode) {
    // Stage 1: Cooperative load 18x34 = 612 into lds_in (bwd pre-scales by inv_div ONCE!)
    const char* const sH_lim = is_bwd ? "%oH" : "%H";
    const char* const sW_lim = is_bwd ? "%oW" : "%W";
    const char* const sPlane = is_bwd ? "%op_base" : "%ip_base";
    const char* const dPlane = is_bwd ? "%ip_base" : "%op_base";
    out << "          spirv.Store \"Function\" %v_k, %tid : i32\n"
        << "          spirv.Store \"Function\" %v_lr, %lr0 : i32\n"
        << "          spirv.Store \"Function\" %v_lc, %lc0 : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^l1h_" << dtag << "\n"
        << "          ^l1h_" << dtag << ":\n"
        << "            %k1_" << dtag << " = spirv.Load \"Function\" %v_k : i32\n"
        << "            %lt1_" << dtag << " = spirv.ULessThan %k1_" << dtag << ", %c612 : i32\n"
        << "            spirv.BranchConditional %lt1_" << dtag << ", ^l1b_" << dtag << ", ^l1e_" << dtag << "\n"
        << "          ^l1b_" << dtag << ":\n"
        << "            %lr1_" << dtag << " = spirv.Load \"Function\" %v_lr : i32\n"
        << "            %lc1_" << dtag << " = spirv.Load \"Function\" %v_lc : i32\n"
        << "            %sh1_" << dtag << " = spirv.IAdd %src_h0, %lr1_" << dtag << " : i32\n"
        << "            %sw1_" << dtag << " = spirv.IAdd %src_w0, %lc1_" << dtag << " : i32\n"
        << "            %hok1_" << dtag << " = spirv.ULessThan %sh1_" << dtag << ", " << sH_lim << " : i32\n"
        << "            %wok1_" << dtag << " = spirv.ULessThan %sw1_" << dtag << ", " << sW_lim << " : i32\n"
        << "            %in1_" << dtag << " = spirv.LogicalAnd %hok1_" << dtag << ", %wok1_" << dtag << " : i1\n"
        << "            spirv.Store \"Function\" %v_f0, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %in1_" << dtag << ", ^ld1_" << dtag << ", ^ld1d_" << dtag << "\n"
        << "            ^ld1_" << dtag << ":\n"
        << "              %sr1_" << dtag << " = spirv.IMul %sh1_" << dtag << ", " << sW_lim << " : i32\n"
        << "              %e0_" << dtag << " = spirv.IAdd " << sPlane << ", %sr1_" << dtag << " : i32\n"
        << "              %el1_" << dtag << " = spirv.IAdd %e0_" << dtag << ", %sw1_" << dtag << " : i32\n";
    emit_compact_p2_load_sc(out, dtag + "_s1", dt_mode, "%b1_f32", "%b1_i16", "%el1_" + dtag, "%lv1_" + dtag);
    if (is_bwd) {
      emit_compact_avgpool3s1_inv1d(out, dtag + "_bh", "%sh1_" + dtag, "%H", "%padH", "%H_ppad", "%brh_" + dtag);
      emit_compact_avgpool3s1_inv1d(out, dtag + "_bw", "%sw1_" + dtag, "%W", "%padW", "%W_ppad", "%brw_" + dtag);
      out << "              %brp_" << dtag << " = spirv.FMul %brh_" << dtag << ", %brw_" << dtag << " : f32\n"
          << "              %bsc_" << dtag << " = spirv.Select %has_div_ovr, %idiv, %brp_" << dtag << " : i1, f32\n"
          << "              %bsv_" << dtag << " = spirv.FMul %lv1_" << dtag << ", %bsc_" << dtag << " : f32\n"
          << "              spirv.Store \"Function\" %v_f0, %bsv_" << dtag << " : f32\n";
    } else {
      out << "              spirv.Store \"Function\" %v_f0, %lv1_" << dtag << " : f32\n";
    }
    out << "              spirv.Branch ^ld1d_" << dtag << "\n"
        << "            ^ld1d_" << dtag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %sv1_" << dtag << " = spirv.Load \"Function\" %v_f0 : f32\n"
        << "            %lp1_" << dtag << " = spirv.AccessChain %lds_in[%k1_" << dtag << "] : " << wgF612
        << ", i32 -> " << pWgF32 << "\n"
        << "            spirv.Store \"Workgroup\" %lp1_" << dtag << ", %sv1_" << dtag << " : f32\n"
        << "            %kn1_" << dtag << " = spirv.IAdd %k1_" << dtag << ", %c128 : i32\n"
        << "            %lcn0_" << dtag << " = spirv.IAdd %lc1_" << dtag << ", %c26 : i32\n"
        << "            %lcg_" << dtag << " = spirv.UGreaterThanEqual %lcn0_" << dtag << ", %c34 : i32\n"
        << "            %lcn1_" << dtag << " = spirv.ISub %lcn0_" << dtag << ", %c34 : i32\n"
        << "            %lcn_" << dtag << " = spirv.Select %lcg_" << dtag << ", %lcn1_" << dtag << ", %lcn0_" << dtag << " : i1, i32\n"
        << "            %lrinc_" << dtag << " = spirv.Select %lcg_" << dtag << ", %c4, %c3 : i1, i32\n"
        << "            %lrn_" << dtag << " = spirv.IAdd %lr1_" << dtag << ", %lrinc_" << dtag << " : i32\n"
        << "            spirv.Store \"Function\" %v_k, %kn1_" << dtag << " : i32\n"
        << "            spirv.Store \"Function\" %v_lr, %lrn_" << dtag << " : i32\n"
        << "            spirv.Store \"Function\" %v_lc, %lcn_" << dtag << " : i32\n"
        << "            spirv.Branch ^l1c_" << dtag << "\n"
        << "          ^l1c_" << dtag << ":\n"
        << "            spirv.Branch ^l1h_" << dtag << "\n"
        << "          ^l1e_" << dtag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";

    // Stage 2: 6-row sliding register window -> 4 vertical outputs per thread, 100% coalesced!
    out << "          %ow2_" << dtag << " = spirv.IAdd %w_tile, %tx : i32\n"
        << "          %owok2_" << dtag << " = spirv.ULessThan %ow2_" << dtag << ", %outW : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %owok2_" << dtag << ", ^s2g_" << dtag << ", ^s2d_" << dtag << "\n"
        << "          ^s2g_" << dtag << ":\n"
        << "            %tb34_" << dtag << " = spirv.IMul %ty_base, %c34 : i32\n"
        << "            %rb0_" << dtag << " = spirv.IAdd %tb34_" << dtag << ", %tx : i32\n"
        << "            %oh0_" << dtag << " = spirv.IAdd %h_tile, %ty_base : i32\n";
    if (!is_bwd) {
      emit_compact_avgpool3s1_inv1d(out, dtag + "_fw", "%ow2_" + dtag, "%W", "%padW", "%W_ppad", "%frw_" + dtag);
    }
    std::string hs_r[6];
    for (int r = 0; r < 6; ++r) {
      const std::string rp = dtag + "_r" + std::to_string(r);
      if (r == 0) {
        out << "            %ri0_" << rp << " = spirv.IAdd %rb0_" << dtag << ", %c0 : i32\n";
      } else {
        out << "            %c34_" << rp << " = spirv.Constant " << (r * 34) << " : i32\n"
            << "            %ri0_" << rp << " = spirv.IAdd %rb0_" << dtag << ", %c34_" << rp << " : i32\n";
      }
      out << "            %ri1_" << rp << " = spirv.IAdd %ri0_" << rp << ", %c1 : i32\n"
          << "            %ri2_" << rp << " = spirv.IAdd %ri0_" << rp << ", %c2 : i32\n"
          << "            %lp0_" << rp << " = spirv.AccessChain %lds_in[%ri0_" << rp << "] : " << wgF612 << ", i32 -> " << pWgF32 << "\n"
          << "            %lp1_" << rp << " = spirv.AccessChain %lds_in[%ri1_" << rp << "] : " << wgF612 << ", i32 -> " << pWgF32 << "\n"
          << "            %lp2_" << rp << " = spirv.AccessChain %lds_in[%ri2_" << rp << "] : " << wgF612 << ", i32 -> " << pWgF32 << "\n"
          << "            %lv0_" << rp << " = spirv.Load \"Workgroup\" %lp0_" << rp << " : f32\n"
          << "            %lv1_" << rp << " = spirv.Load \"Workgroup\" %lp1_" << rp << " : f32\n"
          << "            %lv2_" << rp << " = spirv.Load \"Workgroup\" %lp2_" << rp << " : f32\n"
          << "            %hs0_" << rp << " = spirv.FAdd %lv0_" << rp << ", %lv1_" << rp << " : f32\n"
          << "            %hs_" << rp << " = spirv.FAdd %hs0_" << rp << ", %lv2_" << rp << " : f32\n";
      hs_r[r] = "%hs_" + rp;
      if (r >= 2) {
        const int q = r - 2;
        const std::string qp = dtag + "_q" + std::to_string(q);
        if (q == 0) {
          out << "            %oh_" << qp << " = spirv.IAdd %oh0_" << dtag << ", %c0 : i32\n";
        } else {
          out << "            %oh_" << qp << " = spirv.IAdd %oh0_" << dtag << ", %c" << q << " : i32\n";
        }
        out << "            %ok_" << qp << " = spirv.ULessThan %oh_" << qp << ", %outH : i32\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %ok_" << qp << ", ^st_" << qp << ", ^ste_" << qp << "\n"
            << "            ^st_" << qp << ":\n"
            << "              %vs0_" << qp << " = spirv.FAdd " << hs_r[r - 2] << ", " << hs_r[r - 1] << " : f32\n"
            << "              %vs_" << qp << " = spirv.FAdd %vs0_" << qp << ", " << hs_r[r] << " : f32\n";
        std::string fin_v = "%vs_" + qp;
        if (!is_bwd) {
          emit_compact_avgpool3s1_inv1d(out, qp + "_fh", "%oh_" + qp, "%H", "%padH", "%H_ppad", "%frh_" + qp);
          out << "              %fp_" << qp << " = spirv.FMul %frh_" << qp << ", %frw_" << dtag << " : f32\n"
              << "              %fsc_" << qp << " = spirv.Select %has_div_ovr, %idiv, %fp_" << qp << " : i1, f32\n"
              << "              %fv_" << qp << " = spirv.FMul %vs_" << qp << ", %fsc_" << qp << " : f32\n";
          fin_v = "%fv_" + qp;
        }
        out << "              %dr_" << qp << " = spirv.IMul %oh_" << qp << ", %outW : i32\n"
            << "              %d0_" << qp << " = spirv.IAdd " << dPlane << ", %dr_" << qp << " : i32\n"
            << "              %di_" << qp << " = spirv.IAdd %d0_" << qp << ", %ow2_" << dtag << " : i32\n";
        emit_compact_p2_store_sc(out, qp, dt_mode, "%di_" + qp, fin_v);
        out << "              spirv.Branch ^ste_" << qp << "\n"
            << "            ^ste_" << qp << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      }
    }
    out << "            spirv.Branch ^s2d_" << dtag << "\n"
        << "          ^s2d_" << dtag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^dt_f32, ^dt_16\n"
      << "        ^dt_f32:\n";
  emit_ap3_dt("f32", 0);
  out << "          spirv.Branch ^dt_d\n"
      << "        ^dt_16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^dt_bf, ^dt_f16\n"
      << "          ^dt_bf:\n";
  emit_ap3_dt("bf", 1);
  out << "            spirv.Branch ^dt_16d\n"
      << "          ^dt_f16:\n";
  emit_ap3_dt("f16", 2);
  out << "            spirv.Branch ^dt_16d\n"
      << "          ^dt_16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^dt_d\n"
      << "        ^dt_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^end_dims\n"
      << "      ^end_dims:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^end_all\n"
      << "    ^end_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @lds_in, "
      << "@arg0_f32, @arg0_i16, @arg1_f32, @arg1_i16, @arg2, @arg3, @arg4, @arg5, @arg6\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
