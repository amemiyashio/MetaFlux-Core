// Batch 205 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//   1. b205::emit_topk_stream_gt1024: Zero-Barrier Per-Warp Register + 256-Slot Private Bank
//      Streaming TopK for N > 1024 (1 <= K <= 128, !dt_i64 && !median_mode) inside existing
//      metaflux_general_topk Mode 0 (100% ABI-compatible with adapters/cuda/driver/provider_launch.c!):
//        - Exact 8,192 B LDS budget (@shKey[1024] + @shIdx[1024] = 4 warps x 256-slot private banks;
//          16 SG/SIMD, 0 spills, 0 atomics).
//        - rows_in_wg >= 2 (e.g. rows=4, 16, 64, ...): 1 warp per row (4 rows in parallel per WG,
//          ZERO ControlBarriers in the ENTIRE kernel!).
//        - rows_in_wg == 1 (e.g. rows=1 single-token LLM decode): all 4 warps stream disjoint
//          8-elem-aligned slices of [0..N) with ZERO barriers during the scan + 1 single barrier at end!
//        - K == 1: 16B vectorized scan (v4f for f32, v4i for i32/bf16/f16 with pre-alignment peel)
//          with 1-op IEEE-754 float early filter + warp ballot skip (~99.9% skip -> memory BW bound!).
//        - 2 <= K <= 128: running sorted top-M (M in {32,64,128}) lives 100% in registers (rk0..rk3,
//          ri0..ri3) with exact (K-1)-th threshold broadcast via Shuffle; 16B vectorized scan with 1-op
//          float early filter + zero-double-read warp-ballot compaction into private 256-slot LDS bank
//          (spirv.BitCount) + cascading A->B->C bitonic half-cleaner register merge (0 barriers!).
//   2. build_b205_dwconv2d_s2_fwd_bwdin_spirv_mlir / build_b205_dwconv2d_s2_bwdwt_spirv_mlir:
//      6 compact split SPIR-V 1.6 kernels for stride-2 DepthwiseConv2d KxK s=2 p=K/2 d=1 dm=1
//      (K in {3, 5, 7}, dt in {0=f32, 1=bf16, 2=f16}, arbitrary 1 <= N, C, H_in, W_in, H_out, W_out <= 65535):
//        - metaflux_general_dwconv2d_{3x3,5x5,7x7}s2_fwd_bwdin (8 params = 4 SSBO + 4 PC = 16 B, 0 B LDS)
//        - metaflux_general_dwconv2d_{3x3,5x5,7x7}s2_bwdwt     (7 params = 3 SSBO + 4 PC = 16 B, <=1024 B LDS)

namespace b205 {

inline void emit_f32_u32_to_key(std::ostringstream& out, const std::string& pfx,
                                const std::string& u_ssa, const std::string& out_k) {
  out << "            %fk_n0_" << pfx << " = spirv.IEqual " << u_ssa << ", %c_sign : i32\n"
      << "            %fk_u1_" << pfx << " = spirv.Select %fk_n0_" << pfx << ", %c0, " << u_ssa << " : i1, i32\n"
      << "            %fk_ab_" << pfx << " = spirv.BitwiseAnd %fk_u1_" << pfx << ", %c_abs : i32\n"
      << "            %fk_na_" << pfx << " = spirv.UGreaterThan %fk_ab_" << pfx << ", %c_inf : i32\n"
      << "            %fk_u2_" << pfx << " = spirv.Select %fk_na_" << pfx << ", %c_qnan, %fk_u1_" << pfx << " : i1, i32\n"
      << "            %fk_ng_" << pfx << " = spirv.SLessThan %fk_u2_" << pfx << ", %c0 : i32\n"
      << "            %fk_xn_" << pfx << " = spirv.BitwiseXor %fk_u2_" << pfx << ", %c_m1 : i32\n"
      << "            %fk_xp_" << pfx << " = spirv.BitwiseXor %fk_u2_" << pfx << ", %c_sign : i32\n"
      << "            %fk_k0_" << pfx << " = spirv.Select %fk_ng_" << pfx << ", %fk_xn_" << pfx << ", %fk_xp_" << pfx << " : i1, i32\n"
      << "            %fk_nm_" << pfx << " = spirv.LogicalAnd %fk_na_" << pfx << ", %nan_is_min_key : i1\n"
      << "            " << out_k << " = spirv.Select %fk_nm_" << pfx << ", %c0, %fk_k0_" << pfx << " : i1, i32\n";
}

inline void emit_unpack_i32_pair_16b(std::ostringstream& out, const std::string& tag, int dt_mode,
                                     const std::string& w_ssa, std::string& out_f0,
                                     std::string& out_f1) {
  out_f0 = "%up16_" + tag + "_0";
  out_f1 = "%up16_" + tag + "_1";
  if (dt_mode == 1) {
    out << "          %upb0_" << tag << " = spirv.ShiftLeftLogical " << w_ssa << ", %c16 : i32, i32\n"
        << "          %upb1_" << tag << " = spirv.BitwiseAnd " << w_ssa << ", %c_hi16 : i32\n"
        << "          " << out_f0 << " = spirv.Bitcast %upb0_" << tag << " : i32 to f32\n"
        << "          " << out_f1 << " = spirv.Bitcast %upb1_" << tag << " : i32 to f32\n";
  } else {
    out << "          %uph_" << tag << " = spirv.Bitcast " << w_ssa << " : i32 to vector<2xf16>\n"
        << "          %upf_" << tag << " = spirv.FConvert %uph_" << tag << " : vector<2xf16> to vector<2xf32>\n"
        << "          " << out_f0 << " = spirv.CompositeExtract %upf_" << tag << "[0 : i32] : vector<2xf32>\n"
        << "          " << out_f1 << " = spirv.CompositeExtract %upf_" << tag << "[1 : i32] : vector<2xf32>\n";
  }
}

inline void emit_pack_store_i32_16b(std::ostringstream& out, const std::string& tag, int dt_mode,
                                    const std::string& widx, const std::string& f0,
                                    const std::string& f1) {
  const char* const sbI32Arr =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
  if (dt_mode == 1) {
    const std::string fs[2] = {f0, f1};
    for (int j = 0; j < 2; ++j) {
      out << "          %p2b_" << tag << "_" << j << " = spirv.Bitcast " << fs[j] << " : f32 to i32\n"
          << "          %p2s_" << tag << "_" << j << " = spirv.ShiftRightLogical %p2b_" << tag << "_" << j << ", %c16 : i32, i32\n"
          << "          %p2l_" << tag << "_" << j << " = spirv.BitwiseAnd %p2s_" << tag << "_" << j << ", %c1 : i32\n"
          << "          %p2a_" << tag << "_" << j << " = spirv.IAdd %p2l_" << tag << "_" << j << ", %c_7fff : i32\n"
          << "          %p2m_" << tag << "_" << j << " = spirv.IAdd %p2b_" << tag << "_" << j << ", %p2a_" << tag << "_" << j << " : i32\n"
          << "          %p2r_" << tag << "_" << j << " = spirv.ShiftRightLogical %p2m_" << tag << "_" << j << ", %c16 : i32, i32\n";
    }
    out << "          %p2h_" << tag << " = spirv.ShiftLeftLogical %p2r_" << tag << "_1, %c16 : i32, i32\n"
        << "          %p2pk_" << tag << " = spirv.BitwiseOr %p2r_" << tag << "_0, %p2h_" << tag << " : i32\n";
  } else {
    out << "          %p2f_" << tag << " = spirv.CompositeConstruct " << f0 << ", " << f1
        << " : (f32, f32) -> vector<2xf32>\n"
        << "          %p2h_" << tag << " = spirv.FConvert %p2f_" << tag
        << " : vector<2xf32> to vector<2xf16>\n"
        << "          %p2pk_" << tag << " = spirv.Bitcast %p2h_" << tag
        << " : vector<2xf16> to i32\n";
  }
  out << "          %p2p_" << tag << " = spirv.AccessChain %b0_i32[%c0, " << widx << "] : "
      << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %p2p_" << tag << ", %p2pk_" << tag << " : i32\n";
}

// =============================================================================
// Task 1: Zero-Barrier Per-Warp Register + 256-Slot Private Bank Streaming TopK
//         for N > 1024 (1 <= K <= 128) in Mode 0
// =============================================================================
inline void emit_topk_stream_gt1024(
    std::ostringstream& out,
    const std::function<void(const std::string&, const char*, const char*, const char*,
                             const std::string&, const std::string&, const std::string&)>& emit_load_key,
    const std::function<void(const std::string&, const std::string&, const std::string&,
                             const std::string&, const std::string&, const std::string&)>& emit_better32,
    const std::function<void(const std::string&, const std::string&, const std::string&,
                             const std::string&)>& emit_copy_out,
    const std::function<void(const std::string&, bool, const std::string&, const std::string&,
                             const std::string&, const std::string&, std::string&, std::string&,
                             std::string&)>& emit_w32_sort,
    const std::function<void(const std::string&, bool, const std::string&, const std::string&,
                             const std::string&, const std::string&, std::string&, std::string&,
                             std::string&)>& emit_w32_merge) {
  const char* const sbV4F =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbV4I =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const wg1024 = "!spirv.ptr<!spirv.array<1024 x i32>, Workgroup>";
  const char* const pWgI32 = "!spirv.ptr<i32, Workgroup>";

  // Fast conservative 1-op float predicate (handles finite/+-inf/NaN; false positives only on
  // losing NaNs which exact key check immediately filters out).
  auto emit_flt_fast = [&](const std::string& pfx, const std::string& f_ssa,
                           const std::string& thf_ssa, const std::string& out_b) {
    out << "                      %ff_gt_" << pfx << " = spirv.FUnordGreaterThan " << f_ssa << ", "
        << thf_ssa << " : f32\n"
        << "                      %ff_lt_" << pfx << " = spirv.FUnordLessThan " << f_ssa << ", "
        << thf_ssa << " : f32\n"
        << "                      " << out_b << " = spirv.Select %largest, %ff_gt_" << pfx
        << ", %ff_lt_" << pfx << " : i1, i1\n";
  };

  // Decode ordered key -> (v_thf, v_thi, v_thok) for fast float/int early filtering.
  auto emit_decode_thresh = [&](const std::string& pfx, const std::string& key_ssa) {
    out << "                  spirv.Store \"Function\" %v_thk, " << key_ssa << " : i32\n"
        << "                  %dt_ti_" << pfx << " = spirv.BitwiseXor " << key_ssa << ", %c_sign : i32\n"
        << "                  spirv.Store \"Function\" %v_thi, %dt_ti_" << pfx << " : i32\n"
        << "                  %dt_g0_" << pfx << " = spirv.SLessThan " << key_ssa << ", %c0 : i32\n"
        << "                  %dt_up_" << pfx << " = spirv.BitwiseXor " << key_ssa << ", %c_sign : i32\n"
        << "                  %dt_un_" << pfx << " = spirv.BitwiseXor " << key_ssa << ", %c_m1 : i32\n"
        << "                  %dt_fu_" << pfx << " = spirv.Select %dt_g0_" << pfx << ", %dt_up_" << pfx
        << ", %dt_un_" << pfx << " : i1, i32\n"
        << "                  %dt_ff_" << pfx << " = spirv.Bitcast %dt_fu_" << pfx << " : i32 to f32\n"
        << "                  spirv.Store \"Function\" %v_thf, %dt_ff_" << pfx << " : f32\n"
        << "                  %dt_n1_" << pfx << " = spirv.IEqual " << key_ssa << ", %c_nan_key : i32\n"
        << "                  %dt_z0_" << pfx << " = spirv.IEqual " << key_ssa << ", %c0 : i32\n"
        << "                  %dt_s0_" << pfx << " = spirv.IEqual " << key_ssa << ", %k_sent : i32\n"
        << "                  %dt_n2_" << pfx << " = spirv.LogicalAnd %dt_z0_" << pfx << ", %nan_is_min_key : i1\n"
        << "                  %dt_ba_" << pfx << " = spirv.LogicalOr %dt_n1_" << pfx << ", %dt_n2_" << pfx << " : i1\n"
        << "                  %dt_bb_" << pfx << " = spirv.LogicalOr %dt_ba_" << pfx << ", %dt_s0_" << pfx << " : i1\n"
        << "                  %dt_fok_" << pfx << " = spirv.LogicalNot %dt_bb_" << pfx << " : i1\n"
        << "                  %dt_ok_" << pfx << " = spirv.LogicalOr %dt_i32, %dt_fok_" << pfx << " : i1\n"
        << "                  spirv.Store \"Function\" %v_thok, %dt_ok_" << pfx << " : i1\n";
  };

  auto emit_update_best_k1 = [&](const std::string& pfx, const std::string& cand_k,
                                 const std::string& cand_i) {
    out << "                %k1_ck_" << pfx << " = spirv.Load \"Function\" %v_bk : i32\n"
        << "                %k1_ci_" << pfx << " = spirv.Load \"Function\" %v_bi : i32\n";
    emit_better32("k1_" + pfx, cand_k, cand_i, "%k1_ck_" + pfx, "%k1_ci_" + pfx, "%k1_bt_" + pfx);
    out << "                %k1_nk_" << pfx << " = spirv.Select %k1_bt_" << pfx << ", " << cand_k
        << ", %k1_ck_" << pfx << " : i1, i32\n"
        << "                %k1_ni_" << pfx << " = spirv.Select %k1_bt_" << pfx << ", " << cand_i
        << ", %k1_ci_" << pfx << " : i1, i32\n"
        << "                spirv.Store \"Function\" %v_bk, %k1_nk_" << pfx << " : i32\n"
        << "                spirv.Store \"Function\" %v_bi, %k1_ni_" << pfx << " : i32\n";
  };

  // Warp-uniform append of 1 predicate per lane into private 256-slot bank shKey/shIdx[bank_b + bcnt..].
  auto emit_warp_append_1 = [&](const std::string& pfx, const std::string& pred_ssa,
                                const std::string& key_ssa, const std::string& idx_ssa) {
    out << "                      %wa_bv_" << pfx << " = spirv.GroupNonUniformBallot <Subgroup> " << pred_ssa
        << " : vector<4xi32>\n"
        << "                      %wa_bm_" << pfx << " = spirv.CompositeExtract %wa_bv_" << pfx << "[0 : i32] : vector<4xi32>\n"
        << "                      %wa_nz_" << pfx << " = spirv.INotEqual %wa_bm_" << pfx << ", %c0 : i32\n"
        << "                      spirv.mlir.selection {\n"
        << "                        spirv.BranchConditional %wa_nz_" << pfx << ", ^wa_g_" << pfx << ", ^wa_e_" << pfx << "\n"
        << "                      ^wa_g_" << pfx << ":\n"
        << "                        %wa_cn_" << pfx << " = spirv.BitCount %wa_bm_" << pfx << " : i32\n"
        << "                        %wa_b0_" << pfx << " = spirv.Load \"Function\" %v_bcnt : i32\n"
        << "                        spirv.mlir.selection {\n"
        << "                          spirv.BranchConditional " << pred_ssa << ", ^wa_w_" << pfx << ", ^wa_we_" << pfx << "\n"
        << "                        ^wa_w_" << pfx << ":\n"
        << "                          %wa_lo_" << pfx << " = spirv.BitwiseAnd %wa_bm_" << pfx << ", %lt_lane_mask : i32\n"
        << "                          %wa_rk_" << pfx << " = spirv.BitCount %wa_lo_" << pfx << " : i32\n"
        << "                          %wa_s0_" << pfx << " = spirv.IAdd %st_bank, %wa_b0_" << pfx << " : i32\n"
        << "                          %wa_sl_" << pfx << " = spirv.IAdd %wa_s0_" << pfx << ", %wa_rk_" << pfx << " : i32\n"
        << "                          %wa_kp_" << pfx << " = spirv.AccessChain %sh_key[%wa_sl_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                          %wa_ip_" << pfx << " = spirv.AccessChain %sh_idx[%wa_sl_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                          spirv.Store \"Workgroup\" %wa_kp_" << pfx << ", " << key_ssa << " : i32\n"
        << "                          spirv.Store \"Workgroup\" %wa_ip_" << pfx << ", " << idx_ssa << " : i32\n"
        << "                          spirv.Branch ^wa_we_" << pfx << "\n"
        << "                        ^wa_we_" << pfx << ":\n"
        << "                          spirv.mlir.merge\n"
        << "                        }\n"
        << "                        %wa_b1_" << pfx << " = spirv.IAdd %wa_b0_" << pfx << ", %wa_cn_" << pfx << " : i32\n"
        << "                        spirv.Store \"Function\" %v_bcnt, %wa_b1_" << pfx << " : i32\n"
        << "                        spirv.Branch ^wa_e_" << pfx << "\n"
        << "                      ^wa_e_" << pfx << ":\n"
        << "                        spirv.mlir.merge\n"
        << "                      }\n";
  };

  // Cascading A->B->C bitonic half-cleaner merge of a REVERSE-sorted 32-elem chunk (rev_k, rev_i)
  // into running sorted register top-M: (v_rk0..v_rk3, v_ri0..v_ri3). ZERO LDS, ZERO barriers!
  auto emit_cascade_merge_rev = [&](const std::string& pfx, const std::string& rev_k,
                                    const std::string& rev_i) {
    out << "                  spirv.Store \"Function\" %v_bk, " << rev_k << " : i32\n"
        << "                  spirv.Store \"Function\" %v_bi, " << rev_i << " : i32\n"
        // Stage A (65 <= K <= 128): bubble candidate through (rk3, rk2)
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %st_k_gt64, ^cmA_" << pfx << ", ^cmAe_" << pfx << "\n"
        << "                  ^cmA_" << pfx << ":\n"
        << "                    %ca_ck_" << pfx << " = spirv.Load \"Function\" %v_bk : i32\n"
        << "                    %ca_ci_" << pfx << " = spirv.Load \"Function\" %v_bi : i32\n"
        << "                    %ca_k3_" << pfx << " = spirv.Load \"Function\" %v_rk3 : i32\n"
        << "                    %ca_i3_" << pfx << " = spirv.Load \"Function\" %v_ri3 : i32\n";
    emit_better32("ca3_" + pfx, "%ca_k3_" + pfx, "%ca_i3_" + pfx, "%ca_ck_" + pfx, "%ca_ci_" + pfx, "%ca_b3_" + pfx);
    out << "                    %ca_h3k_" << pfx << " = spirv.Select %ca_b3_" << pfx << ", %ca_k3_" << pfx << ", %ca_ck_" << pfx << " : i1, i32\n"
        << "                    %ca_h3i_" << pfx << " = spirv.Select %ca_b3_" << pfx << ", %ca_i3_" << pfx << ", %ca_ci_" << pfx << " : i1, i32\n";
    std::string ca_t3k, ca_t3kl, ca_t3i;
    emit_w32_merge("ca3m_" + pfx, false, "%false_b", "%ca_h3k_" + pfx, "%c0", "%ca_h3i_" + pfx, ca_t3k, ca_t3kl, ca_t3i);
    out << "                    %ca_k2_" << pfx << " = spirv.Load \"Function\" %v_rk2 : i32\n"
        << "                    %ca_i2_" << pfx << " = spirv.Load \"Function\" %v_ri2 : i32\n";
    emit_better32("ca2_" + pfx, "%ca_k2_" + pfx, "%ca_i2_" + pfx, ca_t3k, ca_t3i, "%ca_b2_" + pfx);
    out << "                    %ca_h2k_" << pfx << " = spirv.Select %ca_b2_" << pfx << ", %ca_k2_" << pfx << ", " << ca_t3k << " : i1, i32\n"
        << "                    %ca_h2i_" << pfx << " = spirv.Select %ca_b2_" << pfx << ", %ca_i2_" << pfx << ", " << ca_t3i << " : i1, i32\n"
        << "                    %ca_l3k_" << pfx << " = spirv.Select %ca_b2_" << pfx << ", " << ca_t3k << ", %ca_k2_" << pfx << " : i1, i32\n"
        << "                    %ca_l3i_" << pfx << " = spirv.Select %ca_b2_" << pfx << ", " << ca_t3i << ", %ca_i2_" << pfx << " : i1, i32\n";
    std::string ca_f3k, ca_f3kl, ca_f3i, ca_n2k, ca_n2kl, ca_n2i;
    emit_w32_merge("ca3f_" + pfx, false, "%true_b", "%ca_l3k_" + pfx, "%c0", "%ca_l3i_" + pfx, ca_f3k, ca_f3kl, ca_f3i);
    emit_w32_merge("ca2r_" + pfx, false, "%false_b", "%ca_h2k_" + pfx, "%c0", "%ca_h2i_" + pfx, ca_n2k, ca_n2kl, ca_n2i);
    out << "                    spirv.Store \"Function\" %v_rk3, " << ca_f3k << " : i32\n"
        << "                    spirv.Store \"Function\" %v_ri3, " << ca_f3i << " : i32\n"
        << "                    spirv.Store \"Function\" %v_bk, " << ca_n2k << " : i32\n"
        << "                    spirv.Store \"Function\" %v_bi, " << ca_n2i << " : i32\n"
        << "                    spirv.Branch ^cmAe_" << pfx << "\n"
        << "                  ^cmAe_" << pfx << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        // Stage B (33 <= K <= 128): bubble candidate through rk1 (saving worse to rk2 if K > 64)
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %st_k_gt32, ^cmB_" << pfx << ", ^cmBe_" << pfx << "\n"
        << "                  ^cmB_" << pfx << ":\n"
        << "                    %cb_ck_" << pfx << " = spirv.Load \"Function\" %v_bk : i32\n"
        << "                    %cb_ci_" << pfx << " = spirv.Load \"Function\" %v_bi : i32\n"
        << "                    %cb_k1_" << pfx << " = spirv.Load \"Function\" %v_rk1 : i32\n"
        << "                    %cb_i1_" << pfx << " = spirv.Load \"Function\" %v_ri1 : i32\n";
    emit_better32("cb1_" + pfx, "%cb_k1_" + pfx, "%cb_i1_" + pfx, "%cb_ck_" + pfx, "%cb_ci_" + pfx, "%cb_b1_" + pfx);
    out << "                    %cb_h1k_" << pfx << " = spirv.Select %cb_b1_" << pfx << ", %cb_k1_" << pfx << ", %cb_ck_" << pfx << " : i1, i32\n"
        << "                    %cb_h1i_" << pfx << " = spirv.Select %cb_b1_" << pfx << ", %cb_i1_" << pfx << ", %cb_ci_" << pfx << " : i1, i32\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %st_k_gt64, ^cmB2_" << pfx << ", ^cmB2e_" << pfx << "\n"
        << "                    ^cmB2_" << pfx << ":\n"
        << "                      %cb_l2k_" << pfx << " = spirv.Select %cb_b1_" << pfx << ", %cb_ck_" << pfx << ", %cb_k1_" << pfx << " : i1, i32\n"
        << "                      %cb_l2i_" << pfx << " = spirv.Select %cb_b1_" << pfx << ", %cb_ci_" << pfx << ", %cb_i1_" << pfx << " : i1, i32\n";
    std::string cb_f2k, cb_f2kl, cb_f2i;
    emit_w32_merge("cb2f_" + pfx, false, "%true_b", "%cb_l2k_" + pfx, "%c0", "%cb_l2i_" + pfx, cb_f2k, cb_f2kl, cb_f2i);
    out << "                      spirv.Store \"Function\" %v_rk2, " << cb_f2k << " : i32\n"
        << "                      spirv.Store \"Function\" %v_ri2, " << cb_f2i << " : i32\n"
        << "                      spirv.Branch ^cmB2e_" << pfx << "\n"
        << "                    ^cmB2e_" << pfx << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n";
    std::string cb_n1k, cb_n1kl, cb_n1i;
    emit_w32_merge("cb1r_" + pfx, false, "%false_b", "%cb_h1k_" + pfx, "%c0", "%cb_h1i_" + pfx, cb_n1k, cb_n1kl, cb_n1i);
    out << "                    spirv.Store \"Function\" %v_bk, " << cb_n1k << " : i32\n"
        << "                    spirv.Store \"Function\" %v_bi, " << cb_n1i << " : i32\n"
        << "                    spirv.Branch ^cmBe_" << pfx << "\n"
        << "                  ^cmBe_" << pfx << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        // Stage C (ALL K <= 128): merge with rk0, finalize rk0 (and rk1 if K > 32)!
        << "                  %cc_ck_" << pfx << " = spirv.Load \"Function\" %v_bk : i32\n"
        << "                  %cc_ci_" << pfx << " = spirv.Load \"Function\" %v_bi : i32\n"
        << "                  %cc_k0_" << pfx << " = spirv.Load \"Function\" %v_rk0 : i32\n"
        << "                  %cc_i0_" << pfx << " = spirv.Load \"Function\" %v_ri0 : i32\n";
    emit_better32("cc0_" + pfx, "%cc_k0_" + pfx, "%cc_i0_" + pfx, "%cc_ck_" + pfx, "%cc_ci_" + pfx, "%cc_b0_" + pfx);
    out << "                  %cc_h0k_" << pfx << " = spirv.Select %cc_b0_" << pfx << ", %cc_k0_" << pfx << ", %cc_ck_" << pfx << " : i1, i32\n"
        << "                  %cc_h0i_" << pfx << " = spirv.Select %cc_b0_" << pfx << ", %cc_i0_" << pfx << ", %cc_ci_" << pfx << " : i1, i32\n";
    std::string cc_f0k, cc_f0kl, cc_f0i;
    emit_w32_merge("cc0f_" + pfx, false, "%true_b", "%cc_h0k_" + pfx, "%c0", "%cc_h0i_" + pfx, cc_f0k, cc_f0kl, cc_f0i);
    out << "                  spirv.Store \"Function\" %v_rk0, " << cc_f0k << " : i32\n"
        << "                  spirv.Store \"Function\" %v_ri0, " << cc_f0i << " : i32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %st_k_gt32, ^cmC1_" << pfx << ", ^cmC1e_" << pfx << "\n"
        << "                  ^cmC1_" << pfx << ":\n"
        << "                    %cc_l1k_" << pfx << " = spirv.Select %cc_b0_" << pfx << ", %cc_ck_" << pfx << ", %cc_k0_" << pfx << " : i1, i32\n"
        << "                    %cc_l1i_" << pfx << " = spirv.Select %cc_b0_" << pfx << ", %cc_ci_" << pfx << ", %cc_i0_" << pfx << " : i1, i32\n";
    std::string cc_f1k, cc_f1kl, cc_f1i;
    emit_w32_merge("cc1f_" + pfx, false, "%true_b", "%cc_l1k_" + pfx, "%c0", "%cc_l1i_" + pfx, cc_f1k, cc_f1kl, cc_f1i);
    out << "                    spirv.Store \"Function\" %v_rk1, " << cc_f1k << " : i32\n"
        << "                    spirv.Store \"Function\" %v_ri1, " << cc_f1i << " : i32\n"
        << "                    spirv.Branch ^cmC1e_" << pfx << "\n"
        << "                  ^cmC1e_" << pfx << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n";
  };

  // Write out a single warp's sorted (v_ri0..v_ri3) to dst (sbase, dbase).
  auto emit_warp_writeout = [&](const std::string& pfx, const std::string& sbase_ssa,
                                const std::string& dbase_ssa) {
    auto emit_wo_chunk = [&](const std::string& cp, const char* ri_var, const char* base_c) {
      out << "                  %wo_r_" << cp << " = spirv.IAdd %lane, " << base_c << " : i32\n"
          << "                  %wo_lt_" << cp << " = spirv.ULessThan %wo_r_" << cp << ", %K : i32\n"
          << "                  %wo_eq_" << cp << " = spirv.IEqual %wo_r_" << cp << ", %st_km1 : i32\n"
          << "                  %wo_sel_" << cp << " = spirv.Select %kth_only, %wo_eq_" << cp << ", %wo_lt_" << cp << " : i1, i1\n"
          << "                  %wo_ix_" << cp << " = spirv.Load \"Function\" " << ri_var << " : i32\n"
          << "                  %wo_ok_" << cp << " = spirv.INotEqual %wo_ix_" << cp << ", %c_m1 : i32\n"
          << "                  %wo_go_" << cp << " = spirv.LogicalAnd %wo_sel_" << cp << ", %wo_ok_" << cp << " : i1\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %wo_go_" << cp << ", ^wo_s_" << cp << ", ^wo_e_" << cp << "\n"
          << "                  ^wo_s_" << cp << ":\n"
          << "                    %wo_si_" << cp << " = spirv.IMul %wo_ix_" << cp << ", %inner : i32\n"
          << "                    %wo_so_" << cp << " = spirv.IAdd " << sbase_ssa << ", %wo_si_" << cp << " : i32\n"
          << "                    %wo_d0_" << cp << " = spirv.IMul %wo_r_" << cp << ", %inner : i32\n"
          << "                    %wo_di_" << cp << " = spirv.Select %kth_only, %c0, %wo_d0_" << cp << " : i1, i32\n"
          << "                    %wo_do_" << cp << " = spirv.IAdd " << dbase_ssa << ", %wo_di_" << cp << " : i32\n";
      emit_copy_out("wo_" + cp, "%wo_so_" + cp, "%wo_do_" + cp, "%wo_ix_" + cp);
      out << "                    spirv.Branch ^wo_e_" << cp << "\n"
          << "                  ^wo_e_" << cp << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n";
    };
    emit_wo_chunk(pfx + "_0", "%v_ri0", "%c0");
    out << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %st_k_gt32, ^woc1_" << pfx << ", ^woc1e_" << pfx << "\n"
        << "                  ^woc1_" << pfx << ":\n";
    emit_wo_chunk(pfx + "_1", "%v_ri1", "%c32");
    out << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %st_k_gt64, ^woc2_" << pfx << ", ^woc2e_" << pfx << "\n"
        << "                    ^woc2_" << pfx << ":\n";
    emit_wo_chunk(pfx + "_2", "%v_ri2", "%c64");
    emit_wo_chunk(pfx + "_3", "%v_ri3", "%c96");
    out << "                      spirv.Branch ^woc2e_" << pfx << "\n"
        << "                    ^woc2e_" << pfx << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^woc1e_" << pfx << "\n"
        << "                  ^woc1e_" << pfx << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n";
  };

  out << "        %st_wg_ok = spirv.ULessThan %w4, %total_rows : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %st_wg_ok, ^st_go, ^st_end\n"
      << "        ^st_go:\n"
      << "          %st_rem = spirv.ISub %total_rows, %w4 : i32\n"
      << "          %st_lt4 = spirv.ULessThan %st_rem, %c4 : i32\n"
      << "          %st_wcnt = spirv.Select %st_lt4, %st_rem, %c4 : i1, i32\n"
      << "          %st_coop4 = spirv.IEqual %st_wcnt, %c1 : i32\n"
      << "          %st_sglt = spirv.ULessThan %sg_id, %st_wcnt : i32\n"
      << "          %st_myok = spirv.Select %st_coop4, %true_b, %st_sglt : i1, i1\n"
      << "          %st_rw_pw = spirv.IAdd %w4, %sg_id : i32\n"
      << "          %st_myrow = spirv.Select %st_coop4, %w4, %st_rw_pw : i1, i32\n"
      << "          %st_sl0 = spirv.ShiftRightLogical %N, %c5 : i32, i32\n"
      << "          %st_slice = spirv.ShiftLeftLogical %st_sl0, %c3 : i32, i32\n"
      << "          %st_c4b = spirv.IMul %sg_id, %st_slice : i32\n"
      << "          %st_c4e0 = spirv.IAdd %st_c4b, %st_slice : i32\n"
      << "          %st_sg3 = spirv.IEqual %sg_id, %c3 : i32\n"
      << "          %st_c4e = spirv.Select %st_sg3, %N, %st_c4e0 : i1, i32\n"
      << "          %st_beg = spirv.Select %st_coop4, %st_c4b, %c0 : i1, i32\n"
      << "          %st_end_i = spirv.Select %st_coop4, %st_c4e, %N : i1, i32\n"
      << "          %st_bank = spirv.ShiftLeftLogical %sg_id, %c8 : i32, i32\n"
      << "          %st_k_eq1 = spirv.IEqual %K, %c1 : i32\n"
      << "          %st_k_gt32 = spirv.UGreaterThan %K, %c32 : i32\n"
      << "          %st_k_gt64 = spirv.UGreaterThan %K, %c64 : i32\n"
      << "          %st_M0 = spirv.Select %st_k_gt32, %c64, %c32 : i1, i32\n"
      << "          %st_M = spirv.Select %st_k_gt64, %c128, %st_M0 : i1, i32\n"
      << "          %st_km1 = spirv.ISub %K, %c1 : i32\n"
      << "          %st_th_c = spirv.ShiftRightLogical %st_km1, %c5 : i32, i32\n"
      << "          %st_th_ln = spirv.BitwiseAnd %st_km1, %c31 : i32\n"
      << "          %st_in_eq1 = spirv.IEqual %inner, %c1 : i32\n"
      << "          %st_flim = spirv.Select %dt_32b, %c64, %c1 : i1, i32\n"
      << "          %st_ln_s2 = spirv.ShiftLeftLogical %lane, %c2 : i32, i32\n"
      << "          %st_ln_s3 = spirv.ShiftLeftLogical %lane, %c3 : i32, i32\n"
      << "          %st_out = spirv.UDiv %st_myrow, %inner_safe : i32\n"
      << "          %st_in = spirv.UMod %st_myrow, %inner_safe : i32\n"
      << "          %st_sb0 = spirv.IMul %st_out, %src_os : i32\n"
      << "          %st_sbase = spirv.IAdd %st_sb0, %st_in : i32\n"
      << "          %st_db0 = spirv.IMul %st_out, %dst_os0 : i32\n"
      << "          %st_dbase = spirv.IAdd %st_db0, %st_in : i32\n"
      // Per-warp independent execution (ZERO ControlBarriers inside!)
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %st_myok, ^st_wgo, ^st_wend\n"
      << "          ^st_wgo:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %st_k_eq1, ^st_k1, ^st_kn\n"
      // =======================================================================
      // Path A: K == 1 (1-op float early filter + ballot skip, 0 barriers!)
      // =======================================================================
      << "            ^st_k1:\n"
      << "              spirv.Store \"Function\" %v_bk, %k_sent : i32\n"
      << "              spirv.Store \"Function\" %v_bi, %c_m1 : i32\n"
      << "              spirv.Store \"Function\" %v_thok, %false_b : i1\n"
      << "              %k1_ifi = spirv.Select %largest, %c_ninf, %c_inf : i1, i32\n"
      << "              %k1_iff = spirv.Bitcast %k1_ifi : i32 to f32\n"
      << "              spirv.Store \"Function\" %v_thf, %k1_iff : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %st_in_eq1, ^sk1_c, ^sk1_sc\n"
      << "              ^sk1_c:\n"
      << "                %sk1_sb = spirv.IAdd %st_sbase, %st_beg : i32\n"
      << "                %sk1_mis = spirv.BitwiseAnd %sk1_sb, %c7 : i32\n"
      << "                %sk1_p0 = spirv.ISub %c8, %sk1_mis : i32\n"
      << "                %sk1_pre = spirv.BitwiseAnd %sk1_p0, %c7 : i32\n"
      << "                %sk1_inpre = spirv.ULessThan %lane, %sk1_pre : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %sk1_inpre, ^sk1_pl, ^sk1_ple\n"
      << "                ^sk1_pl:\n"
      << "                  %sk1_pj = spirv.IAdd %st_beg, %lane : i32\n"
      << "                  %sk1_pso = spirv.IAdd %st_sbase, %sk1_pj : i32\n";
  emit_load_key("sk1p", "%b2_f32", "%b2_i16", "%b2_i32", "%sk1_pso", "%sk1_pk", "%sk1_pkl");
  out << "                  spirv.Store \"Function\" %v_bk, %sk1_pk : i32\n"
      << "                  spirv.Store \"Function\" %v_bi, %sk1_pj : i32\n";
  emit_decode_thresh("k1p", "%sk1_pk");
  out << "                  spirv.Branch ^sk1_ple\n"
      << "                ^sk1_ple:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %sk1_cur0 = spirv.IAdd %st_beg, %sk1_pre : i32\n"
      << "                %sk1_len = spirv.ISub %st_end_i, %sk1_cur0 : i32\n"
      << "                %sk1_stp = spirv.Select %dt_32b, %c128, %c256 : i1, i32\n"
      << "                %sk1_msk = spirv.ISub %sk1_stp, %c1 : i32\n"
      << "                %sk1_tl = spirv.BitwiseAnd %sk1_len, %sk1_msk : i32\n"
      << "                %sk1_vend = spirv.ISub %st_end_i, %sk1_tl : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_f32, ^sk1_f32, ^sk1_nf32\n"
      << "                ^sk1_f32:\n"
      << "                  %sk1_j0f = spirv.IAdd %sk1_cur0, %st_ln_s2 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %sk1_j0f : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^sk1f_h\n"
      << "                  ^sk1f_h:\n"
      << "                    %sk1f_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                    %sk1f_lt = spirv.ULessThan %sk1f_j, %sk1_vend : i32\n"
      << "                    spirv.BranchConditional %sk1f_lt, ^sk1f_b, ^sk1f_e\n"
      << "                  ^sk1f_b:\n"
      << "                    %sk1f_so = spirv.IAdd %st_sbase, %sk1f_j : i32\n"
      << "                    %sk1f_vi = spirv.ShiftRightLogical %sk1f_so, %c2 : i32, i32\n"
      << "                    %sk1f_vp = spirv.AccessChain %b2_v4f[%c0, %sk1f_vi] : " << sbV4F
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                    %sk1f_v = spirv.Load \"StorageBuffer\" %sk1f_vp : vector<4xf32>\n"
      << "                    %sk1f_tf = spirv.Load \"Function\" %v_thf : f32\n"
      << "                    %sk1f_ok = spirv.Load \"Function\" %v_thok : i1\n"
      << "                    %sk1f_nok = spirv.LogicalNot %sk1f_ok : i1\n";
  for (int e = 0; e < 4; ++e) {
    const std::string es = std::to_string(e);
    out << "                    %sk1f_e" << es << " = spirv.CompositeExtract %sk1f_v[" << es << " : i32] : vector<4xf32>\n";
    emit_flt_fast("k1f" + es, "%sk1f_e" + es, "%sk1f_tf", "%sk1f_p" + es);
  }
  out << "                    %sk1f_o01 = spirv.LogicalOr %sk1f_p0, %sk1f_p1 : i1\n"
      << "                    %sk1f_o23 = spirv.LogicalOr %sk1f_p2, %sk1f_p3 : i1\n"
      << "                    %sk1f_oa0 = spirv.LogicalOr %sk1f_o01, %sk1f_o23 : i1\n"
      << "                    %sk1f_hit = spirv.LogicalOr %sk1f_oa0, %sk1f_nok : i1\n"
      << "                    %sk1f_bv = spirv.GroupNonUniformBallot <Subgroup> %sk1f_hit : vector<4xi32>\n"
      << "                    %sk1f_bm = spirv.CompositeExtract %sk1f_bv[0 : i32] : vector<4xi32>\n"
      << "                    %sk1f_wnz = spirv.INotEqual %sk1f_bm, %c0 : i32\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %sk1f_wnz, ^sk1f_u, ^sk1f_ue\n"
      << "                    ^sk1f_u:\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %sk1f_hit, ^sk1f_ul, ^sk1f_ule\n"
      << "                      ^sk1f_ul:\n";
  for (int e = 0; e < 4; ++e) {
    const std::string es = std::to_string(e);
    out << "                        %sk1f_u" << es << " = spirv.Bitcast %sk1f_e" << es << " : f32 to i32\n";
    emit_f32_u32_to_key(out, "sk1f" + es, "%sk1f_u" + es, "%sk1f_k" + es);
    if (e == 0) {
      emit_update_best_k1("f0", "%sk1f_k0", "%sk1f_j");
    } else {
      out << "                        %sk1f_i" << es << " = spirv.IAdd %sk1f_j, %c" << es << " : i32\n";
      emit_update_best_k1("f" + es, "%sk1f_k" + es, "%sk1f_i" + es);
    }
  }
  out << "                        %sk1f_nbk = spirv.Load \"Function\" %v_bk : i32\n";
  emit_decode_thresh("k1fu", "%sk1f_nbk");
  out << "                        spirv.Branch ^sk1f_ule\n"
      << "                      ^sk1f_ule:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^sk1f_ue\n"
      << "                    ^sk1f_ue:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^sk1f_c\n"
      << "                  ^sk1f_c:\n"
      << "                    %sk1f_jn = spirv.IAdd %sk1f_j, %c128 : i32\n"
      << "                    spirv.Store \"Function\" %v_j, %sk1f_jn : i32\n"
      << "                    spirv.Branch ^sk1f_h\n"
      << "                  ^sk1f_e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^sk1_vd\n"
      << "                ^sk1_nf32:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %dt_i32, ^sk1_i32, ^sk1_16\n"
      << "                  ^sk1_i32:\n"
      << "                    %sk1_j0i = spirv.IAdd %sk1_cur0, %st_ln_s2 : i32\n"
      << "                    spirv.Store \"Function\" %v_j, %sk1_j0i : i32\n"
      << "                    spirv.mlir.loop {\n"
      << "                      spirv.Branch ^sk1i_h\n"
      << "                    ^sk1i_h:\n"
      << "                      %sk1i_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                      %sk1i_lt = spirv.ULessThan %sk1i_j, %sk1_vend : i32\n"
      << "                      spirv.BranchConditional %sk1i_lt, ^sk1i_b, ^sk1i_e\n"
      << "                    ^sk1i_b:\n"
      << "                      %sk1i_so = spirv.IAdd %st_sbase, %sk1i_j : i32\n"
      << "                      %sk1i_vi = spirv.ShiftRightLogical %sk1i_so, %c2 : i32, i32\n"
      << "                      %sk1i_vp = spirv.AccessChain %b2_v4i[%c0, %sk1i_vi] : " << sbV4I
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                      %sk1i_v = spirv.Load \"StorageBuffer\" %sk1i_vp : vector<4xi32>\n";
  for (int e = 0; e < 4; ++e) {
    const std::string es = std::to_string(e);
    out << "                      %sk1i_e" << es << " = spirv.CompositeExtract %sk1i_v[" << es << " : i32] : vector<4xi32>\n"
        << "                      %sk1i_k" << es << " = spirv.BitwiseXor %sk1i_e" << es << ", %c_sign : i32\n";
    if (e == 0) {
      emit_update_best_k1("i0", "%sk1i_k0", "%sk1i_j");
    } else {
      out << "                      %sk1i_i" << es << " = spirv.IAdd %sk1i_j, %c" << es << " : i32\n";
      emit_update_best_k1("i" + es, "%sk1i_k" + es, "%sk1i_i" + es);
    }
  }
  out << "                      spirv.Branch ^sk1i_c\n"
      << "                    ^sk1i_c:\n"
      << "                      %sk1i_jn = spirv.IAdd %sk1i_j, %c128 : i32\n"
      << "                      spirv.Store \"Function\" %v_j, %sk1i_jn : i32\n"
      << "                      spirv.Branch ^sk1i_h\n"
      << "                    ^sk1i_e:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^sk1_nfd\n"
      << "                  ^sk1_16:\n"
      << "                    %sk1_j0h = spirv.IAdd %sk1_cur0, %st_ln_s3 : i32\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %dt_bf, ^sk1_bf, ^sk1_f16\n";
  for (int dt16 = 0; dt16 < 2; ++dt16) {
    const std::string tag = (dt16 == 0) ? "k1b" : "k1h";
    out << "                    ^sk1_" << (dt16 == 0 ? "bf" : "f16") << ":\n"
        << "                      spirv.Store \"Function\" %v_j, %sk1_j0h : i32\n"
        << "                      spirv.mlir.loop {\n"
        << "                        spirv.Branch ^" << tag << "_h\n"
        << "                      ^" << tag << "_h:\n"
        << "                        %j_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                        %lt_" << tag << " = spirv.ULessThan %j_" << tag << ", %sk1_vend : i32\n"
        << "                        spirv.BranchConditional %lt_" << tag << ", ^" << tag << "_b, ^" << tag << "_e\n"
        << "                      ^" << tag << "_b:\n"
        << "                        %so_" << tag << " = spirv.IAdd %st_sbase, %j_" << tag << " : i32\n"
        << "                        %vi_" << tag << " = spirv.ShiftRightLogical %so_" << tag << ", %c3 : i32, i32\n"
        << "                        %vp_" << tag << " = spirv.AccessChain %b2_v4i[%c0, %vi_" << tag << "] : " << sbV4I
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                        %vv_" << tag << " = spirv.Load \"StorageBuffer\" %vp_" << tag << " : vector<4xi32>\n"
        << "                        %tf_" << tag << " = spirv.Load \"Function\" %v_thf : f32\n"
        << "                        %ok_" << tag << " = spirv.Load \"Function\" %v_thok : i1\n"
        << "                        %nok_" << tag << " = spirv.LogicalNot %ok_" << tag << " : i1\n";
    for (int w = 0; w < 4; ++w) {
      const std::string ws = std::to_string(w);
      out << "                        %w_" << tag << ws << " = spirv.CompositeExtract %vv_" << tag << "[" << ws << " : i32] : vector<4xi32>\n";
      if (dt16 == 0) {
        out << "                        %u0_" << tag << ws << " = spirv.ShiftLeftLogical %w_" << tag << ws << ", %c16 : i32, i32\n"
            << "                        %u1_" << tag << ws << " = spirv.BitwiseAnd %w_" << tag << ws << ", %c_hi16 : i32\n"
            << "                        %f0_" << tag << ws << " = spirv.Bitcast %u0_" << tag << ws << " : i32 to f32\n"
            << "                        %f1_" << tag << ws << " = spirv.Bitcast %u1_" << tag << ws << " : i32 to f32\n";
      } else {
        out << "                        %h2_" << tag << ws << " = spirv.Bitcast %w_" << tag << ws << " : i32 to vector<2xf16>\n"
            << "                        %f2_" << tag << ws << " = spirv.FConvert %h2_" << tag << ws << " : vector<2xf16> to vector<2xf32>\n"
            << "                        %f0_" << tag << ws << " = spirv.CompositeExtract %f2_" << tag << ws << "[0 : i32] : vector<2xf32>\n"
            << "                        %f1_" << tag << ws << " = spirv.CompositeExtract %f2_" << tag << ws << "[1 : i32] : vector<2xf32>\n";
      }
      emit_flt_fast(tag + "0" + ws, "%f0_" + tag + ws, "%tf_" + tag, "%p0_" + tag + ws);
      emit_flt_fast(tag + "1" + ws, "%f1_" + tag + ws, "%tf_" + tag, "%p1_" + tag + ws);
      out << "                        %pw_" << tag << ws << " = spirv.LogicalOr %p0_" << tag << ws << ", %p1_" << tag << ws << " : i1\n";
    }
    out << "                        %o01_" << tag << " = spirv.LogicalOr %pw_" << tag << "0, %pw_" << tag << "1 : i1\n"
        << "                        %o23_" << tag << " = spirv.LogicalOr %pw_" << tag << "2, %pw_" << tag << "3 : i1\n"
        << "                        %oa0_" << tag << " = spirv.LogicalOr %o01_" << tag << ", %o23_" << tag << " : i1\n"
        << "                        %hit_" << tag << " = spirv.LogicalOr %oa0_" << tag << ", %nok_" << tag << " : i1\n"
        << "                        %bv_" << tag << " = spirv.GroupNonUniformBallot <Subgroup> %hit_" << tag << " : vector<4xi32>\n"
        << "                        %bm_" << tag << " = spirv.CompositeExtract %bv_" << tag << "[0 : i32] : vector<4xi32>\n"
        << "                        %wnz_" << tag << " = spirv.INotEqual %bm_" << tag << ", %c0 : i32\n"
        << "                        spirv.mlir.selection {\n"
        << "                          spirv.BranchConditional %wnz_" << tag << ", ^" << tag << "_u, ^" << tag << "_ue\n"
        << "                        ^" << tag << "_u:\n"
        << "                          spirv.mlir.selection {\n"
        << "                            spirv.BranchConditional %hit_" << tag << ", ^" << tag << "_ul, ^" << tag << "_ule\n"
        << "                          ^" << tag << "_ul:\n";
    for (int w = 0; w < 4; ++w) {
      const std::string ws = std::to_string(w);
      const int e0 = 2 * w, e1 = 2 * w + 1;
      std::string u0_ssa = (dt16 == 0) ? ("%u0_" + tag + ws) : ("%bu0_" + tag + ws);
      std::string u1_ssa = (dt16 == 0) ? ("%u1_" + tag + ws) : ("%bu1_" + tag + ws);
      if (dt16 == 1) {
        out << "                            " << u0_ssa << " = spirv.Bitcast %f0_" << tag << ws << " : f32 to i32\n"
            << "                            " << u1_ssa << " = spirv.Bitcast %f1_" << tag << ws << " : f32 to i32\n";
      }
      emit_f32_u32_to_key(out, tag + "l" + ws, u0_ssa, "%kl_" + tag + ws);
      emit_f32_u32_to_key(out, tag + "h" + ws, u1_ssa, "%kh_" + tag + ws);
      if (e0 == 0) {
        emit_update_best_k1(tag + "0", "%kl_" + tag + "0", "%j_" + tag);
      } else {
        out << "                            %il_" << tag << ws << " = spirv.IAdd %j_" << tag << ", %c" << e0 << " : i32\n";
        emit_update_best_k1(tag + "l" + ws, "%kl_" + tag + ws, "%il_" + tag + ws);
      }
      out << "                            %ih_" << tag << ws << " = spirv.IAdd %j_" << tag << ", %c" << e1 << " : i32\n";
      emit_update_best_k1(tag + "h" + ws, "%kh_" + tag + ws, "%ih_" + tag + ws);
    }
    out << "                            %nbk_" << tag << " = spirv.Load \"Function\" %v_bk : i32\n";
    emit_decode_thresh(tag + "u", "%nbk_" + tag);
    out << "                            spirv.Branch ^" << tag << "_ule\n"
        << "                          ^" << tag << "_ule:\n"
        << "                            spirv.mlir.merge\n"
        << "                          }\n"
        << "                          spirv.Branch ^" << tag << "_ue\n"
        << "                        ^" << tag << "_ue:\n"
        << "                          spirv.mlir.merge\n"
        << "                        }\n"
        << "                        spirv.Branch ^" << tag << "_c\n"
        << "                      ^" << tag << "_c:\n"
        << "                        %jn_" << tag << " = spirv.IAdd %j_" << tag << ", %c256 : i32\n"
        << "                        spirv.Store \"Function\" %v_j, %jn_" << tag << " : i32\n"
        << "                        spirv.Branch ^" << tag << "_h\n"
        << "                      ^" << tag << "_e:\n"
        << "                        spirv.mlir.merge\n"
        << "                      }\n"
        << "                      spirv.Branch ^sk1_16d\n";
  }
  out << "                    ^sk1_16d:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^sk1_nfd\n"
      << "                  ^sk1_nfd:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^sk1_vd\n"
      << "                ^sk1_vd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      // Tail [sk1_vend .. st_end_i)
      << "                %sk1_tj0 = spirv.IAdd %sk1_vend, %lane : i32\n"
      << "                spirv.Store \"Function\" %v_j, %sk1_tj0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^sk1t_h\n"
      << "                ^sk1t_h:\n"
      << "                  %sk1t_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %sk1t_lt = spirv.ULessThan %sk1t_j, %st_end_i : i32\n"
      << "                  spirv.BranchConditional %sk1t_lt, ^sk1t_b, ^sk1t_e\n"
      << "                ^sk1t_b:\n"
      << "                  %sk1t_so = spirv.IAdd %st_sbase, %sk1t_j : i32\n";
  emit_load_key("sk1t", "%b2_f32", "%b2_i16", "%b2_i32", "%sk1t_so", "%sk1t_k", "%sk1t_kl");
  emit_update_best_k1("t", "%sk1t_k", "%sk1t_j");
  out << "                  spirv.Branch ^sk1t_c\n"
      << "                ^sk1t_c:\n"
      << "                  %sk1t_jn = spirv.IAdd %sk1t_j, %c32 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %sk1t_jn : i32\n"
      << "                  spirv.Branch ^sk1t_h\n"
      << "                ^sk1t_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^sk1_sd\n"
      << "              ^sk1_sc:\n"
      << "                %sk1s_j0 = spirv.IAdd %st_beg, %lane : i32\n"
      << "                spirv.Store \"Function\" %v_j, %sk1s_j0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^sk1s_h\n"
      << "                ^sk1s_h:\n"
      << "                  %sk1s_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %sk1s_lt = spirv.ULessThan %sk1s_j, %st_end_i : i32\n"
      << "                  spirv.BranchConditional %sk1s_lt, ^sk1s_b, ^sk1s_e\n"
      << "                ^sk1s_b:\n"
      << "                  %sk1s_ji = spirv.IMul %sk1s_j, %inner : i32\n"
      << "                  %sk1s_so = spirv.IAdd %st_sbase, %sk1s_ji : i32\n";
  emit_load_key("sk1s", "%b2_f32", "%b2_i16", "%b2_i32", "%sk1s_so", "%sk1s_k", "%sk1s_kl");
  emit_update_best_k1("s", "%sk1s_k", "%sk1s_j");
  out << "                  spirv.Branch ^sk1s_c\n"
      << "                ^sk1s_c:\n"
      << "                  %sk1s_jn = spirv.IAdd %sk1s_j, %c32 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %sk1s_jn : i32\n"
      << "                  spirv.Branch ^sk1s_h\n"
      << "                ^sk1s_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^sk1_sd\n"
      << "              ^sk1_sd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Wave32 reduction -> (k1r_k5, k1r_i5)
      << "              %k1r_k0 = spirv.Load \"Function\" %v_bk : i32\n"
      << "              %k1r_i0 = spirv.Load \"Function\" %v_bi : i32\n";
  const char* const rm5[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  for (int rs = 0; rs < 5; ++rs) {
    const std::string c = std::to_string(rs), n = std::to_string(rs + 1);
    out << "              %k1r_pk" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %k1r_k" << c << ", " << rm5[rs] << " : i32, i32\n"
        << "              %k1r_pi" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %k1r_i" << c << ", " << rm5[rs] << " : i32, i32\n";
    emit_better32("k1r" + c, "%k1r_pk" + c, "%k1r_pi" + c, "%k1r_k" + c, "%k1r_i" + c, "%k1r_w" + c);
    out << "              %k1r_k" << n << " = spirv.Select %k1r_w" << c << ", %k1r_pk" << c << ", %k1r_k" << c << " : i1, i32\n"
        << "              %k1r_i" << n << " = spirv.Select %k1r_w" << c << ", %k1r_pi" << c << ", %k1r_i" << c << " : i1, i32\n";
  }
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %lane0, ^k1_l0, ^k1_l0e\n"
      << "              ^k1_l0:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %st_coop4, ^k1_c4s, ^k1_dir\n"
      << "                ^k1_c4s:\n"
      << "                  %k1_pkp = spirv.AccessChain %sh_key[%sg_id] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                  %k1_pip = spirv.AccessChain %sh_idx[%sg_id] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                  spirv.Store \"Workgroup\" %k1_pkp, %k1r_k5 : i32\n"
      << "                  spirv.Store \"Workgroup\" %k1_pip, %k1r_i5 : i32\n"
      << "                  spirv.Branch ^k1_sd0\n"
      << "                ^k1_dir:\n"
      << "                  %k1_wsi = spirv.IMul %k1r_i5, %inner : i32\n"
      << "                  %k1_wso = spirv.IAdd %st_sbase, %k1_wsi : i32\n";
  emit_copy_out("sk1d", "%k1_wso", "%st_dbase", "%k1r_i5");
  out << "                  spirv.Branch ^k1_sd0\n"
      << "                ^k1_sd0:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^k1_l0e\n"
      << "              ^k1_l0e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^st_kd\n"
      // =======================================================================
      // Path B: 2 <= K <= 128 (Per-Warp Register TopK + 256-Slot Private Bank!)
      // =======================================================================
      << "            ^st_kn:\n"
      // Init [st_beg .. st_beg + 63] directly into registers (v_rk0, v_ri0), (v_rk1, v_ri1) (0 LDS, 0 barriers!)
      << "              %in_j0 = spirv.IAdd %st_beg, %lane : i32\n"
      << "              %in_ji0 = spirv.IMul %in_j0, %inner : i32\n"
      << "              %in_so0 = spirv.IAdd %st_sbase, %in_ji0 : i32\n";
  emit_load_key("ini0", "%b2_f32", "%b2_i16", "%b2_i32", "%in_so0", "%in_k0", "%in_kl0");
  out << "              %in_j1 = spirv.IAdd %in_j0, %c32 : i32\n"
      << "              %in_ji1 = spirv.IMul %in_j1, %inner : i32\n"
      << "              %in_so1 = spirv.IAdd %st_sbase, %in_ji1 : i32\n";
  emit_load_key("ini1", "%b2_f32", "%b2_i16", "%b2_i32", "%in_so1", "%in_k1", "%in_kl1");
  std::string in_s0k, in_s0kl, in_s0i, in_s1k, in_s1kl, in_s1i;
  emit_w32_sort("ins0", false, "%true_b", "%in_k0", "%c0", "%in_j0", in_s0k, in_s0kl, in_s0i);
  emit_w32_sort("ins1", false, "%false_b", "%in_k1", "%c0", "%in_j1", in_s1k, in_s1kl, in_s1i);
  emit_better32("inx", in_s0k, in_s0i, in_s1k, in_s1i, "%in_0b");
  out << "              %in_m0k = spirv.Select %in_0b, " << in_s0k << ", " << in_s1k << " : i1, i32\n"
      << "              %in_m0i = spirv.Select %in_0b, " << in_s0i << ", " << in_s1i << " : i1, i32\n"
      << "              %in_m1k = spirv.Select %in_0b, " << in_s1k << ", " << in_s0k << " : i1, i32\n"
      << "              %in_m1i = spirv.Select %in_0b, " << in_s1i << ", " << in_s0i << " : i1, i32\n";
  std::string in_r0k, in_r0kl, in_r0i, in_r1k, in_r1kl, in_r1i;
  emit_w32_merge("inm0", false, "%true_b", "%in_m0k", "%c0", "%in_m0i", in_r0k, in_r0kl, in_r0i);
  emit_w32_merge("inm1", false, "%true_b", "%in_m1k", "%c0", "%in_m1i", in_r1k, in_r1kl, in_r1i);
  out << "              spirv.Store \"Function\" %v_rk0, " << in_r0k << " : i32\n"
      << "              spirv.Store \"Function\" %v_ri0, " << in_r0i << " : i32\n"
      << "              spirv.Store \"Function\" %v_rk1, " << in_r1k << " : i32\n"
      << "              spirv.Store \"Function\" %v_ri1, " << in_r1i << " : i32\n"
      << "              spirv.Store \"Function\" %v_rk2, %k_sent : i32\n"
      << "              spirv.Store \"Function\" %v_ri2, %c_m1 : i32\n"
      << "              spirv.Store \"Function\" %v_rk3, %k_sent : i32\n"
      << "              spirv.Store \"Function\" %v_ri3, %c_m1 : i32\n"
      << "              %in_b64 = spirv.IAdd %st_beg, %c64 : i32\n"
      << "              spirv.Store \"Function\" %v_base, %in_b64 : i32\n"
      << "              spirv.Store \"Function\" %v_bcnt, %c0 : i32\n"
      // For K > 64: pre-seed bank[0..63] with [st_beg+64 .. st_beg+127] so iter 0 flushes -> full 128!
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %st_k_gt64, ^in_64, ^in_le64\n"
      << "              ^in_64:\n"
      << "                %in_j2 = spirv.IAdd %in_b64, %lane : i32\n"
      << "                %in_ji2 = spirv.IMul %in_j2, %inner : i32\n"
      << "                %in_so2 = spirv.IAdd %st_sbase, %in_ji2 : i32\n";
  emit_load_key("ini2", "%b2_f32", "%b2_i16", "%b2_i32", "%in_so2", "%in_k2", "%in_kl2");
  out << "                %in_j3 = spirv.IAdd %in_j2, %c32 : i32\n"
      << "                %in_ji3 = spirv.IMul %in_j3, %inner : i32\n"
      << "                %in_so3 = spirv.IAdd %st_sbase, %in_ji3 : i32\n";
  emit_load_key("ini3", "%b2_f32", "%b2_i16", "%b2_i32", "%in_so3", "%in_k3", "%in_kl3");
  out << "                %in_sl2 = spirv.IAdd %st_bank, %lane : i32\n"
      << "                %in_sl3 = spirv.IAdd %in_sl2, %c32 : i32\n"
      << "                %in_pk2 = spirv.AccessChain %sh_key[%in_sl2] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                %in_pi2 = spirv.AccessChain %sh_idx[%in_sl2] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                %in_pk3 = spirv.AccessChain %sh_key[%in_sl3] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                %in_pi3 = spirv.AccessChain %sh_idx[%in_sl3] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                spirv.Store \"Workgroup\" %in_pk2, %in_k2 : i32\n"
      << "                spirv.Store \"Workgroup\" %in_pi2, %in_j2 : i32\n"
      << "                spirv.Store \"Workgroup\" %in_pk3, %in_k3 : i32\n"
      << "                spirv.Store \"Workgroup\" %in_pi3, %in_j3 : i32\n"
      << "                %in_b128 = spirv.IAdd %st_beg, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_base, %in_b128 : i32\n"
      << "                spirv.Store \"Function\" %v_bcnt, %c64 : i32\n"
      << "                spirv.Branch ^in_d\n"
      << "              ^in_le64:\n"
      << "                %in_thsrc = spirv.Select %st_k_gt32, " << in_r1k << ", " << in_r0k << " : i1, i32\n"
      << "                %in_thv = spirv.GroupNonUniformShuffle <Subgroup> %in_thsrc, %st_th_ln : i32, i32\n";
  emit_decode_thresh("ini", "%in_thv");
  out << "                spirv.Branch ^in_d\n"
      << "              ^in_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Unified outer streaming loop: while (cur < st_end_i || bcnt > 0)
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^sl_h\n"
      << "              ^sl_h:\n"
      << "                %sl_cur = spirv.Load \"Function\" %v_base : i32\n"
      << "                %sl_bc = spirv.Load \"Function\" %v_bcnt : i32\n"
      << "                %sl_more = spirv.ULessThan %sl_cur, %st_end_i : i32\n"
      << "                %sl_hasb = spirv.INotEqual %sl_bc, %c0 : i32\n"
      << "                %sl_go = spirv.LogicalOr %sl_more, %sl_hasb : i1\n"
      << "                spirv.BranchConditional %sl_go, ^sl_b, ^sl_e\n"
      << "              ^sl_b:\n"
      << "                %sl_full = spirv.UGreaterThanEqual %sl_bc, %st_flim : i32\n"
      << "                %sl_done = spirv.LogicalNot %sl_more : i1\n"
      << "                %sl_fin = spirv.LogicalAnd %sl_done, %sl_hasb : i1\n"
      << "                %sl_dofl = spirv.LogicalOr %sl_full, %sl_fin : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %sl_dofl, ^sl_fl, ^sl_sc\n"
      // -----------------------------------------------------------------------
      // SINGLE shared flush_bank(): merge bank[0..bcnt-1] in 32-elem chunks into (rk0..rk3)
      // -----------------------------------------------------------------------
      << "                ^sl_fl:\n"
      << "                  spirv.Store \"Function\" %v_c, %c0 : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^fl_h\n"
      << "                  ^fl_h:\n"
      << "                    %fl_c = spirv.Load \"Function\" %v_c : i32\n"
      << "                    %fl_lt = spirv.ULessThan %fl_c, %sl_bc : i32\n"
      << "                    spirv.BranchConditional %fl_lt, ^fl_b, ^fl_e\n"
      << "                  ^fl_b:\n"
      << "                    %fl_idx = spirv.IAdd %fl_c, %lane : i32\n"
      << "                    %fl_in = spirv.ULessThan %fl_idx, %sl_bc : i32\n"
      << "                    %fl_sl = spirv.IAdd %st_bank, %fl_idx : i32\n"
      << "                    %fl_pk = spirv.AccessChain %sh_key[%fl_sl] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                    %fl_pi = spirv.AccessChain %sh_idx[%fl_sl] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                    %fl_rk = spirv.Load \"Workgroup\" %fl_pk : i32\n"
      << "                    %fl_ri = spirv.Load \"Workgroup\" %fl_pi : i32\n"
      << "                    %fl_k0 = spirv.Select %fl_in, %fl_rk, %k_sent : i1, i32\n"
      << "                    %fl_i0 = spirv.Select %fl_in, %fl_ri, %c_m1 : i1, i32\n";
  std::string fl_sk, fl_skl, fl_si;
  emit_w32_sort("fls", false, "%false_b", "%fl_k0", "%c0", "%fl_i0", fl_sk, fl_skl, fl_si);
  emit_cascade_merge_rev("fl", fl_sk, fl_si);
  out << "                    spirv.Branch ^fl_c\n"
      << "                  ^fl_c:\n"
      << "                    %fl_cn = spirv.IAdd %fl_c, %c32 : i32\n"
      << "                    spirv.Store \"Function\" %v_c, %fl_cn : i32\n"
      << "                    spirv.Branch ^fl_h\n"
      << "                  ^fl_e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Store \"Function\" %v_bcnt, %c0 : i32\n"
      << "                  %fl_r0 = spirv.Load \"Function\" %v_rk0 : i32\n"
      << "                  %fl_r1 = spirv.Load \"Function\" %v_rk1 : i32\n"
      << "                  %fl_r2 = spirv.Load \"Function\" %v_rk2 : i32\n"
      << "                  %fl_r3 = spirv.Load \"Function\" %v_rk3 : i32\n"
      << "                  %fl_tc1 = spirv.IEqual %st_th_c, %c1 : i32\n"
      << "                  %fl_tc2 = spirv.IEqual %st_th_c, %c2 : i32\n"
      << "                  %fl_tc3 = spirv.IEqual %st_th_c, %c3 : i32\n"
      << "                  %fl_ts0 = spirv.Select %fl_tc1, %fl_r1, %fl_r0 : i1, i32\n"
      << "                  %fl_ts1 = spirv.Select %fl_tc2, %fl_r2, %fl_ts0 : i1, i32\n"
      << "                  %fl_ts = spirv.Select %fl_tc3, %fl_r3, %fl_ts1 : i1, i32\n"
      << "                  %fl_thv = spirv.GroupNonUniformShuffle <Subgroup> %fl_ts, %st_th_ln : i32, i32\n";
  emit_decode_thresh("fl", "%fl_thv");
  out << "                  spirv.Branch ^sl_sd\n"
      // -----------------------------------------------------------------------
      // Fast Scan Dispatch: tight dtype-hoisted 16B vector loops (ZERO double-reads, ZERO barriers!)
      // -----------------------------------------------------------------------
      << "                ^sl_sc:\n"
      << "                  %sc_rem = spirv.ISub %st_end_i, %sl_cur : i32\n"
      << "                  %sc_saddr = spirv.IAdd %st_sbase, %sl_cur : i32\n"
      << "                  %sc_mis = spirv.BitwiseAnd %sc_saddr, %c7 : i32\n"
      << "                  %sc_al8 = spirv.IEqual %sc_mis, %c0 : i32\n"
      << "                  %sc_stp = spirv.Select %dt_32b, %c128, %c256 : i1, i32\n"
      << "                  %sc_ge = spirv.UGreaterThanEqual %sc_rem, %sc_stp : i32\n"
      << "                  %sc_v0 = spirv.LogicalAnd %st_in_eq1, %sc_al8 : i1\n"
      << "                  %sc_vec = spirv.LogicalAnd %sc_v0, %sc_ge : i1\n"
      << "                  %sc_thk = spirv.Load \"Function\" %v_thk : i32\n"
      << "                  %sc_thf = spirv.Load \"Function\" %v_thf : f32\n"
      << "                  %sc_thi = spirv.Load \"Function\" %v_thi : i32\n"
      << "                  %sc_thok = spirv.Load \"Function\" %v_thok : i1\n"
      << "                  %sc_nthok = spirv.LogicalNot %sc_thok : i1\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %sc_vec, ^sc_vgo, ^sc_sgo\n"
      << "                  ^sc_vgo:\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %dt_f32, ^sv_f32, ^sv_nf32\n"
      // --- f32 16B v4f inner loop (128 elems/warp/iter, runs until cur+128 > end || bcnt >= 64) ---
      << "                    ^sv_f32:\n"
      << "                      spirv.mlir.loop {\n"
      << "                        spirv.Branch ^svf_h\n"
      << "                      ^svf_h:\n"
      << "                        %svf_c = spirv.Load \"Function\" %v_base : i32\n"
      << "                        %svf_bc = spirv.Load \"Function\" %v_bcnt : i32\n"
      << "                        %svf_cn = spirv.IAdd %svf_c, %c128 : i32\n"
      << "                        %svf_okc = spirv.ULessThanEqual %svf_cn, %st_end_i : i32\n"
      << "                        %svf_okb = spirv.ULessThan %svf_bc, %c64 : i32\n"
      << "                        %svf_go = spirv.LogicalAnd %svf_okc, %svf_okb : i1\n"
      << "                        spirv.BranchConditional %svf_go, ^svf_b, ^svf_e\n"
      << "                      ^svf_b:\n"
      << "                        %svf_j0 = spirv.IAdd %svf_c, %st_ln_s2 : i32\n"
      << "                        %svf_so = spirv.IAdd %st_sbase, %svf_j0 : i32\n"
      << "                        %svf_vi = spirv.ShiftRightLogical %svf_so, %c2 : i32, i32\n"
      << "                        %svf_vp = spirv.AccessChain %b2_v4f[%c0, %svf_vi] : " << sbV4F
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                        %svf_v = spirv.Load \"StorageBuffer\" %svf_vp : vector<4xf32>\n";
  for (int e = 0; e < 4; ++e) {
    const std::string es = std::to_string(e);
    out << "                        %svf_e" << es << " = spirv.CompositeExtract %svf_v[" << es << " : i32] : vector<4xf32>\n";
    emit_flt_fast("svf" + es, "%svf_e" + es, "%sc_thf", "%svf_p" + es);
  }
  out << "                        %svf_o01 = spirv.LogicalOr %svf_p0, %svf_p1 : i1\n"
      << "                        %svf_o23 = spirv.LogicalOr %svf_p2, %svf_p3 : i1\n"
      << "                        %svf_oa0 = spirv.LogicalOr %svf_o01, %svf_o23 : i1\n"
      << "                        %svf_any = spirv.LogicalOr %svf_oa0, %sc_nthok : i1\n"
      << "                        %svf_bv = spirv.GroupNonUniformBallot <Subgroup> %svf_any : vector<4xi32>\n"
      << "                        %svf_bm = spirv.CompositeExtract %svf_bv[0 : i32] : vector<4xi32>\n"
      << "                        %svf_hit = spirv.INotEqual %svf_bm, %c0 : i32\n"
      << "                        spirv.mlir.selection {\n"
      << "                          spirv.BranchConditional %svf_hit, ^svf_ap, ^svf_ape\n"
      << "                        ^svf_ap:\n";
  for (int e = 0; e < 4; ++e) {
    const std::string es = std::to_string(e);
    out << "                          %svf_u" << es << " = spirv.Bitcast %svf_e" << es << " : f32 to i32\n";
    emit_f32_u32_to_key(out, "svf" + es, "%svf_u" + es, "%svf_k" + es);
    out << "                          %svf_gt" << es << " = spirv.UGreaterThan %svf_k" << es << ", %sc_thk : i32\n"
        << "                          %svf_lt" << es << " = spirv.ULessThan %svf_k" << es << ", %sc_thk : i32\n"
        << "                          %svf_ep" << es << " = spirv.Select %largest, %svf_gt" << es << ", %svf_lt" << es << " : i1, i1\n";
    if (e == 0) {
      emit_warp_append_1("svf0", "%svf_ep0", "%svf_k0", "%svf_j0");
    } else {
      out << "                          %svf_ix" << es << " = spirv.IAdd %svf_j0, %c" << es << " : i32\n";
      emit_warp_append_1("svf" + es, "%svf_ep" + es, "%svf_k" + es, "%svf_ix" + es);
    }
  }
  out << "                          spirv.Branch ^svf_ape\n"
      << "                        ^svf_ape:\n"
      << "                          spirv.mlir.merge\n"
      << "                        }\n"
      << "                        spirv.Store \"Function\" %v_base, %svf_cn : i32\n"
      << "                        spirv.Branch ^svf_h\n"
      << "                      ^svf_e:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^sv_dtd\n"
      << "                    ^sv_nf32:\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %dt_i32, ^sv_i32, ^sv_16\n"
      // --- i32 16B v4i inner loop (128 elems/warp/iter) ---
      << "                      ^sv_i32:\n"
      << "                        spirv.mlir.loop {\n"
      << "                          spirv.Branch ^svi_h\n"
      << "                        ^svi_h:\n"
      << "                          %svi_c = spirv.Load \"Function\" %v_base : i32\n"
      << "                          %svi_bc = spirv.Load \"Function\" %v_bcnt : i32\n"
      << "                          %svi_cn = spirv.IAdd %svi_c, %c128 : i32\n"
      << "                          %svi_okc = spirv.ULessThanEqual %svi_cn, %st_end_i : i32\n"
      << "                          %svi_okb = spirv.ULessThan %svi_bc, %c64 : i32\n"
      << "                          %svi_go = spirv.LogicalAnd %svi_okc, %svi_okb : i1\n"
      << "                          spirv.BranchConditional %svi_go, ^svi_b, ^svi_e\n"
      << "                        ^svi_b:\n"
      << "                          %svi_j0 = spirv.IAdd %svi_c, %st_ln_s2 : i32\n"
      << "                          %svi_so = spirv.IAdd %st_sbase, %svi_j0 : i32\n"
      << "                          %svi_vi = spirv.ShiftRightLogical %svi_so, %c2 : i32, i32\n"
      << "                          %svi_vp = spirv.AccessChain %b2_v4i[%c0, %svi_vi] : " << sbV4I
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                          %svi_v = spirv.Load \"StorageBuffer\" %svi_vp : vector<4xi32>\n";
  for (int e = 0; e < 4; ++e) {
    const std::string es = std::to_string(e);
    out << "                          %svi_e" << es << " = spirv.CompositeExtract %svi_v[" << es << " : i32] : vector<4xi32>\n"
        << "                          %svi_gt" << es << " = spirv.SGreaterThan %svi_e" << es << ", %sc_thi : i32\n"
        << "                          %svi_lt" << es << " = spirv.SLessThan %svi_e" << es << ", %sc_thi : i32\n"
        << "                          %svi_p" << es << " = spirv.Select %largest, %svi_gt" << es << ", %svi_lt" << es << " : i1, i1\n";
  }
  out << "                          %svi_o01 = spirv.LogicalOr %svi_p0, %svi_p1 : i1\n"
      << "                          %svi_o23 = spirv.LogicalOr %svi_p2, %svi_p3 : i1\n"
      << "                          %svi_any = spirv.LogicalOr %svi_o01, %svi_o23 : i1\n"
      << "                          %svi_bv = spirv.GroupNonUniformBallot <Subgroup> %svi_any : vector<4xi32>\n"
      << "                          %svi_bm = spirv.CompositeExtract %svi_bv[0 : i32] : vector<4xi32>\n"
      << "                          %svi_hit = spirv.INotEqual %svi_bm, %c0 : i32\n"
      << "                          spirv.mlir.selection {\n"
      << "                            spirv.BranchConditional %svi_hit, ^svi_ap, ^svi_ape\n"
      << "                          ^svi_ap:\n";
  for (int e = 0; e < 4; ++e) {
    const std::string es = std::to_string(e);
    out << "                            %svi_k" << es << " = spirv.BitwiseXor %svi_e" << es << ", %c_sign : i32\n";
    if (e == 0) {
      emit_warp_append_1("svi0", "%svi_p0", "%svi_k0", "%svi_j0");
    } else {
      out << "                            %svi_ix" << es << " = spirv.IAdd %svi_j0, %c" << es << " : i32\n";
      emit_warp_append_1("svi" + es, "%svi_p" + es, "%svi_k" + es, "%svi_ix" + es);
    }
  }
  out << "                            spirv.Branch ^svi_ape\n"
      << "                          ^svi_ape:\n"
      << "                            spirv.mlir.merge\n"
      << "                          }\n"
      << "                          spirv.Store \"Function\" %v_base, %svi_cn : i32\n"
      << "                          spirv.Branch ^svi_h\n"
      << "                        ^svi_e:\n"
      << "                          spirv.mlir.merge\n"
      << "                        }\n"
      << "                        spirv.Branch ^sv_nfd\n"
      // --- bf16 & f16 16B v4i inner loops (256 elems/warp/iter; bcnt==0 invariant guarantees 0 overflow!) ---
      << "                      ^sv_16:\n"
      << "                        spirv.mlir.selection {\n"
      << "                          spirv.BranchConditional %dt_bf, ^sv_bf, ^sv_f16\n";
  for (int dt16 = 0; dt16 < 2; ++dt16) {
    const std::string tag = (dt16 == 0) ? "svb" : "svh";
    out << "                        ^sv_" << (dt16 == 0 ? "bf" : "f16") << ":\n"
        << "                          spirv.mlir.loop {\n"
        << "                            spirv.Branch ^" << tag << "_h\n"
        << "                          ^" << tag << "_h:\n"
        << "                            %c_" << tag << " = spirv.Load \"Function\" %v_base : i32\n"
        << "                            %bc_" << tag << " = spirv.Load \"Function\" %v_bcnt : i32\n"
        << "                            %cn_" << tag << " = spirv.IAdd %c_" << tag << ", %c256 : i32\n"
        << "                            %okc_" << tag << " = spirv.ULessThanEqual %cn_" << tag << ", %st_end_i : i32\n"
        << "                            %okb_" << tag << " = spirv.IEqual %bc_" << tag << ", %c0 : i32\n"
        << "                            %go_" << tag << " = spirv.LogicalAnd %okc_" << tag << ", %okb_" << tag << " : i1\n"
        << "                            spirv.BranchConditional %go_" << tag << ", ^" << tag << "_b, ^" << tag << "_e\n"
        << "                          ^" << tag << "_b:\n"
        << "                            %j0_" << tag << " = spirv.IAdd %c_" << tag << ", %st_ln_s3 : i32\n"
        << "                            %so_" << tag << " = spirv.IAdd %st_sbase, %j0_" << tag << " : i32\n"
        << "                            %vi_" << tag << " = spirv.ShiftRightLogical %so_" << tag << ", %c3 : i32, i32\n"
        << "                            %vp_" << tag << " = spirv.AccessChain %b2_v4i[%c0, %vi_" << tag << "] : " << sbV4I
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                            %vv_" << tag << " = spirv.Load \"StorageBuffer\" %vp_" << tag << " : vector<4xi32>\n";
    for (int w = 0; w < 4; ++w) {
      const std::string ws = std::to_string(w);
      out << "                            %w_" << tag << ws << " = spirv.CompositeExtract %vv_" << tag << "[" << ws << " : i32] : vector<4xi32>\n";
      if (dt16 == 0) {
        out << "                            %u0_" << tag << ws << " = spirv.ShiftLeftLogical %w_" << tag << ws << ", %c16 : i32, i32\n"
            << "                            %u1_" << tag << ws << " = spirv.BitwiseAnd %w_" << tag << ws << ", %c_hi16 : i32\n"
            << "                            %f0_" << tag << ws << " = spirv.Bitcast %u0_" << tag << ws << " : i32 to f32\n"
            << "                            %f1_" << tag << ws << " = spirv.Bitcast %u1_" << tag << ws << " : i32 to f32\n";
      } else {
        out << "                            %h2_" << tag << ws << " = spirv.Bitcast %w_" << tag << ws << " : i32 to vector<2xf16>\n"
            << "                            %f2_" << tag << ws << " = spirv.FConvert %h2_" << tag << ws << " : vector<2xf16> to vector<2xf32>\n"
            << "                            %f0_" << tag << ws << " = spirv.CompositeExtract %f2_" << tag << ws << "[0 : i32] : vector<2xf32>\n"
            << "                            %f1_" << tag << ws << " = spirv.CompositeExtract %f2_" << tag << ws << "[1 : i32] : vector<2xf32>\n";
      }
      emit_flt_fast(tag + "0" + ws, "%f0_" + tag + ws, "%sc_thf", "%p0_" + tag + ws);
      emit_flt_fast(tag + "1" + ws, "%f1_" + tag + ws, "%sc_thf", "%p1_" + tag + ws);
      out << "                            %pw_" << tag << ws << " = spirv.LogicalOr %p0_" << tag << ws << ", %p1_" << tag << ws << " : i1\n";
    }
    out << "                            %o01_" << tag << " = spirv.LogicalOr %pw_" << tag << "0, %pw_" << tag << "1 : i1\n"
        << "                            %o23_" << tag << " = spirv.LogicalOr %pw_" << tag << "2, %pw_" << tag << "3 : i1\n"
        << "                            %oa0_" << tag << " = spirv.LogicalOr %o01_" << tag << ", %o23_" << tag << " : i1\n"
        << "                            %any_" << tag << " = spirv.LogicalOr %oa0_" << tag << ", %sc_nthok : i1\n"
        << "                            %bv_" << tag << " = spirv.GroupNonUniformBallot <Subgroup> %any_" << tag << " : vector<4xi32>\n"
        << "                            %bm_" << tag << " = spirv.CompositeExtract %bv_" << tag << "[0 : i32] : vector<4xi32>\n"
        << "                            %hit_" << tag << " = spirv.INotEqual %bm_" << tag << ", %c0 : i32\n"
        << "                            spirv.mlir.selection {\n"
        << "                              spirv.BranchConditional %hit_" << tag << ", ^" << tag << "_ap, ^" << tag << "_ape\n"
        << "                            ^" << tag << "_ap:\n";
    for (int w = 0; w < 4; ++w) {
      const std::string ws = std::to_string(w);
      const int e0 = 2 * w, e1 = 2 * w + 1;
      std::string u0_ssa = (dt16 == 0) ? ("%u0_" + tag + ws) : ("%bu0_" + tag + ws);
      std::string u1_ssa = (dt16 == 0) ? ("%u1_" + tag + ws) : ("%bu1_" + tag + ws);
      if (dt16 == 1) {
        out << "                              " << u0_ssa << " = spirv.Bitcast %f0_" << tag << ws << " : f32 to i32\n"
            << "                              " << u1_ssa << " = spirv.Bitcast %f1_" << tag << ws << " : f32 to i32\n";
      }
      emit_f32_u32_to_key(out, tag + "l" + ws, u0_ssa, "%kl_" + tag + ws);
      emit_f32_u32_to_key(out, tag + "h" + ws, u1_ssa, "%kh_" + tag + ws);
      out << "                              %gtl_" << tag << ws << " = spirv.UGreaterThan %kl_" << tag << ws << ", %sc_thk : i32\n"
          << "                              %ltl_" << tag << ws << " = spirv.ULessThan %kl_" << tag << ws << ", %sc_thk : i32\n"
          << "                              %epl_" << tag << ws << " = spirv.Select %largest, %gtl_" << tag << ws << ", %ltl_" << tag << ws << " : i1, i1\n"
          << "                              %gth_" << tag << ws << " = spirv.UGreaterThan %kh_" << tag << ws << ", %sc_thk : i32\n"
          << "                              %lth_" << tag << ws << " = spirv.ULessThan %kh_" << tag << ws << ", %sc_thk : i32\n"
          << "                              %eph_" << tag << ws << " = spirv.Select %largest, %gth_" << tag << ws << ", %lth_" << tag << ws << " : i1, i1\n";
      if (e0 == 0) {
        emit_warp_append_1(tag + "0", "%epl_" + tag + "0", "%kl_" + tag + "0", "%j0_" + tag);
      } else {
        out << "                              %il_" << tag << ws << " = spirv.IAdd %j0_" << tag << ", %c" << e0 << " : i32\n";
        emit_warp_append_1(tag + "l" + ws, "%epl_" + tag + ws, "%kl_" + tag + ws, "%il_" + tag + ws);
      }
      out << "                              %ih_" << tag << ws << " = spirv.IAdd %j0_" << tag << ", %c" << e1 << " : i32\n";
      emit_warp_append_1(tag + "h" + ws, "%eph_" + tag + ws, "%kh_" + tag + ws, "%ih_" + tag + ws);
    }
    out << "                              spirv.Branch ^" << tag << "_ape\n"
        << "                            ^" << tag << "_ape:\n"
        << "                              spirv.mlir.merge\n"
        << "                            }\n"
        << "                            spirv.Store \"Function\" %v_base, %cn_" << tag << " : i32\n"
        << "                            spirv.Branch ^" << tag << "_h\n"
        << "                          ^" << tag << "_e:\n"
        << "                            spirv.mlir.merge\n"
        << "                          }\n"
        << "                          spirv.Branch ^sv_16d\n";
  }
  out << "                        ^sv_16d:\n"
      << "                          spirv.mlir.merge\n"
      << "                        }\n"
      << "                        spirv.Branch ^sv_nfd\n"
      << "                      ^sv_nfd:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^sv_dtd\n"
      << "                    ^sv_dtd:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^sc_ld_d\n"
      // --- Scalar step (<= 32 elems: 0..7 pre-peel to 16B alignment, tail < step, or inner > 1) ---
      << "                  ^sc_sgo:\n"
      << "                    %ss_pre0 = spirv.ISub %c8, %sc_mis : i32\n"
      << "                    %ss_pre = spirv.BitwiseAnd %ss_pre0, %c7 : i32\n"
      << "                    %ss_hasp = spirv.INotEqual %ss_pre, %c0 : i32\n"
      << "                    %ss_gtp = spirv.UGreaterThan %sc_rem, %ss_pre : i32\n"
      << "                    %ss_dp0 = spirv.LogicalAnd %st_in_eq1, %ss_hasp : i1\n"
      << "                    %ss_dopeel = spirv.LogicalAnd %ss_dp0, %ss_gtp : i1\n"
      << "                    %ss_lt32 = spirv.ULessThan %sc_rem, %c32 : i32\n"
      << "                    %ss_def = spirv.Select %ss_lt32, %sc_rem, %c32 : i1, i32\n"
      << "                    %ss_len = spirv.Select %ss_dopeel, %ss_pre, %ss_def : i1, i32\n"
      << "                    %ss_bn = spirv.IAdd %sl_cur, %ss_len : i32\n"
      << "                    spirv.Store \"Function\" %v_base, %ss_bn : i32\n"
      << "                    %ss_ok = spirv.ULessThan %lane, %ss_len : i32\n"
      << "                    %ss_idx = spirv.IAdd %sl_cur, %lane : i32\n"
      << "                    spirv.Store \"Function\" %v_bk, %k_sent : i32\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %ss_ok, ^ss_l, ^ss_le\n"
      << "                    ^ss_l:\n"
      << "                      %ss_ji = spirv.IMul %ss_idx, %inner : i32\n"
      << "                      %ss_so = spirv.IAdd %st_sbase, %ss_ji : i32\n";
  emit_load_key("ss", "%b2_f32", "%b2_i16", "%b2_i32", "%ss_so", "%ss_k", "%ss_kl");
  out << "                      spirv.Store \"Function\" %v_bk, %ss_k : i32\n"
      << "                      spirv.Branch ^ss_le\n"
      << "                    ^ss_le:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    %ss_kv = spirv.Load \"Function\" %v_bk : i32\n"
      << "                    %ss_gt = spirv.UGreaterThan %ss_kv, %sc_thk : i32\n"
      << "                    %ss_lt = spirv.ULessThan %ss_kv, %sc_thk : i32\n"
      << "                    %ss_p0 = spirv.Select %largest, %ss_gt, %ss_lt : i1, i1\n"
      << "                    %ss_p = spirv.LogicalAnd %ss_ok, %ss_p0 : i1\n";
  emit_warp_append_1("ss", "%ss_p", "%ss_kv", "%ss_idx");
  out << "                    spirv.Branch ^sc_ld_d\n"
      << "                  ^sc_ld_d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^sl_sd\n"
      << "                ^sl_sd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^sl_h\n"
      << "              ^sl_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // End of per-warp scan: either write out directly (rows_in_wg >= 2, 0 barriers!) OR spill to bank for coop4!
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %st_coop4, ^kn_c4s, ^kn_dir\n"
      << "              ^kn_c4s:\n"
      << "                %kn_nw0 = spirv.INotEqual %sg_id, %c0 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %kn_nw0, ^kn_sp, ^kn_spe\n"
      << "                ^kn_sp:\n";
  auto emit_spill_chunk = [&](const std::string& sp, const char* rk_v, const char* ri_v, const char* off_c) {
    out << "                  %sp_o_" << sp << " = spirv.IAdd %st_bank, " << off_c << " : i32\n"
        << "                  %sp_sl_" << sp << " = spirv.IAdd %sp_o_" << sp << ", %lane : i32\n"
        << "                  %sp_kv_" << sp << " = spirv.Load \"Function\" " << rk_v << " : i32\n"
        << "                  %sp_iv_" << sp << " = spirv.Load \"Function\" " << ri_v << " : i32\n"
        << "                  %sp_kp_" << sp << " = spirv.AccessChain %sh_key[%sp_sl_" << sp << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                  %sp_ip_" << sp << " = spirv.AccessChain %sh_idx[%sp_sl_" << sp << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                  spirv.Store \"Workgroup\" %sp_kp_" << sp << ", %sp_kv_" << sp << " : i32\n"
        << "                  spirv.Store \"Workgroup\" %sp_ip_" << sp << ", %sp_iv_" << sp << " : i32\n";
  };
  emit_spill_chunk("0", "%v_rk0", "%v_ri0", "%c0");
  out << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %st_k_gt32, ^ksp1, ^ksp1e\n"
      << "                  ^ksp1:\n";
  emit_spill_chunk("1", "%v_rk1", "%v_ri1", "%c32");
  out << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %st_k_gt64, ^ksp2, ^ksp2e\n"
      << "                    ^ksp2:\n";
  emit_spill_chunk("2", "%v_rk2", "%v_ri2", "%c64");
  emit_spill_chunk("3", "%v_rk3", "%v_ri3", "%c96");
  out << "                      spirv.Branch ^ksp2e\n"
      << "                    ^ksp2e:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^ksp1e\n"
      << "                  ^ksp1e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^kn_spe\n"
      << "                ^kn_spe:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^kn_ed\n"
      << "              ^kn_dir:\n";
  emit_warp_writeout("dir", "%st_sbase", "%st_dbase");
  out << "                spirv.Branch ^kn_ed\n"
      << "              ^kn_ed:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^st_kd\n"
      << "            ^st_kd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^st_wend\n"
      << "          ^st_wend:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // =======================================================================
      // Workgroup-Uniform coop4 Epilogue (ONLY runs when st_wcnt == 1, e.g. rows == 1!)
      // =======================================================================
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %st_coop4, ^c4_go, ^c4_end\n"
      << "          ^c4_go:\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            %c4_isw0 = spirv.IEqual %sg_id, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %c4_isw0, ^c4_w0, ^c4_w0e\n"
      << "            ^c4_w0:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %st_k_eq1, ^c4_k1, ^c4_kn\n"
      << "              ^c4_k1:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %lane0, ^c4_k1w, ^c4_k1we\n"
      << "                ^c4_k1w:\n";
  for (int w = 0; w < 4; ++w) {
    out << "                  %c4k_pk" << w << " = spirv.AccessChain %sh_key[%c" << w << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                  %c4k_pi" << w << " = spirv.AccessChain %sh_idx[%c" << w << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                  %c4k_vk" << w << " = spirv.Load \"Workgroup\" %c4k_pk" << w << " : i32\n"
        << "                  %c4k_vi" << w << " = spirv.Load \"Workgroup\" %c4k_pi" << w << " : i32\n";
  }
  emit_better32("c4k01", "%c4k_vk1", "%c4k_vi1", "%c4k_vk0", "%c4k_vi0", "%c4k_b01");
  out << "                  %c4k_mk01 = spirv.Select %c4k_b01, %c4k_vk1, %c4k_vk0 : i1, i32\n"
      << "                  %c4k_mi01 = spirv.Select %c4k_b01, %c4k_vi1, %c4k_vi0 : i1, i32\n";
  emit_better32("c4k23", "%c4k_vk3", "%c4k_vi3", "%c4k_vk2", "%c4k_vi2", "%c4k_b23");
  out << "                  %c4k_mk23 = spirv.Select %c4k_b23, %c4k_vk3, %c4k_vk2 : i1, i32\n"
      << "                  %c4k_mi23 = spirv.Select %c4k_b23, %c4k_vi3, %c4k_vi2 : i1, i32\n";
  emit_better32("c4kall", "%c4k_mk23", "%c4k_mi23", "%c4k_mk01", "%c4k_mi01", "%c4k_ball");
  out << "                  %c4k_wini = spirv.Select %c4k_ball, %c4k_mi23, %c4k_mi01 : i1, i32\n"
      << "                  %c4k_wsi = spirv.IMul %c4k_wini, %inner : i32\n"
      << "                  %c4k_wso = spirv.IAdd %st_sbase, %c4k_wsi : i32\n";
  emit_copy_out("c4k1", "%c4k_wso", "%st_dbase", "%c4k_wini");
  out << "                  spirv.Branch ^c4_k1we\n"
      << "                ^c4_k1we:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^c4_kd\n"
      << "              ^c4_kn:\n"
      << "                spirv.Store \"Function\" %v_r, %c1 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^c4w_h\n"
      << "                ^c4w_h:\n"
      << "                  %c4w = spirv.Load \"Function\" %v_r : i32\n"
      << "                  %c4w_lt = spirv.ULessThan %c4w, %c4 : i32\n"
      << "                  spirv.BranchConditional %c4w_lt, ^c4w_b, ^c4w_e\n"
      << "                ^c4w_b:\n"
      << "                  %c4w_b0 = spirv.ShiftLeftLogical %c4w, %c8 : i32, i32\n"
      << "                  spirv.Store \"Function\" %v_c, %c0 : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^c4o_h\n"
      << "                  ^c4o_h:\n"
      << "                    %c4o = spirv.Load \"Function\" %v_c : i32\n"
      << "                    %c4o_lt = spirv.ULessThan %c4o, %st_M : i32\n"
      << "                    spirv.BranchConditional %c4o_lt, ^c4o_b, ^c4o_e\n"
      << "                  ^c4o_b:\n"
      << "                    %c4o_s0 = spirv.IAdd %c4w_b0, %c4o : i32\n"
      << "                    %c4o_sl = spirv.IAdd %c4o_s0, %lane : i32\n"
      << "                    %c4o_pk = spirv.AccessChain %sh_key[%c4o_sl] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                    %c4o_pi = spirv.AccessChain %sh_idx[%c4o_sl] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                    %c4o_fk = spirv.Load \"Workgroup\" %c4o_pk : i32\n"
      << "                    %c4o_fi = spirv.Load \"Workgroup\" %c4o_pi : i32\n"
      << "                    %c4o_rk = spirv.GroupNonUniformShuffleXor <Subgroup> %c4o_fk, %c31 : i32, i32\n"
      << "                    %c4o_ri = spirv.GroupNonUniformShuffleXor <Subgroup> %c4o_fi, %c31 : i32, i32\n";
  emit_cascade_merge_rev("c4", "%c4o_rk", "%c4o_ri");
  out << "                    spirv.Branch ^c4o_c\n"
      << "                  ^c4o_c:\n"
      << "                    %c4o_n = spirv.IAdd %c4o, %c32 : i32\n"
      << "                    spirv.Store \"Function\" %v_c, %c4o_n : i32\n"
      << "                    spirv.Branch ^c4o_h\n"
      << "                  ^c4o_e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^c4w_c\n"
      << "                ^c4w_c:\n"
      << "                  %c4w_n = spirv.IAdd %c4w, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_r, %c4w_n : i32\n"
      << "                  spirv.Branch ^c4w_h\n"
      << "                ^c4w_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n";
  emit_warp_writeout("c4", "%st_sbase", "%st_dbase");
  out << "                spirv.Branch ^c4_kd\n"
      << "              ^c4_kd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^c4_w0e\n"
      << "            ^c4_w0e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^c4_end\n"
      << "          ^c4_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^st_end\n"
      << "        ^st_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n";
}

}  // namespace b205

// =============================================================================
// Task 2: Split Stride-2 Depthwise Conv2d (K in {3, 5, 7}, s=2, p=K/2, d=1, dm=1)
// =============================================================================
std::string build_b205_dwconv2d_s2_fwd_bwdin_spirv_mlir(const compiler::Kernel& kernel, int K) {
  // Compact 8-param DepthwiseConv2d KxK s=2 p=K/2 d=1 dm=1 fwd/bwd_in (0 B LDS, 0 atomics):
  //   arg0 (W): dst (fwd: [N,C,H_out,W_out]; bwd_in: [N,C,H_in,W_in])
  //   arg1 (R): bias ([C]; ignored unless is_bwd==0 && bit6; caller binds src when unused)
  //   arg2 (R): src (fwd: input [N,C,H_in,W_in]; bwd_in: grad_out [N,C,H_out,W_out])
  //   arg3 (R): weight ([C,K,K])
  //   arg4: flags (bits[1:0]=dt 0=f32/1=bf16/2=f16, bit2=is_bwd_in, bit6=has_bias)
  //   arg5: pack_nc  = (N<<16)|(C&0xFFFF)
  //   arg6: pack_hw  = (H_in<<16)|(W_in&0xFFFF)
  //   arg7: pack_ohw = (H_out<<16)|(W_out&0xFFFF)
  //   Supports ANY 1 <= N, C, H_in, W_in, H_out, W_out <= 65535.
  //   Exact grid_x contract (LocalSize = (128, 1, 1)):
  //     fwd    (bit2==0): wblks = (W_out + 3) >> 2;
  //                       grid_x = (N * C * H_out * wblks + 127) / 128;
  //     bwd_in (bit2==1): wblks = (dt == 0) ? ((W_in + 3) >> 2)
  //                                         : (((W_in & 7) == 0) ? (W_in >> 3) : ((W_in + 3) >> 2));
  //                       grid_x = (N * C * H_in * wblks + 127) / 128;
  const int R = K / 2;
  const int KK = K * K;
  const int fwd_nwin = 7 + 2 * R;  // 9 (K=3), 11 (K=5), 13 (K=7)
  const int bi_lh = (K == 3) ? 0 : 1;
  const int bi_rh = (K == 7) ? 2 : 1;
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbI32Arr =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
  const char* const sbF32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV2F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV4F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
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
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << sbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2f bind(0, 2) {non_writable} : " << sbV2F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << sbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3_f32 bind(0, 3) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg3_i16 bind(0, 3) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg7 bind(0, 7) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_f0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_kh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_a0 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_a1 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_k = spirv.Constant " << K << " : i32\n"
      << "    %c_r = spirv.Constant " << R << " : i32\n"
      << "    %c_kk = spirv.Constant " << KK << " : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %z_v2i = spirv.Constant dense<0> : vector<2xi32>\n"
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
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << sbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << sbV4F32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << sbV4I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << sbI32Arr << "\n"
      << "    %b2_v2f = spirv.mlir.addressof @arg2_v2f : " << sbV2F32 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << sbV4F32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << sbV4I32 << "\n"
      << "    %b3_f32 = spirv.mlir.addressof @arg3_f32 : " << sbF32 << "\n"
      << "    %b3_i16 = spirv.mlir.addressof @arg3_i16 : " << sbI16 << "\n";
  const char* const sn[4] = {"flags", "pack_nc", "pack_hw", "pack_ohw"};
  for (int i = 0; i < 4; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : " << sbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %bwd_b = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %is_bwd = spirv.INotEqual %bwd_b, %c0 : i32\n"
      << "    %bi_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %bi_b = spirv.BitwiseAnd %bi_sh, %c1 : i32\n"
      << "    %has_bias = spirv.INotEqual %bi_b, %c0 : i32\n"
      << "    %N = spirv.ShiftRightLogical %pack_nc, %c16 : i32, i32\n"
      << "    %C = spirv.BitwiseAnd %pack_nc, %c_ffff : i32\n"
      << "    %H = spirv.ShiftRightLogical %pack_hw, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %pack_hw, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %pack_ohw, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %pack_ohw, %c_ffff : i32\n"
      << "    %HW = spirv.IMul %H, %W : i32\n"
      << "    %oHW = spirv.IMul %oH, %oW : i32\n"
      << "    %oW2 = spirv.ShiftLeftLogical %oW, %c1 : i32, i32\n"
      << "    %w_ex2 = spirv.IEqual %W, %oW2 : i32\n"
      << "    %ow_m4 = spirv.BitwiseAnd %oW, %c3 : i32\n"
      << "    %ow_al4 = spirv.IEqual %ow_m4, %c0 : i32\n"
      << "    %ow_m2 = spirv.BitwiseAnd %oW, %c1 : i32\n"
      << "    %ow_al2 = spirv.IEqual %ow_m2, %c0 : i32\n"
      << "    %w_m8 = spirv.BitwiseAnd %W, %c7 : i32\n"
      << "    %w_al8 = spirv.IEqual %w_m8, %c0 : i32\n"
      << "    %w_m4 = spirv.BitwiseAnd %W, %c3 : i32\n"
      << "    %w_al4 = spirv.IEqual %w_m4, %c0 : i32\n"
      << "    %nc = spirv.IMul %N, %C : i32\n";

  // Helper: emit FWD aligned vector path (W_in == 2*W_out && W_out%4==0):
  //   dt_mode=0 (f32): 2x v4f core + v4f halo -> v4f store (16B!)
  //   dt_mode=1/2 (bf16/f16): 1x v4i core (8 elem, 16B!) + v4i halo -> v2i store (8B!)
  auto emit_fwd_vec4 = [&](const std::string& dtag, int dt_mode) {
    out << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %oW, %c2 : i32, i32\n"
        << "      %nch_" << dtag << " = spirv.IMul %nc, %oH : i32\n"
        << "      %tv_" << dtag << " = spirv.IMul %nch_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "      %tok_" << dtag << " = spirv.ULessThan %gidx, %tv_" << dtag << " : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %tok_" << dtag << ", ^go_" << dtag << ", ^dn_" << dtag << "\n"
        << "      ^go_" << dtag << ":\n"
        << "        %wb_" << dtag << " = spirv.UMod %gidx, %wblks_" << dtag << " : i32\n"
        << "        %t0_" << dtag << " = spirv.UDiv %gidx, %wblks_" << dtag << " : i32\n"
        << "        %oh_" << dtag << " = spirv.UMod %t0_" << dtag << ", %oH : i32\n"
        << "        %nci_" << dtag << " = spirv.UDiv %t0_" << dtag << ", %oH : i32\n"
        << "        %c_" << dtag << " = spirv.UMod %nci_" << dtag << ", %C : i32\n"
        << "        %hasl_" << dtag << " = spirv.INotEqual %wb_" << dtag << ", %c0 : i32\n"
        << "        %wbp1_" << dtag << " = spirv.IAdd %wb_" << dtag << ", %c1 : i32\n"
        << "        %hasr_" << dtag << " = spirv.ULessThan %wbp1_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "        %oh2_" << dtag << " = spirv.ShiftLeftLogical %oh_" << dtag << ", %c1 : i32, i32\n"
        << "        %wbase_" << dtag << " = spirv.IMul %c_" << dtag << ", %c_kk : i32\n";
    if (dt_mode == 0) {
      out << "        %winv_" << dtag << " = spirv.ShiftLeftLogical %wblks_" << dtag << ", %c1 : i32, i32\n"
          << "        %nch0_" << dtag << " = spirv.IMul %nci_" << dtag << ", %H : i32\n"
          << "        %nchv_" << dtag << " = spirv.IMul %nch0_" << dtag << ", %winv_" << dtag << " : i32\n"
          << "        %wb2_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c1 : i32, i32\n"
          << "        %wb2p1_" << dtag << " = spirv.IAdd %wb2_" << dtag << ", %c1 : i32\n"
          << "        %wb2m1_" << dtag << " = spirv.ISub %wb2_" << dtag << ", %c1 : i32\n"
          << "        %wb2l_" << dtag << " = spirv.Select %hasl_" << dtag << ", %wb2m1_" << dtag << ", %wb2_" << dtag << " : i1, i32\n";
      if (K >= 5) {
        out << "        %wb2p2_" << dtag << " = spirv.IAdd %wb2_" << dtag << ", %c2 : i32\n"
            << "        %wb2r_" << dtag << " = spirv.Select %hasr_" << dtag << ", %wb2p2_" << dtag << ", %wb2_" << dtag << " : i1, i32\n";
      }
    } else {
      out << "        %nch0_" << dtag << " = spirv.IMul %nci_" << dtag << ", %H : i32\n"
          << "        %nchv_" << dtag << " = spirv.IMul %nch0_" << dtag << ", %wblks_" << dtag << " : i32\n"
          << "        %wbm1_" << dtag << " = spirv.ISub %wb_" << dtag << ", %c1 : i32\n"
          << "        %wbl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %wbm1_" << dtag << ", %wb_" << dtag << " : i1, i32\n";
      if (K >= 5) {
        out << "        %wbr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %wbp1_" << dtag << ", %wb_" << dtag << " : i1, i32\n";
      }
    }
    out << "        spirv.Store \"Function\" %v_f0, %z_f : f32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %has_bias, ^bi_" << dtag << ", ^bie_" << dtag << "\n"
        << "        ^bi_" << dtag << ":\n";
    emit_compact_p2_load_sc(out, dtag + "_bi", dt_mode, "%b1_f32", "%b1_i16", "%c_" + dtag,
                            "%bv_" + dtag);
    out << "          spirv.Store \"Function\" %v_f0, %bv_" << dtag << " : f32\n"
        << "          spirv.Branch ^bie_" << dtag << "\n"
        << "        ^bie_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %bi_" << dtag << " = spirv.Load \"Function\" %v_f0 : f32\n"
        << "        %biv_" << dtag << " = spirv.CompositeConstruct %bi_" << dtag << ", %bi_" << dtag
        << ", %bi_" << dtag << ", %bi_" << dtag << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "        spirv.Store \"Function\" %v_a0, %biv_" << dtag << " : vector<4xf32>\n"
        << "        spirv.Store \"Function\" %v_kh, %c0 : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khh_" << dtag << ":\n"
        << "          %kh_" << dtag << " = spirv.Load \"Function\" %v_kh : i32\n"
        << "          %khlt_" << dtag << " = spirv.ULessThan %kh_" << dtag << ", %c_k : i32\n"
        << "          spirv.BranchConditional %khlt_" << dtag << ", ^khb_" << dtag << ", ^khe_" << dtag << "\n"
        << "        ^khb_" << dtag << ":\n"
        << "          %ih0_" << dtag << " = spirv.IAdd %oh2_" << dtag << ", %kh_" << dtag << " : i32\n"
        << "          %ih_" << dtag << " = spirv.ISub %ih0_" << dtag << ", %c_r : i32\n"
        << "          %hok_" << dtag << " = spirv.ULessThan %ih_" << dtag << ", %H : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %hok_" << dtag << ", ^r_" << dtag << ", ^re_" << dtag << "\n"
        << "          ^r_" << dtag << ":\n"
        << "            %trow_" << dtag << " = spirv.IMul %kh_" << dtag << ", %c_k : i32\n";
    std::string win[13];
    if (dt_mode == 0) {
      out << "            %hvw_" << dtag << " = spirv.IMul %ih_" << dtag << ", %winv_" << dtag << " : i32\n"
          << "            %rb_" << dtag << " = spirv.IAdd %nchv_" << dtag << ", %hvw_" << dtag << " : i32\n"
          << "            %rc0_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb2_" << dtag << " : i32\n"
          << "            %rc1_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb2p1_" << dtag << " : i32\n"
          << "            %rl_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb2l_" << dtag << " : i32\n"
          << "            %xp0_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %rc0_" << dtag << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            %xp1_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %rc1_" << dtag << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            %xpl_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %rl_" << dtag << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            %xv0_" << dtag << " = spirv.Load \"StorageBuffer\" %xp0_" << dtag << " : vector<4xf32>\n"
          << "            %xv1_" << dtag << " = spirv.Load \"StorageBuffer\" %xp1_" << dtag << " : vector<4xf32>\n"
          << "            %xvlr_" << dtag << " = spirv.Load \"StorageBuffer\" %xpl_" << dtag << " : vector<4xf32>\n"
          << "            %xvl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %xvlr_" << dtag << ", %z_v4f : i1, vector<4xf32>\n";
      for (int e = 0; e < R; ++e) {
        win[e] = "%wl_" + dtag + "_" + std::to_string(e);
        out << "            " << win[e] << " = spirv.CompositeExtract %xvl_" << dtag << "[" << (4 - R + e) << " : i32] : vector<4xf32>\n";
      }
      for (int e = 0; e < 4; ++e) {
        win[R + e] = "%wc0_" + dtag + "_" + std::to_string(e);
        win[R + 4 + e] = "%wc1_" + dtag + "_" + std::to_string(e);
        out << "            " << win[R + e] << " = spirv.CompositeExtract %xv0_" << dtag << "[" << e << " : i32] : vector<4xf32>\n"
            << "            " << win[R + 4 + e] << " = spirv.CompositeExtract %xv1_" << dtag << "[" << e << " : i32] : vector<4xf32>\n";
      }
      if (K >= 5) {
        out << "            %rr_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb2r_" << dtag << " : i32\n"
            << "            %xpr_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %rr_" << dtag << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            %xvrr_" << dtag << " = spirv.Load \"StorageBuffer\" %xpr_" << dtag << " : vector<4xf32>\n"
            << "            %xvr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %xvrr_" << dtag << ", %z_v4f : i1, vector<4xf32>\n";
        for (int e = 0; e < R - 1; ++e) {
          win[R + 8 + e] = "%wr_" + dtag + "_" + std::to_string(e);
          out << "            " << win[R + 8 + e] << " = spirv.CompositeExtract %xvr_" << dtag << "[" << e << " : i32] : vector<4xf32>\n";
        }
      }
    } else {
      out << "            %hvw_" << dtag << " = spirv.IMul %ih_" << dtag << ", %wblks_" << dtag << " : i32\n"
          << "            %rb_" << dtag << " = spirv.IAdd %nchv_" << dtag << ", %hvw_" << dtag << " : i32\n"
          << "            %rc_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb_" << dtag << " : i32\n"
          << "            %rl_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbl_" << dtag << " : i32\n"
          << "            %xpc_" << dtag << " = spirv.AccessChain %b2_v4i[%c0, %rc_" << dtag << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            %xpl_" << dtag << " = spirv.AccessChain %b2_v4i[%c0, %rl_" << dtag << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            %xvc_" << dtag << " = spirv.Load \"StorageBuffer\" %xpc_" << dtag << " : vector<4xi32>\n"
          << "            %xvlr_" << dtag << " = spirv.Load \"StorageBuffer\" %xpl_" << dtag << " : vector<4xi32>\n"
          << "            %xvl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %xvlr_" << dtag << ", %z_v4i : i1, vector<4xi32>\n";
      std::string xf[8];
      emit_compact_p2_unpack_v4(out, dtag + "_c", dt_mode, "%xvc_" + dtag, xf);
      if (K == 3) {
        out << "            %hl3w_" << dtag << " = spirv.CompositeExtract %xvl_" << dtag << "[3 : i32] : vector<4xi32>\n";
        std::string dum0, hl0;
        b205::emit_unpack_i32_pair_16b(out, dtag + "_hl3", dt_mode, "%hl3w_" + dtag, dum0, hl0);
        win[0] = hl0;
      } else if (K == 5) {
        std::string hl[2];
        emit_compact_dw5_halo2_left(out, dtag, dt_mode, "%xvl_" + dtag, hl);
        win[0] = hl[0];
        win[1] = hl[1];
      } else {
        std::string hl[3];
        emit_compact_dw7_halo3_left(out, dtag, dt_mode, "%xvl_" + dtag, hl);
        win[0] = hl[0];
        win[1] = hl[1];
        win[2] = hl[2];
      }
      for (int e = 0; e < 8; ++e) win[R + e] = xf[e];
      if (K >= 5) {
        out << "            %rr_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbr_" << dtag << " : i32\n"
            << "            %xpr_" << dtag << " = spirv.AccessChain %b2_v4i[%c0, %rr_" << dtag << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %xvrr_" << dtag << " = spirv.Load \"StorageBuffer\" %xpr_" << dtag << " : vector<4xi32>\n"
            << "            %xvr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %xvrr_" << dtag << ", %z_v4i : i1, vector<4xi32>\n";
        std::string hr[2];
        emit_compact_dw5_halo2_right(out, dtag, dt_mode, "%xvr_" + dtag, hr);
        for (int e = 0; e < R - 1; ++e) win[R + 8 + e] = hr[e];
      }
    }
    out << "            %ac0_" << dtag << " = spirv.Load \"Function\" %v_a0 : vector<4xf32>\n";
    std::string cur = "%ac0_" + dtag;
    for (int kw = 0; kw < K; ++kw) {
      const std::string wt = dtag + "_w" + std::to_string(kw);
      out << "            %ckw_" << wt << " = spirv.Constant " << kw << " : i32\n"
          << "            %tf_" << wt << " = spirv.IAdd %trow_" << dtag << ", %ckw_" << wt << " : i32\n"
          << "            %wi_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tf_" << wt << " : i32\n";
      emit_compact_p2_load_sc(out, wt, dt_mode, "%b3_f32", "%b3_i16", "%wi_" + wt, "%wv_" + wt);
      out << "            %w4_" << wt << " = spirv.CompositeConstruct %wv_" << wt << ", %wv_" << wt
          << ", %wv_" << wt << ", %wv_" << wt << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %vx_" << wt << " = spirv.CompositeConstruct "
          << win[kw] << ", " << win[kw + 2] << ", " << win[kw + 4] << ", " << win[kw + 6]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %an_" << wt << " = spirv.GL.Fma %w4_" << wt << ", %vx_" << wt << ", "
          << cur << " : vector<4xf32>\n";
      cur = "%an_" + wt;
    }
    out << "            spirv.Store \"Function\" %v_a0, " << cur << " : vector<4xf32>\n"
        << "            spirv.Branch ^re_" << dtag << "\n"
        << "          ^re_" << dtag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^khc_" << dtag << "\n"
        << "        ^khc_" << dtag << ":\n"
        << "          %khn_" << dtag << " = spirv.IAdd %kh_" << dtag << ", %c1 : i32\n"
        << "          spirv.Store \"Function\" %v_kh, %khn_" << dtag << " : i32\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khe_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
    if (dt_mode == 0) {
      emit_compact_p2_store_v4(out, dtag, 0, "%gidx", "%v_a0", "%v_a0");
    } else {
      b204::emit_store_v2_16b(out, dtag, dt_mode, "%gidx", "%v_a0");
    }
    out << "        spirv.Branch ^dn_" << dtag << "\n"
        << "      ^dn_" << dtag << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  };

  // Helper: emit FWD 16-bit Tier 2 (W_in == 2*W_out && W_out%2==0 && W_out%4!=0, e.g. 28->14!)
  // Uses v2i (8B = 4 elem) input loads + u32 (4B = 2 elem) packed stores!
  auto emit_fwd_v2_16b = [&](const std::string& dtag, int dt_mode) {
    out << "      %owp3_" << dtag << " = spirv.IAdd %oW, %c3 : i32\n"
        << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %owp3_" << dtag << ", %c2 : i32, i32\n"
        << "      %winv2_" << dtag << " = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "      %nch_" << dtag << " = spirv.IMul %nc, %oH : i32\n"
        << "      %tv_" << dtag << " = spirv.IMul %nch_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "      %tok_" << dtag << " = spirv.ULessThan %gidx, %tv_" << dtag << " : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %tok_" << dtag << ", ^go_" << dtag << ", ^dn_" << dtag << "\n"
        << "      ^go_" << dtag << ":\n"
        << "        %wb_" << dtag << " = spirv.UMod %gidx, %wblks_" << dtag << " : i32\n"
        << "        %t0_" << dtag << " = spirv.UDiv %gidx, %wblks_" << dtag << " : i32\n"
        << "        %oh_" << dtag << " = spirv.UMod %t0_" << dtag << ", %oH : i32\n"
        << "        %nci_" << dtag << " = spirv.UDiv %t0_" << dtag << ", %oH : i32\n"
        << "        %c_" << dtag << " = spirv.UMod %nci_" << dtag << ", %C : i32\n"
        << "        %wb2_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c1 : i32, i32\n"
        << "        %wb2p1_" << dtag << " = spirv.IAdd %wb2_" << dtag << ", %c1 : i32\n"
        << "        %wb2p2_" << dtag << " = spirv.IAdd %wb2_" << dtag << ", %c2 : i32\n"
        << "        %wb2m1_" << dtag << " = spirv.ISub %wb2_" << dtag << ", %c1 : i32\n"
        << "        %hasl_" << dtag << " = spirv.INotEqual %wb_" << dtag << ", %c0 : i32\n"
        << "        %hashi_" << dtag << " = spirv.ULessThan %wb2p1_" << dtag << ", %winv2_" << dtag << " : i32\n"
        << "        %hasr_" << dtag << " = spirv.ULessThan %wb2p2_" << dtag << ", %winv2_" << dtag << " : i32\n"
        << "        %wbl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %wb2m1_" << dtag << ", %wb2_" << dtag << " : i1, i32\n"
        << "        %wb1_" << dtag << " = spirv.Select %hashi_" << dtag << ", %wb2p1_" << dtag << ", %wb2_" << dtag << " : i1, i32\n"
        << "        %wbr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %wb2p2_" << dtag << ", %wb2_" << dtag << " : i1, i32\n"
        << "        %oh2_" << dtag << " = spirv.ShiftLeftLogical %oh_" << dtag << ", %c1 : i32, i32\n"
        << "        %nch0_" << dtag << " = spirv.IMul %nci_" << dtag << ", %H : i32\n"
        << "        %nchv_" << dtag << " = spirv.IMul %nch0_" << dtag << ", %winv2_" << dtag << " : i32\n"
        << "        %wbase_" << dtag << " = spirv.IMul %c_" << dtag << ", %c_kk : i32\n"
        << "        spirv.Store \"Function\" %v_f0, %z_f : f32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %has_bias, ^bi_" << dtag << ", ^bie_" << dtag << "\n"
        << "        ^bi_" << dtag << ":\n";
    emit_compact_p2_load_sc(out, dtag + "_bi", dt_mode, "%b1_f32", "%b1_i16", "%c_" + dtag,
                            "%bv_" + dtag);
    out << "          spirv.Store \"Function\" %v_f0, %bv_" << dtag << " : f32\n"
        << "          spirv.Branch ^bie_" << dtag << "\n"
        << "        ^bie_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %bi_" << dtag << " = spirv.Load \"Function\" %v_f0 : f32\n"
        << "        %biv_" << dtag << " = spirv.CompositeConstruct %bi_" << dtag << ", %bi_" << dtag
        << ", %bi_" << dtag << ", %bi_" << dtag << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "        spirv.Store \"Function\" %v_a0, %biv_" << dtag << " : vector<4xf32>\n"
        << "        spirv.Store \"Function\" %v_kh, %c0 : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khh_" << dtag << ":\n"
        << "          %kh_" << dtag << " = spirv.Load \"Function\" %v_kh : i32\n"
        << "          %khlt_" << dtag << " = spirv.ULessThan %kh_" << dtag << ", %c_k : i32\n"
        << "          spirv.BranchConditional %khlt_" << dtag << ", ^khb_" << dtag << ", ^khe_" << dtag << "\n"
        << "        ^khb_" << dtag << ":\n"
        << "          %ih0_" << dtag << " = spirv.IAdd %oh2_" << dtag << ", %kh_" << dtag << " : i32\n"
        << "          %ih_" << dtag << " = spirv.ISub %ih0_" << dtag << ", %c_r : i32\n"
        << "          %hok_" << dtag << " = spirv.ULessThan %ih_" << dtag << ", %H : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %hok_" << dtag << ", ^r_" << dtag << ", ^re_" << dtag << "\n"
        << "          ^r_" << dtag << ":\n"
        << "            %trow_" << dtag << " = spirv.IMul %kh_" << dtag << ", %c_k : i32\n"
        << "            %hvw_" << dtag << " = spirv.IMul %ih_" << dtag << ", %winv2_" << dtag << " : i32\n"
        << "            %rb_" << dtag << " = spirv.IAdd %nchv_" << dtag << ", %hvw_" << dtag << " : i32\n"
        << "            %rc0_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb2_" << dtag << " : i32\n"
        << "            %rc1_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb1_" << dtag << " : i32\n"
        << "            %rl_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbl_" << dtag << " : i32\n"
        << "            %xp0_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rc0_" << dtag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %xp1_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rc1_" << dtag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %xpl_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rl_" << dtag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %xv0_" << dtag << " = spirv.Load \"StorageBuffer\" %xp0_" << dtag << " : vector<2xi32>\n"
        << "            %xv1r_" << dtag << " = spirv.Load \"StorageBuffer\" %xp1_" << dtag << " : vector<2xi32>\n"
        << "            %xvlr_" << dtag << " = spirv.Load \"StorageBuffer\" %xpl_" << dtag << " : vector<2xi32>\n"
        << "            %xv1_" << dtag << " = spirv.Select %hashi_" << dtag << ", %xv1r_" << dtag << ", %z_v2i : i1, vector<2xi32>\n"
        << "            %xvl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %xvlr_" << dtag << ", %z_v2i : i1, vector<2xi32>\n";
    std::string hl[3], c0f[4], c1f[4], hr[2], win[13];
    b204::emit_halo_v2_16b_left(out, dtag, dt_mode, R, "%xvl_" + dtag, hl);
    emit_compact_p2_unpack_v2_16b(out, dtag + "_c0", dt_mode, "%xv0_" + dtag, c0f);
    emit_compact_p2_unpack_v2_16b(out, dtag + "_c1", dt_mode, "%xv1_" + dtag, c1f);
    for (int e = 0; e < R; ++e) win[e] = hl[e];
    for (int e = 0; e < 4; ++e) win[R + e] = c0f[e];
    for (int e = 0; e < 4; ++e) win[R + 4 + e] = c1f[e];
    if (K >= 5) {
      out << "            %rr_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbr_" << dtag << " : i32\n"
          << "            %xpr_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rr_" << dtag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %xvrr_" << dtag << " = spirv.Load \"StorageBuffer\" %xpr_" << dtag << " : vector<2xi32>\n"
          << "            %xvr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %xvrr_" << dtag << ", %z_v2i : i1, vector<2xi32>\n";
      b204::emit_halo_v2_16b_right(out, dtag, dt_mode, R - 1, "%xvr_" + dtag, hr);
      for (int e = 0; e < R - 1; ++e) win[R + 8 + e] = hr[e];
    }
    out << "            %ac0_" << dtag << " = spirv.Load \"Function\" %v_a0 : vector<4xf32>\n";
    std::string cur = "%ac0_" + dtag;
    for (int kw = 0; kw < K; ++kw) {
      const std::string wt = dtag + "_w" + std::to_string(kw);
      out << "            %ckw_" << wt << " = spirv.Constant " << kw << " : i32\n"
          << "            %tf_" << wt << " = spirv.IAdd %trow_" << dtag << ", %ckw_" << wt << " : i32\n"
          << "            %wi_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tf_" << wt << " : i32\n";
      emit_compact_p2_load_sc(out, wt, dt_mode, "%b3_f32", "%b3_i16", "%wi_" + wt, "%wv_" + wt);
      out << "            %w4_" << wt << " = spirv.CompositeConstruct %wv_" << wt << ", %wv_" << wt
          << ", %wv_" << wt << ", %wv_" << wt << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %vx_" << wt << " = spirv.CompositeConstruct "
          << win[kw] << ", " << win[kw + 2] << ", " << win[kw + 4] << ", " << win[kw + 6]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %an_" << wt << " = spirv.GL.Fma %w4_" << wt << ", %vx_" << wt << ", "
          << cur << " : vector<4xf32>\n";
      cur = "%an_" + wt;
    }
    out << "            spirv.Store \"Function\" %v_a0, " << cur << " : vector<4xf32>\n"
        << "            spirv.Branch ^re_" << dtag << "\n"
        << "          ^re_" << dtag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^khc_" << dtag << "\n"
        << "        ^khc_" << dtag << ":\n"
        << "          %khn_" << dtag << " = spirv.IAdd %kh_" << dtag << ", %c1 : i32\n"
        << "          spirv.Store \"Function\" %v_kh, %khn_" << dtag << " : i32\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khe_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %fv_" << dtag << " = spirv.Load \"Function\" %v_a0 : vector<4xf32>\n";
    for (int j = 0; j < 4; ++j) {
      out << "        %fe_" << dtag << "_" << j << " = spirv.CompositeExtract %fv_" << dtag << "[" << j << " : i32] : vector<4xf32>\n";
    }
    out << "        %owh_" << dtag << " = spirv.ShiftRightLogical %oW, %c1 : i32, i32\n"
        << "        %ob0_" << dtag << " = spirv.IMul %t0_" << dtag << ", %owh_" << dtag << " : i32\n"
        << "        %oi0_" << dtag << " = spirv.IAdd %ob0_" << dtag << ", %wb2_" << dtag << " : i32\n";
    b205::emit_pack_store_i32_16b(out, dtag + "_s0", dt_mode, "%oi0_" + dtag,
                                  "%fe_" + dtag + "_0", "%fe_" + dtag + "_1");
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %hashi_" << dtag << ", ^st1_" << dtag << ", ^st1e_" << dtag << "\n"
        << "        ^st1_" << dtag << ":\n"
        << "          %oi1_" << dtag << " = spirv.IAdd %oi0_" << dtag << ", %c1 : i32\n";
    b205::emit_pack_store_i32_16b(out, dtag + "_s1", dt_mode, "%oi1_" + dtag,
                                  "%fe_" + dtag + "_2", "%fe_" + dtag + "_3");
    out << "          spirv.Branch ^st1e_" << dtag << "\n"
        << "        ^st1e_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^dn_" << dtag << "\n"
        << "      ^dn_" << dtag << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  };

  // Helper: emit FWD arbitrary (H_in, W_in, H_out, W_out) guarded 4-output-px path
  auto emit_fwd_arb = [&](const std::string& dtag, int dt_mode) {
    out << "      %owp3_" << dtag << " = spirv.IAdd %oW, %c3 : i32\n"
        << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %owp3_" << dtag << ", %c2 : i32, i32\n"
        << "      %nch_" << dtag << " = spirv.IMul %nc, %oH : i32\n"
        << "      %tv_" << dtag << " = spirv.IMul %nch_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "      %tok_" << dtag << " = spirv.ULessThan %gidx, %tv_" << dtag << " : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %tok_" << dtag << ", ^go_" << dtag << ", ^dn_" << dtag << "\n"
        << "      ^go_" << dtag << ":\n"
        << "        %wb_" << dtag << " = spirv.UMod %gidx, %wblks_" << dtag << " : i32\n"
        << "        %t0_" << dtag << " = spirv.UDiv %gidx, %wblks_" << dtag << " : i32\n"
        << "        %oh_" << dtag << " = spirv.UMod %t0_" << dtag << ", %oH : i32\n"
        << "        %nci_" << dtag << " = spirv.UDiv %t0_" << dtag << ", %oH : i32\n"
        << "        %c_" << dtag << " = spirv.UMod %nci_" << dtag << ", %C : i32\n"
        << "        %ow0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c2 : i32, i32\n"
        << "        %iw0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c3 : i32, i32\n"
        << "        %oh2_" << dtag << " = spirv.ShiftLeftLogical %oh_" << dtag << ", %c1 : i32, i32\n"
        << "        %nche_" << dtag << " = spirv.IMul %nci_" << dtag << ", %HW : i32\n"
        << "        %wbase_" << dtag << " = spirv.IMul %c_" << dtag << ", %c_kk : i32\n"
        << "        spirv.Store \"Function\" %v_f0, %z_f : f32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %has_bias, ^bi_" << dtag << ", ^bie_" << dtag << "\n"
        << "        ^bi_" << dtag << ":\n";
    emit_compact_p2_load_sc(out, dtag + "_bi", dt_mode, "%b1_f32", "%b1_i16", "%c_" + dtag,
                            "%bv_" + dtag);
    out << "          spirv.Store \"Function\" %v_f0, %bv_" << dtag << " : f32\n"
        << "          spirv.Branch ^bie_" << dtag << "\n"
        << "        ^bie_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %bi_" << dtag << " = spirv.Load \"Function\" %v_f0 : f32\n"
        << "        %biv_" << dtag << " = spirv.CompositeConstruct %bi_" << dtag << ", %bi_" << dtag
        << ", %bi_" << dtag << ", %bi_" << dtag << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "        spirv.Store \"Function\" %v_a0, %biv_" << dtag << " : vector<4xf32>\n"
        << "        spirv.Store \"Function\" %v_kh, %c0 : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khh_" << dtag << ":\n"
        << "          %kh_" << dtag << " = spirv.Load \"Function\" %v_kh : i32\n"
        << "          %khlt_" << dtag << " = spirv.ULessThan %kh_" << dtag << ", %c_k : i32\n"
        << "          spirv.BranchConditional %khlt_" << dtag << ", ^khb_" << dtag << ", ^khe_" << dtag << "\n"
        << "        ^khb_" << dtag << ":\n"
        << "          %ih0_" << dtag << " = spirv.IAdd %oh2_" << dtag << ", %kh_" << dtag << " : i32\n"
        << "          %ih_" << dtag << " = spirv.ISub %ih0_" << dtag << ", %c_r : i32\n"
        << "          %hok_" << dtag << " = spirv.ULessThan %ih_" << dtag << ", %H : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %hok_" << dtag << ", ^r_" << dtag << ", ^re_" << dtag << "\n"
        << "          ^r_" << dtag << ":\n"
        << "            %he0_" << dtag << " = spirv.IMul %ih_" << dtag << ", %W : i32\n"
        << "            %re_" << dtag << " = spirv.IAdd %nche_" << dtag << ", %he0_" << dtag << " : i32\n"
        << "            %trow_" << dtag << " = spirv.IMul %kh_" << dtag << ", %c_k : i32\n";
    std::string win[13];
    for (int s = 0; s < fwd_nwin; ++s) {
      const int off = s - R;
      const std::string sp = dtag + "_s" + std::to_string(s);
      if (off < 0) {
        out << "            %oc_" << sp << " = spirv.Constant " << (-off) << " : i32\n"
            << "            %wc_" << sp << " = spirv.ISub %iw0_" << dtag << ", %oc_" << sp << " : i32\n";
      } else if (off == 0) {
        out << "            %wc_" << sp << " = spirv.IAdd %iw0_" << dtag << ", %c0 : i32\n";
      } else {
        out << "            %oc_" << sp << " = spirv.Constant " << off << " : i32\n"
            << "            %wc_" << sp << " = spirv.IAdd %iw0_" << dtag << ", %oc_" << sp << " : i32\n";
      }
      out << "            %wok_" << sp << " = spirv.ULessThan %wc_" << sp << ", %W : i32\n"
          << "            %sw_" << sp << " = spirv.Select %wok_" << sp << ", %wc_" << sp << ", %c0 : i1, i32\n"
          << "            %ei_" << sp << " = spirv.IAdd %re_" << dtag << ", %sw_" << sp << " : i32\n";
      emit_compact_p2_load_sc(out, sp, dt_mode, "%b2_f32", "%b2_i16", "%ei_" + sp, "%rv_" + sp);
      win[s] = "%wv_" + sp;
      out << "            " << win[s] << " = spirv.Select %wok_" << sp << ", %rv_" << sp << ", %z_f : i1, f32\n";
    }
    out << "            %ac0_" << dtag << " = spirv.Load \"Function\" %v_a0 : vector<4xf32>\n";
    std::string cur = "%ac0_" + dtag;
    for (int kw = 0; kw < K; ++kw) {
      const std::string wt = dtag + "_kw" + std::to_string(kw);
      out << "            %ckw_" << wt << " = spirv.Constant " << kw << " : i32\n"
          << "            %tf_" << wt << " = spirv.IAdd %trow_" << dtag << ", %ckw_" << wt << " : i32\n"
          << "            %wi_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tf_" << wt << " : i32\n";
      emit_compact_p2_load_sc(out, wt, dt_mode, "%b3_f32", "%b3_i16", "%wi_" + wt, "%w_" + wt);
      out << "            %w4_" << wt << " = spirv.CompositeConstruct %w_" << wt << ", %w_" << wt
          << ", %w_" << wt << ", %w_" << wt << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %vx_" << wt << " = spirv.CompositeConstruct "
          << win[kw] << ", " << win[kw + 2] << ", " << win[kw + 4] << ", " << win[kw + 6]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %an_" << wt << " = spirv.GL.Fma %w4_" << wt << ", %vx_" << wt << ", "
          << cur << " : vector<4xf32>\n";
      cur = "%an_" + wt;
    }
    out << "            spirv.Store \"Function\" %v_a0, " << cur << " : vector<4xf32>\n"
        << "            spirv.Branch ^re_" << dtag << "\n"
        << "          ^re_" << dtag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^khc_" << dtag << "\n"
        << "        ^khc_" << dtag << ":\n"
        << "          %khn_" << dtag << " = spirv.IAdd %kh_" << dtag << ", %c1 : i32\n"
        << "          spirv.Store \"Function\" %v_kh, %khn_" << dtag << " : i32\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khe_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %onche_" << dtag << " = spirv.IMul %nci_" << dtag << ", %oHW : i32\n"
        << "        %ohw_" << dtag << " = spirv.IMul %oh_" << dtag << ", %oW : i32\n"
        << "        %ore_" << dtag << " = spirv.IAdd %onche_" << dtag << ", %ohw_" << dtag << " : i32\n"
        << "        %fv_" << dtag << " = spirv.Load \"Function\" %v_a0 : vector<4xf32>\n";
    for (int j = 0; j < 4; ++j) {
      const std::string jp = dtag + "_o" + std::to_string(j);
      out << "        %fe_" << jp << " = spirv.CompositeExtract %fv_" << dtag << "[" << j << " : i32] : vector<4xf32>\n"
          << "        %ow_" << jp << " = spirv.IAdd %ow0_" << dtag << ", %c" << j << " : i32\n"
          << "        %oi_" << jp << " = spirv.IAdd %ore_" << dtag << ", %ow_" << jp << " : i32\n";
      if (j == 0) {
        emit_compact_p2_store_sc(out, jp, dt_mode, "%oi_" + jp, "%fe_" + jp);
      } else {
        out << "        %ok_" << jp << " = spirv.ULessThan %ow_" << jp << ", %oW : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %ok_" << jp << ", ^st_" << jp << ", ^ste_" << jp << "\n"
            << "        ^st_" << jp << ":\n";
        emit_compact_p2_store_sc(out, jp, dt_mode, "%oi_" + jp, "%fe_" + jp);
        out << "          spirv.Branch ^ste_" << jp << "\n"
            << "        ^ste_" << jp << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n";
      }
    }
    out << "        spirv.Branch ^dn_" << dtag << "\n"
        << "      ^dn_" << dtag << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  };

  // Helper: emit BWD_IN parity-aware kernel!
  //   mode_b = 0: f32  vw=4 (W_in%4==0 && W_in==2*W_out): v2f core grad_out + halo -> v4f store (16B)
  //   mode_b = 1: 16b  vw=8 (W_in%8==0 && W_in==2*W_out): v2i core grad_out + halo -> v4i store (16B)
  //   mode_b = 2: 16b  vw=4 (W_in%4==0 && W_in==2*W_out): i32 core grad_out + halo -> v2i store (8B)
  //   mode_b = 3: arb  vw=4 (guarded scalar grad_out -> guarded scalar dx; f32/bf16/f16)
  //   mode_b = 4: arb8 vw=8 (16b when W_in%8==0 && W_in!=2*W_out: guarded scalar grad_out -> v4i store)
  auto emit_bwdin = [&](const std::string& dtag, int dt_mode, int mode_b) {
    const int vw = (mode_b == 1 || mode_b == 4) ? 8 : 4;
    const int vw_o = vw / 2;
    const int gwin_len = bi_lh + vw_o + bi_rh;
    const bool is_arb = (mode_b == 3 || mode_b == 4);
    if (vw == 8) {
      out << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %W, %c3 : i32, i32\n";
    } else if (!is_arb) {
      out << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %W, %c2 : i32, i32\n";
    } else {
      out << "      %wp3_" << dtag << " = spirv.IAdd %W, %c3 : i32\n"
          << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %wp3_" << dtag << ", %c2 : i32, i32\n";
    }
    out << "      %nch_" << dtag << " = spirv.IMul %nc, %H : i32\n"
        << "      %tv_" << dtag << " = spirv.IMul %nch_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "      %tok_" << dtag << " = spirv.ULessThan %gidx, %tv_" << dtag << " : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %tok_" << dtag << ", ^go_" << dtag << ", ^dn_" << dtag << "\n"
        << "      ^go_" << dtag << ":\n"
        << "        %wb_" << dtag << " = spirv.UMod %gidx, %wblks_" << dtag << " : i32\n"
        << "        %t0_" << dtag << " = spirv.UDiv %gidx, %wblks_" << dtag << " : i32\n"
        << "        %ih_" << dtag << " = spirv.UMod %t0_" << dtag << ", %H : i32\n"
        << "        %nci_" << dtag << " = spirv.UDiv %t0_" << dtag << ", %H : i32\n"
        << "        %c_" << dtag << " = spirv.UMod %nci_" << dtag << ", %C : i32\n"
        << "        %wbase_" << dtag << " = spirv.IMul %c_" << dtag << ", %c_kk : i32\n"
        << "        %ihpr_" << dtag << " = spirv.IAdd %ih_" << dtag << ", %c_r : i32\n"
        << "        %khs_" << dtag << " = spirv.BitwiseAnd %ihpr_" << dtag << ", %c1 : i32\n"
        << "        spirv.Store \"Function\" %v_a0, %z_v4f : vector<4xf32>\n";
    if (vw == 8) {
      out << "        spirv.Store \"Function\" %v_a1, %z_v4f : vector<4xf32>\n";
    }
    if (!is_arb) {
      out << "        %hasl_" << dtag << " = spirv.INotEqual %wb_" << dtag << ", %c0 : i32\n"
          << "        %wbp1_" << dtag << " = spirv.IAdd %wb_" << dtag << ", %c1 : i32\n"
          << "        %hasr_" << dtag << " = spirv.ULessThan %wbp1_" << dtag << ", %wblks_" << dtag << " : i32\n"
          << "        %wbm1_" << dtag << " = spirv.ISub %wb_" << dtag << ", %c1 : i32\n"
          << "        %wbl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %wbm1_" << dtag << ", %wb_" << dtag << " : i1, i32\n"
          << "        %wbr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %wbp1_" << dtag << ", %wb_" << dtag << " : i1, i32\n"
          << "        %ncoh_" << dtag << " = spirv.IMul %nci_" << dtag << ", %oH : i32\n"
          << "        %ncohv_" << dtag << " = spirv.IMul %ncoh_" << dtag << ", %wblks_" << dtag << " : i32\n";
    } else {
      out << "        %ow0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c"
          << (vw == 8 ? 2 : 1) << " : i32, i32\n"
          << "        %iw0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c"
          << (vw == 8 ? 3 : 2) << " : i32, i32\n"
          << "        %onche_" << dtag << " = spirv.IMul %nci_" << dtag << ", %oHW : i32\n";
    }
    out << "        spirv.Store \"Function\" %v_kh, %khs_" << dtag << " : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khh_" << dtag << ":\n"
        << "          %kh_" << dtag << " = spirv.Load \"Function\" %v_kh : i32\n"
        << "          %khlt_" << dtag << " = spirv.ULessThan %kh_" << dtag << ", %c_k : i32\n"
        << "          spirv.BranchConditional %khlt_" << dtag << ", ^khb_" << dtag << ", ^khe_" << dtag << "\n"
        << "        ^khb_" << dtag << ":\n"
        << "          %oh2_" << dtag << " = spirv.ISub %ihpr_" << dtag << ", %kh_" << dtag << " : i32\n"
        << "          %oh_" << dtag << " = spirv.ShiftRightArithmetic %oh2_" << dtag << ", %c1 : i32, i32\n"
        << "          %hok_" << dtag << " = spirv.ULessThan %oh_" << dtag << ", %oH : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %hok_" << dtag << ", ^r_" << dtag << ", ^re_" << dtag << "\n"
        << "          ^r_" << dtag << ":\n"
        << "            %trow_" << dtag << " = spirv.IMul %kh_" << dtag << ", %c_k : i32\n";
    std::string gwin[8];
    if (mode_b == 0) {
      // f32 vw=4, vw_o=2: v2f core at wb, optional v2f left (K>=5) & right (all K)
      out << "            %hvw_" << dtag << " = spirv.IMul %oh_" << dtag << ", %wblks_" << dtag << " : i32\n"
          << "            %rb_" << dtag << " = spirv.IAdd %ncohv_" << dtag << ", %hvw_" << dtag << " : i32\n"
          << "            %rc_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb_" << dtag << " : i32\n"
          << "            %rr_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbr_" << dtag << " : i32\n"
          << "            %gpc_" << dtag << " = spirv.AccessChain %b2_v2f[%c0, %rc_" << dtag << "] : " << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
          << "            %gpr_" << dtag << " = spirv.AccessChain %b2_v2f[%c0, %rr_" << dtag << "] : " << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
          << "            %gvc_" << dtag << " = spirv.Load \"StorageBuffer\" %gpc_" << dtag << " : vector<2xf32>\n"
          << "            %gvrr_" << dtag << " = spirv.Load \"StorageBuffer\" %gpr_" << dtag << " : vector<2xf32>\n"
          << "            %gc0_" << dtag << " = spirv.CompositeExtract %gvc_" << dtag << "[0 : i32] : vector<2xf32>\n"
          << "            %gc1_" << dtag << " = spirv.CompositeExtract %gvc_" << dtag << "[1 : i32] : vector<2xf32>\n"
          << "            %gr0r_" << dtag << " = spirv.CompositeExtract %gvrr_" << dtag << "[0 : i32] : vector<2xf32>\n"
          << "            %gr0_" << dtag << " = spirv.Select %hasr_" << dtag << ", %gr0r_" << dtag << ", %z_f : i1, f32\n";
      if (bi_lh == 1) {
        out << "            %rl_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbl_" << dtag << " : i32\n"
            << "            %gpl_" << dtag << " = spirv.AccessChain %b2_v2f[%c0, %rl_" << dtag << "] : " << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
            << "            %gvlr_" << dtag << " = spirv.Load \"StorageBuffer\" %gpl_" << dtag << " : vector<2xf32>\n"
            << "            %gl0r_" << dtag << " = spirv.CompositeExtract %gvlr_" << dtag << "[1 : i32] : vector<2xf32>\n"
            << "            %gl0_" << dtag << " = spirv.Select %hasl_" << dtag << ", %gl0r_" << dtag << ", %z_f : i1, f32\n";
        gwin[0] = "%gl0_" + dtag;
      }
      gwin[bi_lh + 0] = "%gc0_" + dtag;
      gwin[bi_lh + 1] = "%gc1_" + dtag;
      gwin[bi_lh + 2] = "%gr0_" + dtag;
      if (bi_rh == 2) {
        out << "            %gr1r_" << dtag << " = spirv.CompositeExtract %gvrr_" << dtag << "[1 : i32] : vector<2xf32>\n"
            << "            %gr1_" << dtag << " = spirv.Select %hasr_" << dtag << ", %gr1r_" << dtag << ", %z_f : i1, f32\n";
        gwin[bi_lh + 3] = "%gr1_" + dtag;
      }
    } else if (mode_b == 1) {
      // 16b vw=8, vw_o=4: v2i core at wb, optional v2i left & right
      out << "            %hvw_" << dtag << " = spirv.IMul %oh_" << dtag << ", %wblks_" << dtag << " : i32\n"
          << "            %rb_" << dtag << " = spirv.IAdd %ncohv_" << dtag << ", %hvw_" << dtag << " : i32\n"
          << "            %rc_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb_" << dtag << " : i32\n"
          << "            %rr_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbr_" << dtag << " : i32\n"
          << "            %gpc_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rc_" << dtag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %gpr_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rr_" << dtag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %gvc_" << dtag << " = spirv.Load \"StorageBuffer\" %gpc_" << dtag << " : vector<2xi32>\n"
          << "            %gvrr_" << dtag << " = spirv.Load \"StorageBuffer\" %gpr_" << dtag << " : vector<2xi32>\n"
          << "            %gvr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %gvrr_" << dtag << ", %z_v2i : i1, vector<2xi32>\n";
      std::string cf[4], hr[2];
      emit_compact_p2_unpack_v2_16b(out, dtag + "_c", dt_mode, "%gvc_" + dtag, cf);
      b204::emit_halo_v2_16b_right(out, dtag + "_r", dt_mode, bi_rh, "%gvr_" + dtag, hr);
      if (bi_lh == 1) {
        out << "            %rl_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbl_" << dtag << " : i32\n"
            << "            %gpl_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %rl_" << dtag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            %gvlr_" << dtag << " = spirv.Load \"StorageBuffer\" %gpl_" << dtag << " : vector<2xi32>\n"
            << "            %gvl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %gvlr_" << dtag << ", %z_v2i : i1, vector<2xi32>\n";
        std::string hl[1];
        b204::emit_halo_v2_16b_left(out, dtag + "_l", dt_mode, 1, "%gvl_" + dtag, hl);
        gwin[0] = hl[0];
      }
      for (int e = 0; e < 4; ++e) gwin[bi_lh + e] = cf[e];
      for (int e = 0; e < bi_rh; ++e) gwin[bi_lh + 4 + e] = hr[e];
    } else if (mode_b == 2) {
      // 16b vw=4, vw_o=2: i32 core at wb, optional i32 left & right
      out << "            %hvw_" << dtag << " = spirv.IMul %oh_" << dtag << ", %wblks_" << dtag << " : i32\n"
          << "            %rb_" << dtag << " = spirv.IAdd %ncohv_" << dtag << ", %hvw_" << dtag << " : i32\n"
          << "            %rc_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wb_" << dtag << " : i32\n"
          << "            %rr_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbr_" << dtag << " : i32\n"
          << "            %gpc_" << dtag << " = spirv.AccessChain %b2_i32[%c0, %rc_" << dtag << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "            %gpr_" << dtag << " = spirv.AccessChain %b2_i32[%c0, %rr_" << dtag << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "            %gvc_" << dtag << " = spirv.Load \"StorageBuffer\" %gpc_" << dtag << " : i32\n"
          << "            %gvrr_" << dtag << " = spirv.Load \"StorageBuffer\" %gpr_" << dtag << " : i32\n"
          << "            %gvr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %gvrr_" << dtag << ", %c0 : i1, i32\n";
      std::string gc0, gc1, gr0, gr1;
      b205::emit_unpack_i32_pair_16b(out, dtag + "_c", dt_mode, "%gvc_" + dtag, gc0, gc1);
      b205::emit_unpack_i32_pair_16b(out, dtag + "_r", dt_mode, "%gvr_" + dtag, gr0, gr1);
      if (bi_lh == 1) {
        out << "            %rl_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %wbl_" << dtag << " : i32\n"
            << "            %gpl_" << dtag << " = spirv.AccessChain %b2_i32[%c0, %rl_" << dtag << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "            %gvlr_" << dtag << " = spirv.Load \"StorageBuffer\" %gpl_" << dtag << " : i32\n"
            << "            %gvl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %gvlr_" << dtag << ", %c0 : i1, i32\n";
        std::string dum0, gl0;
        b205::emit_unpack_i32_pair_16b(out, dtag + "_l", dt_mode, "%gvl_" + dtag, dum0, gl0);
        gwin[0] = gl0;
      }
      gwin[bi_lh + 0] = gc0;
      gwin[bi_lh + 1] = gc1;
      gwin[bi_lh + 2] = gr0;
      if (bi_rh == 2) gwin[bi_lh + 3] = gr1;
    } else {
      // Arbitrary guarded scalar grad_out loads
      out << "            %ohe_" << dtag << " = spirv.IMul %oh_" << dtag << ", %oW : i32\n"
          << "            %ore_" << dtag << " = spirv.IAdd %onche_" << dtag << ", %ohe_" << dtag << " : i32\n";
      for (int s = 0; s < gwin_len; ++s) {
        const int off = s - bi_lh;
        const std::string sp = dtag + "_g" + std::to_string(s);
        if (off < 0) {
          out << "            %oc_" << sp << " = spirv.Constant " << (-off) << " : i32\n"
              << "            %wc_" << sp << " = spirv.ISub %ow0_" << dtag << ", %oc_" << sp << " : i32\n";
        } else if (off == 0) {
          out << "            %wc_" << sp << " = spirv.IAdd %ow0_" << dtag << ", %c0 : i32\n";
        } else {
          out << "            %oc_" << sp << " = spirv.Constant " << off << " : i32\n"
              << "            %wc_" << sp << " = spirv.IAdd %ow0_" << dtag << ", %oc_" << sp << " : i32\n";
        }
        out << "            %wok_" << sp << " = spirv.ULessThan %wc_" << sp << ", %oW : i32\n"
            << "            %sw_" << sp << " = spirv.Select %wok_" << sp << ", %wc_" << sp << ", %c0 : i1, i32\n"
            << "            %ei_" << sp << " = spirv.IAdd %ore_" << dtag << ", %sw_" << sp << " : i32\n";
        emit_compact_p2_load_sc(out, sp, dt_mode, "%b2_f32", "%b2_i16", "%ei_" + sp, "%rv_" + sp);
        gwin[s] = "%gv_" + sp;
        out << "            " << gwin[s] << " = spirv.Select %wok_" << sp << ", %rv_" << sp << ", %z_f : i1, f32\n";
      }
    }
    // Load all K weights for row kh
    std::string w_ssa[7];
    for (int kw = 0; kw < K; ++kw) {
      const std::string wt = dtag + "_w" + std::to_string(kw);
      out << "            %ckw_" << wt << " = spirv.Constant " << kw << " : i32\n"
          << "            %tf_" << wt << " = spirv.IAdd %trow_" << dtag << ", %ckw_" << wt << " : i32\n"
          << "            %wi_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tf_" << wt << " : i32\n";
      w_ssa[kw] = "%wv_" + wt;
      emit_compact_p2_load_sc(out, wt, dt_mode, "%b3_f32", "%b3_i16", "%wi_" + wt, w_ssa[kw]);
    }
    const int nh = (vw == 8) ? 2 : 1;
    for (int h = 0; h < nh; ++h) {
      const char* avar = (h == 0) ? "%v_a0" : "%v_a1";
      const std::string hp = dtag + "_h" + std::to_string(h);
      out << "            %av_" << hp << " = spirv.Load \"Function\" " << avar << " : vector<4xf32>\n";
      std::string lanes[4];
      for (int lj = 0; lj < 4; ++lj) {
        const int j = h * 4 + lj;
        const std::string lp = hp + "_j" + std::to_string(lj);
        out << "            %a0_" << lp << " = spirv.CompositeExtract %av_" << hp << "[" << lj << " : i32] : vector<4xf32>\n";
        std::string cur = "%a0_" + lp;
        const int kw0 = (j + R) & 1;
        for (int kw = kw0; kw < K; kw += 2) {
          const int g = bi_lh + ((j + R - kw) >> 1);
          const std::string nxt = "%a_" + lp + "_k" + std::to_string(kw);
          out << "            " << nxt << " = spirv.GL.Fma " << w_ssa[kw] << ", " << gwin[g]
              << ", " << cur << " : f32\n";
          cur = nxt;
        }
        lanes[lj] = cur;
      }
      out << "            %anv_" << hp << " = spirv.CompositeConstruct " << lanes[0] << ", "
          << lanes[1] << ", " << lanes[2] << ", " << lanes[3]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            spirv.Store \"Function\" " << avar << ", %anv_" << hp << " : vector<4xf32>\n";
    }
    out << "            spirv.Branch ^re_" << dtag << "\n"
        << "          ^re_" << dtag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^khc_" << dtag << "\n"
        << "        ^khc_" << dtag << ":\n"
        << "          %khn_" << dtag << " = spirv.IAdd %kh_" << dtag << ", %c2 : i32\n"
        << "          spirv.Store \"Function\" %v_kh, %khn_" << dtag << " : i32\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khe_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
    if (mode_b == 0) {
      emit_compact_p2_store_v4(out, dtag, 0, "%gidx", "%v_a0", "%v_a0");
    } else if (mode_b == 1 || mode_b == 4) {
      emit_compact_p2_store_v4(out, dtag, dt_mode, "%gidx", "%v_a0", "%v_a1");
    } else if (mode_b == 2) {
      b204::emit_store_v2_16b(out, dtag, dt_mode, "%gidx", "%v_a0");
    } else {
      out << "        %inche_" << dtag << " = spirv.IMul %nci_" << dtag << ", %HW : i32\n"
          << "        %ihw_" << dtag << " = spirv.IMul %ih_" << dtag << ", %W : i32\n"
          << "        %ire_" << dtag << " = spirv.IAdd %inche_" << dtag << ", %ihw_" << dtag << " : i32\n"
          << "        %fv_" << dtag << " = spirv.Load \"Function\" %v_a0 : vector<4xf32>\n";
      for (int j = 0; j < 4; ++j) {
        const std::string jp = dtag + "_o" + std::to_string(j);
        out << "        %fe_" << jp << " = spirv.CompositeExtract %fv_" << dtag << "[" << j << " : i32] : vector<4xf32>\n"
            << "        %iw_" << jp << " = spirv.IAdd %iw0_" << dtag << ", %c" << j << " : i32\n"
            << "        %ii_" << jp << " = spirv.IAdd %ire_" << dtag << ", %iw_" << jp << " : i32\n";
        if (j == 0) {
          emit_compact_p2_store_sc(out, jp, dt_mode, "%ii_" + jp, "%fe_" + jp);
        } else {
          out << "        %ok_" << jp << " = spirv.ULessThan %iw_" << jp << ", %W : i32\n"
              << "        spirv.mlir.selection {\n"
              << "          spirv.BranchConditional %ok_" << jp << ", ^st_" << jp << ", ^ste_" << jp << "\n"
              << "        ^st_" << jp << ":\n";
          emit_compact_p2_store_sc(out, jp, dt_mode, "%ii_" + jp, "%fe_" + jp);
          out << "          spirv.Branch ^ste_" << jp << "\n"
              << "        ^ste_" << jp << ":\n"
              << "          spirv.mlir.merge\n"
              << "        }\n";
        }
      }
    }
    out << "        spirv.Branch ^dn_" << dtag << "\n"
        << "      ^dn_" << dtag << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  };

  // Top-level dispatch: ^mode_bwdin vs ^mode_fwd
  out << "    %ex2_ow4 = spirv.LogicalAnd %w_ex2, %ow_al4 : i1\n"
      << "    %ex2_ow2 = spirv.LogicalAnd %w_ex2, %ow_al2 : i1\n"
      << "    %ex2_w8 = spirv.LogicalAnd %w_ex2, %w_al8 : i1\n"
      << "    %ex2_w4 = spirv.LogicalAnd %w_ex2, %w_al4 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_bwd, ^mode_bwdin, ^mode_fwd\n"
      << "    ^mode_fwd:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %dt_f32, ^f_f32, ^f_16\n"
      << "      ^f_f32:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %ex2_ow4, ^ff32_v, ^ff32_a\n"
      << "        ^ff32_v:\n";
  emit_fwd_vec4("ff32v", 0);
  out << "          spirv.Branch ^ff32_d\n"
      << "        ^ff32_a:\n";
  emit_fwd_arb("ff32a", 0);
  out << "          spirv.Branch ^ff32_d\n"
      << "        ^ff32_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^f_dt_d\n"
      << "      ^f_16:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %ex2_ow4, ^f16_v4, ^f16_n4\n"
      << "        ^f16_v4:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^fbf_v4, ^ff16_v4\n"
      << "          ^fbf_v4:\n";
  emit_fwd_vec4("fbfv", 1);
  out << "            spirv.Branch ^f16_v4d\n"
      << "          ^ff16_v4:\n";
  emit_fwd_vec4("ff16v", 2);
  out << "            spirv.Branch ^f16_v4d\n"
      << "          ^f16_v4d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^f16_wd\n"
      << "        ^f16_n4:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ex2_ow2, ^f16_v2, ^f16_arb\n"
      << "          ^f16_v2:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^fbf_v2, ^ff16_v2\n"
      << "            ^fbf_v2:\n";
  emit_fwd_v2_16b("fbf2", 1);
  out << "              spirv.Branch ^f16_v2d\n"
      << "            ^ff16_v2:\n";
  emit_fwd_v2_16b("ff162", 2);
  out << "              spirv.Branch ^f16_v2d\n"
      << "            ^f16_v2d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^f16_n4d\n"
      << "          ^f16_arb:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^fbf_a, ^ff16_a\n"
      << "            ^fbf_a:\n";
  emit_fwd_arb("fbfa", 1);
  out << "              spirv.Branch ^f16_arbd\n"
      << "            ^ff16_a:\n";
  emit_fwd_arb("ff16a", 2);
  out << "              spirv.Branch ^f16_arbd\n"
      << "            ^f16_arbd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^f16_n4d\n"
      << "          ^f16_n4d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^f16_wd\n"
      << "        ^f16_wd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^f_dt_d\n"
      << "      ^f_dt_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^mode_d\n"
      << "    ^mode_bwdin:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %dt_f32, ^b_f32, ^b_16\n"
      << "      ^b_f32:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %ex2_w4, ^bf32_v, ^bf32_a\n"
      << "        ^bf32_v:\n";
  emit_bwdin("bf32v", 0, 0);
  out << "          spirv.Branch ^bf32_d\n"
      << "        ^bf32_a:\n";
  emit_bwdin("bf32a", 0, 3);
  out << "          spirv.Branch ^bf32_d\n"
      << "        ^bf32_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^b_dt_d\n"
      << "      ^b_16:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %w_al8, ^b16_8, ^b16_n8\n"
      << "        ^b16_8:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ex2_w8, ^b16_v8, ^b16_a8\n"
      << "          ^b16_v8:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^bbf_v8, ^bf16_v8\n"
      << "            ^bbf_v8:\n";
  emit_bwdin("bbf8", 1, 1);
  out << "              spirv.Branch ^b16_v8d\n"
      << "            ^bf16_v8:\n";
  emit_bwdin("bf168", 2, 1);
  out << "              spirv.Branch ^b16_v8d\n"
      << "            ^b16_v8d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b16_8d\n"
      << "          ^b16_a8:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^bbf_a8, ^bf16_a8\n"
      << "            ^bbf_a8:\n";
  emit_bwdin("bbfa8", 1, 4);
  out << "              spirv.Branch ^b16_a8d\n"
      << "            ^bf16_a8:\n";
  emit_bwdin("bf16a8", 2, 4);
  out << "              spirv.Branch ^b16_a8d\n"
      << "            ^b16_a8d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b16_8d\n"
      << "          ^b16_8d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b16_wd\n"
      << "        ^b16_n8:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ex2_w4, ^b16_v4, ^b16_arb\n"
      << "          ^b16_v4:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^bbf_v4, ^bf16_v4\n"
      << "            ^bbf_v4:\n";
  emit_bwdin("bbf4", 1, 2);
  out << "              spirv.Branch ^b16_v4d\n"
      << "            ^bf16_v4:\n";
  emit_bwdin("bf164", 2, 2);
  out << "              spirv.Branch ^b16_v4d\n"
      << "            ^b16_v4d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b16_n8d\n"
      << "          ^b16_arb:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^bbf_a, ^bf16_a\n"
      << "            ^bbf_a:\n";
  emit_bwdin("bbfa", 1, 3);
  out << "              spirv.Branch ^b16_arbd\n"
      << "            ^bf16_a:\n";
  emit_bwdin("bf16a", 2, 3);
  out << "              spirv.Branch ^b16_arbd\n"
      << "            ^b16_arbd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b16_n8d\n"
      << "          ^b16_n8d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b16_wd\n"
      << "        ^b16_wd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^b_dt_d\n"
      << "      ^b_dt_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^mode_d\n"
      << "    ^mode_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, @arg0_i32, @arg0_v2i, @arg0_v4f, @arg0_v4i, "
      << "@arg1_f32, @arg1_i16, "
      << "@arg2_f32, @arg2_i16, @arg2_i32, @arg2_v2f, @arg2_v2i, @arg2_v4f, @arg2_v4i, "
      << "@arg3_f32, @arg3_i16, @arg4, @arg5, @arg6, @arg7\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_b205_dwconv2d_s2_bwdwt_spirv_mlir(const compiler::Kernel& kernel, int K) {
  // Compact 7-param DepthwiseConv2d KxK s=2 p=K/2 d=1 dm=1 bwd_wt (0 atomics, <= 1024 B LDS):
  //   arg0 (W): grad_weight ([C,K,K])
  //   arg1 (R): input       ([N,C,H_in,W_in])
  //   arg2 (R): grad_out    ([N,C,H_out,W_out])
  //   arg3: flags    (bits[1:0]=dt 0=f32/1=bf16/2=f16)
  //   arg4: pack_nc  = (N<<16)|(C&0xFFFF)
  //   arg5: pack_hw  = (H_in<<16)|(W_in&0xFFFF)
  //   arg6: pack_ohw = (H_out<<16)|(W_out&0xFFFF)
  //   Supports ANY 1 <= N, C, H_in, W_in, H_out, W_out <= 65535; grid_x = C, LocalSize = (128, 1, 1).
  const int R = K / 2;
  const int KK = K * K;
  const int sh_elems = KK * 4;
  const int fwd_nwin = 7 + 2 * R;
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbI32Arr =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
  const char* const sbF32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV4F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbV4I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const std::string wgRed =
      "!spirv.ptr<!spirv.array<" + std::to_string(sh_elems) + " x f32>, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << sbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n";
  for (int t = 0; t < KK; ++t) {
    out << "    %v_dw" << t << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c_kk = spirv.Constant " << KK << " : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %z_v2i = spirv.Constant dense<0> : vector<2xi32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %tid_lt_kk = spirv.ULessThan %tid, %c_kk : i32\n"
      << "    %sh_ptr = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << sbV4F32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << sbV4I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << sbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << sbV4F32 << "\n";
  const char* const sn[4] = {"flags", "pack_nc", "pack_hw", "pack_ohw"};
  for (int i = 0; i < 4; ++i) {
    out << "    %p" << (3 + i) << " = spirv.mlir.addressof @arg" << (3 + i) << " : " << sbI32 << "\n"
        << "    %p" << (3 + i) << "_0 = spirv.AccessChain %p" << (3 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (3 + i) << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %N = spirv.ShiftRightLogical %pack_nc, %c16 : i32, i32\n"
      << "    %C = spirv.BitwiseAnd %pack_nc, %c_ffff : i32\n"
      << "    %H = spirv.ShiftRightLogical %pack_hw, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %pack_hw, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %pack_ohw, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %pack_ohw, %c_ffff : i32\n"
      << "    %HW = spirv.IMul %H, %W : i32\n"
      << "    %oHW = spirv.IMul %oH, %oW : i32\n"
      << "    %oW2 = spirv.ShiftLeftLogical %oW, %c1 : i32, i32\n"
      << "    %w_ex2 = spirv.IEqual %W, %oW2 : i32\n"
      << "    %ow_m4 = spirv.BitwiseAnd %oW, %c3 : i32\n"
      << "    %ow_al4 = spirv.IEqual %ow_m4, %c0 : i32\n"
      << "    %ow_m2 = spirv.BitwiseAnd %oW, %c1 : i32\n"
      << "    %ow_al2 = spirv.IEqual %ow_m2, %c0 : i32\n"
      << "    %ex2_ow4 = spirv.LogicalAnd %w_ex2, %ow_al4 : i1\n"
      << "    %ex2_ow2 = spirv.LogicalAnd %w_ex2, %ow_al2 : i1\n"
      << "    %cok = spirv.ULessThan %wid, %C : i32\n"
      << "    %hnz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %wnz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %ohnz = spirv.INotEqual %oH, %c0 : i32\n"
      << "    %ownz = spirv.INotEqual %oW, %c0 : i32\n"
      << "    %go0 = spirv.LogicalAnd %cok, %hnz : i1\n"
      << "    %go1 = spirv.LogicalAnd %wnz, %ohnz : i1\n"
      << "    %go2 = spirv.LogicalAnd %go0, %go1 : i1\n"
      << "    %go_c = spirv.LogicalAnd %go2, %ownz : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_c, ^go_all, ^end_all\n"
      << "    ^go_all:\n";
  for (int t = 0; t < KK; ++t) {
    out << "      spirv.Store \"Function\" %v_dw" << t << ", %z_f : f32\n";
  }

  // Vectorized bwdwt accumulator:
  //   mode_v=0 (f32, ex2_ow4): vw_o=4, grad_out v4f, input 2x v4f + halo
  //   mode_v=1 (16b, ex2_ow4): vw_o=4, grad_out v2i, input v4i + halo (112->56, 56->28!)
  //   mode_v=2 (16b, ex2_ow2): vw_o=2, grad_out i32, input v2i + halo (28->14!)
  auto emit_vec_acc = [&](const std::string& dtag, int dt_mode, int mode_v) {
    const int vw_o = (mode_v == 2) ? 2 : 4;
    const int vsh_o = (mode_v == 2) ? 1 : 2;
    out << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %oW, %c" << vsh_o << " : i32, i32\n"
        << "      %ohwv_" << dtag << " = spirv.IMul %oH, %wblks_" << dtag << " : i32\n"
        << "      %trb_" << dtag << " = spirv.IMul %N, %ohwv_" << dtag << " : i32\n"
        << "      %cohv_" << dtag << " = spirv.IMul %C, %ohwv_" << dtag << " : i32\n"
        << "      %cvg0_" << dtag << " = spirv.IMul %wid, %ohwv_" << dtag << " : i32\n";
    if (mode_v == 0) {
      out << "      %winv_" << dtag << " = spirv.ShiftLeftLogical %wblks_" << dtag << ", %c1 : i32, i32\n"
          << "      %ihwv_" << dtag << " = spirv.IMul %H, %winv_" << dtag << " : i32\n";
    } else {
      out << "      %ihwv_" << dtag << " = spirv.IMul %H, %wblks_" << dtag << " : i32\n";
    }
    out << "      %cihv_" << dtag << " = spirv.IMul %C, %ihwv_" << dtag << " : i32\n"
        << "      %cvi0_" << dtag << " = spirv.IMul %wid, %ihwv_" << dtag << " : i32\n"
        << "      spirv.Store \"Function\" %v_i, %tid : i32\n"
        << "      spirv.mlir.loop {\n"
        << "        spirv.Branch ^lh_" << dtag << "\n"
        << "      ^lh_" << dtag << ":\n"
        << "        %rb_" << dtag << " = spirv.Load \"Function\" %v_i : i32\n"
        << "        %rlt_" << dtag << " = spirv.ULessThan %rb_" << dtag << ", %trb_" << dtag << " : i32\n"
        << "        spirv.BranchConditional %rlt_" << dtag << ", ^lb_" << dtag << ", ^le_" << dtag << "\n"
        << "      ^lb_" << dtag << ":\n"
        << "        %n8_" << dtag << " = spirv.UDiv %rb_" << dtag << ", %ohwv_" << dtag << " : i32\n"
        << "        %n8m_" << dtag << " = spirv.IMul %n8_" << dtag << ", %ohwv_" << dtag << " : i32\n"
        << "        %rem_" << dtag << " = spirv.ISub %rb_" << dtag << ", %n8m_" << dtag << " : i32\n"
        << "        %oh_" << dtag << " = spirv.UDiv %rem_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "        %ohm_" << dtag << " = spirv.IMul %oh_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "        %wb_" << dtag << " = spirv.ISub %rem_" << dtag << ", %ohm_" << dtag << " : i32\n"
        << "        %oh2_" << dtag << " = spirv.ShiftLeftLogical %oh_" << dtag << ", %c1 : i32, i32\n"
        << "        %hasl_" << dtag << " = spirv.INotEqual %wb_" << dtag << ", %c0 : i32\n"
        << "        %wbp_" << dtag << " = spirv.IAdd %wb_" << dtag << ", %c1 : i32\n"
        << "        %hasr_" << dtag << " = spirv.ULessThan %wbp_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "        %ncg0_" << dtag << " = spirv.IMul %n8_" << dtag << ", %cohv_" << dtag << " : i32\n"
        << "        %ncg_" << dtag << " = spirv.IAdd %ncg0_" << dtag << ", %cvg0_" << dtag << " : i32\n"
        << "        %gi_" << dtag << " = spirv.IAdd %ncg_" << dtag << ", %rem_" << dtag << " : i32\n"
        << "        %nci0_" << dtag << " = spirv.IMul %n8_" << dtag << ", %cihv_" << dtag << " : i32\n"
        << "        %nci_" << dtag << " = spirv.IAdd %nci0_" << dtag << ", %cvi0_" << dtag << " : i32\n";
    std::string gf[4];
    if (mode_v == 0) {
      out << "        %wb2_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c1 : i32, i32\n"
          << "        %wb2p1_" << dtag << " = spirv.IAdd %wb2_" << dtag << ", %c1 : i32\n"
          << "        %wb2m1_" << dtag << " = spirv.ISub %wb2_" << dtag << ", %c1 : i32\n"
          << "        %wb2l_" << dtag << " = spirv.Select %hasl_" << dtag << ", %wb2m1_" << dtag << ", %wb2_" << dtag << " : i1, i32\n";
      if (K >= 5) {
        out << "        %wb2p2_" << dtag << " = spirv.IAdd %wb2_" << dtag << ", %c2 : i32\n"
            << "        %wb2r_" << dtag << " = spirv.Select %hasr_" << dtag << ", %wb2p2_" << dtag << ", %wb2_" << dtag << " : i1, i32\n";
      }
      out << "        %gp_" << dtag << " = spirv.AccessChain %b2_v4f[%c0, %gi_" << dtag << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "        %gv_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag << " : vector<4xf32>\n";
      for (int e = 0; e < 4; ++e) {
        gf[e] = "%gf_" + dtag + "_" + std::to_string(e);
        out << "        " << gf[e] << " = spirv.CompositeExtract %gv_" << dtag << "[" << e << " : i32] : vector<4xf32>\n";
      }
    } else if (mode_v == 1) {
      out << "        %wbm_" << dtag << " = spirv.ISub %wb_" << dtag << ", %c1 : i32\n"
          << "        %wbl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %wbm_" << dtag << ", %wb_" << dtag << " : i1, i32\n";
      if (K >= 5) {
        out << "        %wbr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %wbp_" << dtag << ", %wb_" << dtag << " : i1, i32\n";
      }
      out << "        %gp_" << dtag << " = spirv.AccessChain %b2_v2i[%c0, %gi_" << dtag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "        %gv_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag << " : vector<2xi32>\n";
      emit_compact_p2_unpack_v2_16b(out, dtag + "_g", dt_mode, "%gv_" + dtag, gf);
    } else {
      out << "        %wbm_" << dtag << " = spirv.ISub %wb_" << dtag << ", %c1 : i32\n"
          << "        %wbl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %wbm_" << dtag << ", %wb_" << dtag << " : i1, i32\n";
      if (K >= 5) {
        out << "        %wbr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %wbp_" << dtag << ", %wb_" << dtag << " : i1, i32\n";
      }
      out << "        %gp_" << dtag << " = spirv.AccessChain %b2_i32[%c0, %gi_" << dtag << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "        %gv_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag << " : i32\n";
      b205::emit_unpack_i32_pair_16b(out, dtag + "_g", dt_mode, "%gv_" + dtag, gf[0], gf[1]);
    }
    for (int kh = 0; kh < K; ++kh) {
      const std::string kp = dtag + "_k" + std::to_string(kh);
      const int dh = kh - R;
      if (dh < 0) {
        out << "        %dc_" << kp << " = spirv.Constant " << (-dh) << " : i32\n"
            << "        %ih_" << kp << " = spirv.ISub %oh2_" << dtag << ", %dc_" << kp << " : i32\n";
      } else if (dh == 0) {
        out << "        %ih_" << kp << " = spirv.IAdd %oh2_" << dtag << ", %c0 : i32\n";
      } else {
        out << "        %dc_" << kp << " = spirv.Constant " << dh << " : i32\n"
            << "        %ih_" << kp << " = spirv.IAdd %oh2_" << dtag << ", %dc_" << kp << " : i32\n";
      }
      out << "        %hok_" << kp << " = spirv.ULessThan %ih_" << kp << ", %H : i32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %hok_" << kp << ", ^r_" << kp << ", ^re_" << kp << "\n"
          << "        ^r_" << kp << ":\n";
      std::string win[13];
      if (mode_v == 0) {
        out << "          %hvw_" << kp << " = spirv.IMul %ih_" << kp << ", %winv_" << dtag << " : i32\n"
            << "          %rb_" << kp << " = spirv.IAdd %nci_" << dtag << ", %hvw_" << kp << " : i32\n"
            << "          %rc0_" << kp << " = spirv.IAdd %rb_" << kp << ", %wb2_" << dtag << " : i32\n"
            << "          %rc1_" << kp << " = spirv.IAdd %rb_" << kp << ", %wb2p1_" << dtag << " : i32\n"
            << "          %rl_" << kp << " = spirv.IAdd %rb_" << kp << ", %wb2l_" << dtag << " : i32\n"
            << "          %xp0_" << kp << " = spirv.AccessChain %b1_v4f[%c0, %rc0_" << kp << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "          %xp1_" << kp << " = spirv.AccessChain %b1_v4f[%c0, %rc1_" << kp << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "          %xpl_" << kp << " = spirv.AccessChain %b1_v4f[%c0, %rl_" << kp << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "          %xv0_" << kp << " = spirv.Load \"StorageBuffer\" %xp0_" << kp << " : vector<4xf32>\n"
            << "          %xv1_" << kp << " = spirv.Load \"StorageBuffer\" %xp1_" << kp << " : vector<4xf32>\n"
            << "          %xvlr_" << kp << " = spirv.Load \"StorageBuffer\" %xpl_" << kp << " : vector<4xf32>\n"
            << "          %xvl_" << kp << " = spirv.Select %hasl_" << dtag << ", %xvlr_" << kp << ", %z_v4f : i1, vector<4xf32>\n";
        for (int e = 0; e < R; ++e) {
          win[e] = "%wl_" + kp + "_" + std::to_string(e);
          out << "          " << win[e] << " = spirv.CompositeExtract %xvl_" << kp << "[" << (4 - R + e) << " : i32] : vector<4xf32>\n";
        }
        for (int e = 0; e < 4; ++e) {
          win[R + e] = "%wc0_" + kp + "_" + std::to_string(e);
          win[R + 4 + e] = "%wc1_" + kp + "_" + std::to_string(e);
          out << "          " << win[R + e] << " = spirv.CompositeExtract %xv0_" << kp << "[" << e << " : i32] : vector<4xf32>\n"
              << "          " << win[R + 4 + e] << " = spirv.CompositeExtract %xv1_" << kp << "[" << e << " : i32] : vector<4xf32>\n";
        }
        if (K >= 5) {
          out << "          %rr_" << kp << " = spirv.IAdd %rb_" << kp << ", %wb2r_" << dtag << " : i32\n"
              << "          %xpr_" << kp << " = spirv.AccessChain %b1_v4f[%c0, %rr_" << kp << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
              << "          %xvrr_" << kp << " = spirv.Load \"StorageBuffer\" %xpr_" << kp << " : vector<4xf32>\n"
              << "          %xvr_" << kp << " = spirv.Select %hasr_" << dtag << ", %xvrr_" << kp << ", %z_v4f : i1, vector<4xf32>\n";
          for (int e = 0; e < R - 1; ++e) {
            win[R + 8 + e] = "%wr_" + kp + "_" + std::to_string(e);
            out << "          " << win[R + 8 + e] << " = spirv.CompositeExtract %xvr_" << kp << "[" << e << " : i32] : vector<4xf32>\n";
          }
        }
      } else if (mode_v == 1) {
        out << "          %hvw_" << kp << " = spirv.IMul %ih_" << kp << ", %wblks_" << dtag << " : i32\n"
            << "          %rb_" << kp << " = spirv.IAdd %nci_" << dtag << ", %hvw_" << kp << " : i32\n"
            << "          %rc_" << kp << " = spirv.IAdd %rb_" << kp << ", %wb_" << dtag << " : i32\n"
            << "          %rl_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbl_" << dtag << " : i32\n"
            << "          %xpc_" << kp << " = spirv.AccessChain %b1_v4i[%c0, %rc_" << kp << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "          %xpl_" << kp << " = spirv.AccessChain %b1_v4i[%c0, %rl_" << kp << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "          %xvc_" << kp << " = spirv.Load \"StorageBuffer\" %xpc_" << kp << " : vector<4xi32>\n"
            << "          %xvlr_" << kp << " = spirv.Load \"StorageBuffer\" %xpl_" << kp << " : vector<4xi32>\n"
            << "          %xvl_" << kp << " = spirv.Select %hasl_" << dtag << ", %xvlr_" << kp << ", %z_v4i : i1, vector<4xi32>\n";
        std::string xf[8];
        emit_compact_p2_unpack_v4(out, kp + "_x", dt_mode, "%xvc_" + kp, xf);
        if (K == 3) {
          out << "          %hl3w_" << kp << " = spirv.CompositeExtract %xvl_" << kp << "[3 : i32] : vector<4xi32>\n";
          std::string dum0, hl0;
          b205::emit_unpack_i32_pair_16b(out, kp + "_hl3", dt_mode, "%hl3w_" + kp, dum0, hl0);
          win[0] = hl0;
        } else if (K == 5) {
          std::string hl[2];
          emit_compact_dw5_halo2_left(out, kp, dt_mode, "%xvl_" + kp, hl);
          win[0] = hl[0];
          win[1] = hl[1];
        } else {
          std::string hl[3];
          emit_compact_dw7_halo3_left(out, kp, dt_mode, "%xvl_" + kp, hl);
          win[0] = hl[0];
          win[1] = hl[1];
          win[2] = hl[2];
        }
        for (int e = 0; e < 8; ++e) win[R + e] = xf[e];
        if (K >= 5) {
          out << "          %rr_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbr_" << dtag << " : i32\n"
              << "          %xpr_" << kp << " = spirv.AccessChain %b1_v4i[%c0, %rr_" << kp << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
              << "          %xvrr_" << kp << " = spirv.Load \"StorageBuffer\" %xpr_" << kp << " : vector<4xi32>\n"
              << "          %xvr_" << kp << " = spirv.Select %hasr_" << dtag << ", %xvrr_" << kp << ", %z_v4i : i1, vector<4xi32>\n";
          std::string hr[2];
          emit_compact_dw5_halo2_right(out, kp, dt_mode, "%xvr_" + kp, hr);
          for (int e = 0; e < R - 1; ++e) win[R + 8 + e] = hr[e];
        }
      } else {
        // mode_v == 2: vw_o=2, input v2i (4 core elems) + left/right v2i halo
        out << "          %hvw_" << kp << " = spirv.IMul %ih_" << kp << ", %wblks_" << dtag << " : i32\n"
            << "          %rb_" << kp << " = spirv.IAdd %nci_" << dtag << ", %hvw_" << kp << " : i32\n"
            << "          %rc_" << kp << " = spirv.IAdd %rb_" << kp << ", %wb_" << dtag << " : i32\n"
            << "          %rl_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbl_" << dtag << " : i32\n"
            << "          %xpc_" << kp << " = spirv.AccessChain %b1_v2i[%c0, %rc_" << kp << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "          %xpl_" << kp << " = spirv.AccessChain %b1_v2i[%c0, %rl_" << kp << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "          %xvc_" << kp << " = spirv.Load \"StorageBuffer\" %xpc_" << kp << " : vector<2xi32>\n"
            << "          %xvlr_" << kp << " = spirv.Load \"StorageBuffer\" %xpl_" << kp << " : vector<2xi32>\n"
            << "          %xvl_" << kp << " = spirv.Select %hasl_" << dtag << ", %xvlr_" << kp << ", %z_v2i : i1, vector<2xi32>\n";
        std::string hl[3], xf[4], hr[2];
        b204::emit_halo_v2_16b_left(out, kp, dt_mode, R, "%xvl_" + kp, hl);
        emit_compact_p2_unpack_v2_16b(out, kp + "_x", dt_mode, "%xvc_" + kp, xf);
        for (int e = 0; e < R; ++e) win[e] = hl[e];
        for (int e = 0; e < 4; ++e) win[R + e] = xf[e];
        if (K >= 5) {
          out << "          %rr_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbr_" << dtag << " : i32\n"
              << "          %xpr_" << kp << " = spirv.AccessChain %b1_v2i[%c0, %rr_" << kp << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
              << "          %xvrr_" << kp << " = spirv.Load \"StorageBuffer\" %xpr_" << kp << " : vector<2xi32>\n"
              << "          %xvr_" << kp << " = spirv.Select %hasr_" << dtag << ", %xvrr_" << kp << ", %z_v2i : i1, vector<2xi32>\n";
          b204::emit_halo_v2_16b_right(out, kp, dt_mode, R - 1, "%xvr_" + kp, hr);
          for (int e = 0; e < R - 1; ++e) win[R + 4 + e] = hr[e];
        }
      }
      for (int kw = 0; kw < K; ++kw) {
        const int wi = kh * K + kw;
        const std::string wt = kp + "_kw" + std::to_string(kw);
        out << "          %aa0_" << wt << " = spirv.Load \"Function\" %v_dw" << wi << " : f32\n";
        std::string cur = "%aa0_" + wt;
        for (int e = 0; e < vw_o; ++e) {
          const std::string nxt = "%aa_" + wt + "_" + std::to_string(e);
          out << "          " << nxt << " = spirv.GL.Fma " << gf[e] << ", " << win[2 * e + kw]
              << ", " << cur << " : f32\n";
          cur = nxt;
        }
        out << "          spirv.Store \"Function\" %v_dw" << wi << ", " << cur << " : f32\n";
      }
      out << "          spirv.Branch ^re_" << kp << "\n"
          << "        ^re_" << kp << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    }
    out << "        spirv.Branch ^lc_" << dtag << "\n"
        << "      ^lc_" << dtag << ":\n"
        << "        %rbn_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %c128 : i32\n"
        << "        spirv.Store \"Function\" %v_i, %rbn_" << dtag << " : i32\n"
        << "        spirv.Branch ^lh_" << dtag << "\n"
        << "      ^le_" << dtag << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  };

  // Arbitrary (H_in, W_in, H_out, W_out) guarded 4-output-px accumulator
  auto emit_arb_acc = [&](const std::string& dtag, bool is_f32) {
    out << "      %owp3_" << dtag << " = spirv.IAdd %oW, %c3 : i32\n"
        << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %owp3_" << dtag << ", %c2 : i32, i32\n"
        << "      %ohwv_" << dtag << " = spirv.IMul %oH, %wblks_" << dtag << " : i32\n"
        << "      %trb_" << dtag << " = spirv.IMul %N, %ohwv_" << dtag << " : i32\n"
        << "      %cohe_" << dtag << " = spirv.IMul %C, %oHW : i32\n"
        << "      %cego_" << dtag << " = spirv.IMul %wid, %oHW : i32\n"
        << "      %cihe_" << dtag << " = spirv.IMul %C, %HW : i32\n"
        << "      %cein_" << dtag << " = spirv.IMul %wid, %HW : i32\n"
        << "      spirv.Store \"Function\" %v_i, %tid : i32\n"
        << "      spirv.mlir.loop {\n"
        << "        spirv.Branch ^lh_" << dtag << "\n"
        << "      ^lh_" << dtag << ":\n"
        << "        %rb_" << dtag << " = spirv.Load \"Function\" %v_i : i32\n"
        << "        %rlt_" << dtag << " = spirv.ULessThan %rb_" << dtag << ", %trb_" << dtag << " : i32\n"
        << "        spirv.BranchConditional %rlt_" << dtag << ", ^lb_" << dtag << ", ^le_" << dtag << "\n"
        << "      ^lb_" << dtag << ":\n"
        << "        %n8_" << dtag << " = spirv.UDiv %rb_" << dtag << ", %ohwv_" << dtag << " : i32\n"
        << "        %n8m_" << dtag << " = spirv.IMul %n8_" << dtag << ", %ohwv_" << dtag << " : i32\n"
        << "        %rem_" << dtag << " = spirv.ISub %rb_" << dtag << ", %n8m_" << dtag << " : i32\n"
        << "        %oh_" << dtag << " = spirv.UDiv %rem_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "        %ohm_" << dtag << " = spirv.IMul %oh_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "        %wb_" << dtag << " = spirv.ISub %rem_" << dtag << ", %ohm_" << dtag << " : i32\n"
        << "        %ow0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c2 : i32, i32\n"
        << "        %iw0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c3 : i32, i32\n"
        << "        %oh2_" << dtag << " = spirv.ShiftLeftLogical %oh_" << dtag << ", %c1 : i32, i32\n"
        << "        %ncg0_" << dtag << " = spirv.IMul %n8_" << dtag << ", %cohe_" << dtag << " : i32\n"
        << "        %ncg_" << dtag << " = spirv.IAdd %ncg0_" << dtag << ", %cego_" << dtag << " : i32\n"
        << "        %ohe_" << dtag << " = spirv.IMul %oh_" << dtag << ", %oW : i32\n"
        << "        %gore_" << dtag << " = spirv.IAdd %ncg_" << dtag << ", %ohe_" << dtag << " : i32\n"
        << "        %nci0_" << dtag << " = spirv.IMul %n8_" << dtag << ", %cihe_" << dtag << " : i32\n"
        << "        %nci_" << dtag << " = spirv.IAdd %nci0_" << dtag << ", %cein_" << dtag << " : i32\n";
    std::string gf[4];
    for (int j = 0; j < 4; ++j) {
      const std::string gp = dtag + "_g" + std::to_string(j);
      out << "        %gw_" << gp << " = spirv.IAdd %ow0_" << dtag << ", %c" << j << " : i32\n"
          << "        %gok_" << gp << " = spirv.ULessThan %gw_" << gp << ", %oW : i32\n"
          << "        %gsw_" << gp << " = spirv.Select %gok_" << gp << ", %gw_" << gp << ", %c0 : i1, i32\n"
          << "        %gei_" << gp << " = spirv.IAdd %gore_" << dtag << ", %gsw_" << gp << " : i32\n";
      if (is_f32) {
        emit_compact_p2_load_sc(out, gp, 0, "%b2_f32", "%b2_i16", "%gei_" + gp, "%grv_" + gp);
      } else {
        b204::emit_load_sc_16b_dyn(out, gp, "%b2_i16", "%gei_" + gp, "%grv_" + gp);
      }
      gf[j] = "%gf_" + gp;
      out << "        " << gf[j] << " = spirv.Select %gok_" << gp << ", %grv_" << gp << ", %z_f : i1, f32\n";
    }
    for (int kh = 0; kh < K; ++kh) {
      const std::string kp = dtag + "_k" + std::to_string(kh);
      const int dh = kh - R;
      if (dh < 0) {
        out << "        %dc_" << kp << " = spirv.Constant " << (-dh) << " : i32\n"
            << "        %ih_" << kp << " = spirv.ISub %oh2_" << dtag << ", %dc_" << kp << " : i32\n";
      } else if (dh == 0) {
        out << "        %ih_" << kp << " = spirv.IAdd %oh2_" << dtag << ", %c0 : i32\n";
      } else {
        out << "        %dc_" << kp << " = spirv.Constant " << dh << " : i32\n"
            << "        %ih_" << kp << " = spirv.IAdd %oh2_" << dtag << ", %dc_" << kp << " : i32\n";
      }
      out << "        %hok_" << kp << " = spirv.ULessThan %ih_" << kp << ", %H : i32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %hok_" << kp << ", ^r_" << kp << ", ^re_" << kp << "\n"
          << "        ^r_" << kp << ":\n"
          << "          %he0_" << kp << " = spirv.IMul %ih_" << kp << ", %W : i32\n"
          << "          %re_" << kp << " = spirv.IAdd %nci_" << dtag << ", %he0_" << kp << " : i32\n";
      std::string win[13];
      for (int s = 0; s < fwd_nwin; ++s) {
        const int off = s - R;
        const std::string sp = kp + "_s" + std::to_string(s);
        if (off < 0) {
          out << "          %oc_" << sp << " = spirv.Constant " << (-off) << " : i32\n"
              << "          %wc_" << sp << " = spirv.ISub %iw0_" << dtag << ", %oc_" << sp << " : i32\n";
        } else if (off == 0) {
          out << "          %wc_" << sp << " = spirv.IAdd %iw0_" << dtag << ", %c0 : i32\n";
        } else {
          out << "          %oc_" << sp << " = spirv.Constant " << off << " : i32\n"
              << "          %wc_" << sp << " = spirv.IAdd %iw0_" << dtag << ", %oc_" << sp << " : i32\n";
        }
        out << "          %wok_" << sp << " = spirv.ULessThan %wc_" << sp << ", %W : i32\n"
            << "          %sw_" << sp << " = spirv.Select %wok_" << sp << ", %wc_" << sp << ", %c0 : i1, i32\n"
            << "          %ei_" << sp << " = spirv.IAdd %re_" << kp << ", %sw_" << sp << " : i32\n";
        if (is_f32) {
          emit_compact_p2_load_sc(out, sp, 0, "%b1_f32", "%b1_i16", "%ei_" + sp, "%rv_" + sp);
        } else {
          b204::emit_load_sc_16b_dyn(out, sp, "%b1_i16", "%ei_" + sp, "%rv_" + sp);
        }
        win[s] = "%wv_" + sp;
        out << "          " << win[s] << " = spirv.Select %wok_" << sp << ", %rv_" << sp << ", %z_f : i1, f32\n";
      }
      for (int kw = 0; kw < K; ++kw) {
        const int wi = kh * K + kw;
        const std::string wt = kp + "_kw" + std::to_string(kw);
        out << "          %aa0_" << wt << " = spirv.Load \"Function\" %v_dw" << wi << " : f32\n";
        std::string cur = "%aa0_" + wt;
        for (int e = 0; e < 4; ++e) {
          const std::string nxt = "%aa_" + wt + "_" + std::to_string(e);
          out << "          " << nxt << " = spirv.GL.Fma " << gf[e] << ", " << win[2 * e + kw]
              << ", " << cur << " : f32\n";
          cur = nxt;
        }
        out << "          spirv.Store \"Function\" %v_dw" << wi << ", " << cur << " : f32\n";
      }
      out << "          spirv.Branch ^re_" << kp << "\n"
          << "        ^re_" << kp << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    }
    out << "        spirv.Branch ^lc_" << dtag << "\n"
        << "      ^lc_" << dtag << ":\n"
        << "        %rbn_" << dtag << " = spirv.IAdd %rb_" << dtag << ", %c128 : i32\n"
        << "        spirv.Store \"Function\" %v_i, %rbn_" << dtag << " : i32\n"
        << "        spirv.Branch ^lh_" << dtag << "\n"
        << "      ^le_" << dtag << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  };

  out << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %dt_f32, ^dt_f32, ^dt_16\n"
      << "      ^dt_f32:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %ex2_ow4, ^f32_v4, ^f32_arb\n"
      << "        ^f32_v4:\n";
  emit_vec_acc("f32", 0, 0);
  out << "          spirv.Branch ^f32_wd\n"
      << "        ^f32_arb:\n";
  emit_arb_acc("f32a", true);
  out << "          spirv.Branch ^f32_wd\n"
      << "        ^f32_wd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^dt_d\n"
      << "      ^dt_16:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %ex2_ow4, ^b16_v4, ^b16_n4\n"
      << "        ^b16_v4:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^bf_v4, ^f16_v4\n"
      << "          ^bf_v4:\n";
  emit_vec_acc("bf", 1, 1);
  out << "            spirv.Branch ^b16_v4d\n"
      << "          ^f16_v4:\n";
  emit_vec_acc("f16", 2, 1);
  out << "            spirv.Branch ^b16_v4d\n"
      << "          ^b16_v4d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b16_wd\n"
      << "        ^b16_n4:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ex2_ow2, ^b16_v2, ^b16_arb\n"
      << "          ^b16_v2:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^bf_v2, ^f16_v2\n"
      << "            ^bf_v2:\n";
  emit_vec_acc("bf2", 1, 2);
  out << "              spirv.Branch ^b16_v2d\n"
      << "            ^f16_v2:\n";
  emit_vec_acc("f162", 2, 2);
  out << "              spirv.Branch ^b16_v2d\n"
      << "            ^b16_v2d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b16_n4d\n"
      << "          ^b16_arb:\n";
  emit_arb_acc("b16a", false);
  out << "            spirv.Branch ^b16_n4d\n"
      << "          ^b16_n4d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b16_wd\n"
      << "        ^b16_wd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^dt_d\n"
      << "      ^dt_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n";

  // Single deduplicated Wave32 ShuffleXor + 4-warp LDS reduction + store epilogue!
  out << "      %dwb = spirv.IMul %wid, %c_kk : i32\n";
  for (int t = 0; t < KK; ++t) {
    const std::string tt = "r" + std::to_string(t);
    out << "      %r0_" << tt << " = spirv.Load \"Function\" %v_dw" << t << " : f32\n"
        << "      %x16_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %r0_" << tt << ", %c16 : f32, i32\n"
        << "      %a16_" << tt << " = spirv.FAdd %r0_" << tt << ", %x16_" << tt << " : f32\n"
        << "      %x8_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %a16_" << tt << ", %c8 : f32, i32\n"
        << "      %a8_" << tt << " = spirv.FAdd %a16_" << tt << ", %x8_" << tt << " : f32\n"
        << "      %x4_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %a8_" << tt << ", %c4 : f32, i32\n"
        << "      %a4_" << tt << " = spirv.FAdd %a8_" << tt << ", %x4_" << tt << " : f32\n"
        << "      %x2_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %a4_" << tt << ", %c2 : f32, i32\n"
        << "      %a2_" << tt << " = spirv.FAdd %a4_" << tt << ", %x2_" << tt << " : f32\n"
        << "      %x1_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %a2_" << tt << ", %c1 : f32, i32\n"
        << "      %tot_" << tt << " = spirv.FAdd %a2_" << tt << ", %x1_" << tt << " : f32\n";
  }
  out << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %lane0, ^shw, ^shwe\n"
      << "      ^shw:\n";
  for (int t = 0; t < KK; ++t) {
    const std::string tt = "r" + std::to_string(t);
    out << "        %ct_" << tt << " = spirv.Constant " << (t * 4) << " : i32\n"
        << "        %si_" << tt << " = spirv.IAdd %ct_" << tt << ", %warp : i32\n"
        << "        %sp_" << tt << " = spirv.AccessChain %sh_ptr[%si_" << tt << "] : " << wgRed
        << ", i32 -> " << pWgF32 << "\n"
        << "        spirv.Store \"Workgroup\" %sp_" << tt << ", %tot_" << tt << " : f32\n";
  }
  out << "        spirv.Branch ^shwe\n"
      << "      ^shwe:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %tid_lt_kk, ^st_all, ^st_alle\n"
      << "      ^st_all:\n"
      << "        %stb = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n";
  for (int w = 0; w < 4; ++w) {
    out << "        %wi_w" << w << " = spirv.IAdd %stb, %c" << w << " : i32\n"
        << "        %rp_w" << w << " = spirv.AccessChain %sh_ptr[%wi_w" << w << "] : " << wgRed
        << ", i32 -> " << pWgF32 << "\n"
        << "        %rv_w" << w << " = spirv.Load \"Workgroup\" %rp_w" << w << " : f32\n";
  }
  out << "        %s01 = spirv.FAdd %rv_w0, %rv_w1 : f32\n"
      << "        %s23 = spirv.FAdd %rv_w2, %rv_w3 : f32\n"
      << "        %fin = spirv.FAdd %s01, %s23 : f32\n"
      << "        %oi = spirv.IAdd %dwb, %tid : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^sto_f32, ^sto_16\n"
      << "        ^sto_f32:\n";
  emit_compact_p2_store_sc(out, "ep_f32", 0, "%oi", "%fin");
  out << "          spirv.Branch ^sto_d\n"
      << "        ^sto_16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^sto_bf, ^sto_f16\n"
      << "          ^sto_bf:\n";
  emit_compact_p2_store_sc(out, "ep_bf", 1, "%oi", "%fin");
  out << "            spirv.Branch ^sto_16d\n"
      << "          ^sto_f16:\n";
  emit_compact_p2_store_sc(out, "ep_f16", 2, "%oi", "%fin");
  out << "            spirv.Branch ^sto_16d\n"
      << "          ^sto_16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sto_d\n"
      << "        ^sto_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^st_alle\n"
      << "      ^st_alle:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^end_all\n"
      << "    ^end_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shRed, "
      << "@arg0_f32, @arg0_i16, "
      << "@arg1_f32, @arg1_i16, @arg1_v2i, @arg1_v4f, @arg1_v4i, "
      << "@arg2_f32, @arg2_i16, @arg2_i32, @arg2_v2i, @arg2_v4f, "
      << "@arg3, @arg4, @arg5, @arg6\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
