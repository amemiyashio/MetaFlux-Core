// Batch 204 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//   1. build_b204_general_topk_spirv_mlir: ABI-compatible Mode 0 TopK/Sort/Argsort/KthValue/Median
//      with 0-LDS register bitonic sort for N<=64 (^fast32 + ^fast64) and cooperative 128-thread
//      in-LDS bitonic sort in EXACTLY 8 KB LDS (2048 x i32 -> 16 SG/SIMD full RDNA3 occupancy,
//      ZERO regression on K=1 amax/amin!):
//        - f32/bf16/f16/i32 (!dt_i64): 64 < N <= 1024 (shKey[0..1023] + shIdx[0..1023])
//        - i64 (dt_i64):               64 < N <= 512  (shKey[0..511]=hi, shKey[512..1023]=lo,
//                                                      shIdx[0..511]=idx; N>512 -> ^mmf_slow)
//      Uses Wave32 ShuffleXor for st=1..16 and direct global writeout on final stage!
//   2. build_b204_dwconv2d_fwd_bwdin_spirv_mlir / build_b204_dwconv2d_bwdwt_spirv_mlir:
//      Multi-tier width support for K in {3, 5, 7} DepthwiseConv2d s=1 p=K/2 d=1 dm=1:
//        - f32:      W % 4 == 0 -> vec4 (16B); arbitrary W -> 4-px/thread scalar-guarded (0 OOB)
//        - f16/bf16: W % 8 == 0 -> vec8 (v4i, 16B, 0 regression on 56x56);
//                    W % 4 == 0 -> vec4 (v2i, 8B, unlocks 28x28);
//                    W % 2 == 0 -> u32  (2-elem packed, 4B, accelerates 14x14 by +7%..+25%);
//                    arbitrary odd W -> 4-px/thread scalar-guarded (2B, 0 OOB, unlocks 7x7).
//      Exact fwd_bwdin grid_x contract for callers (B205 W3):
//        wblks = (dt == 0) ? ((W + 3) >> 2) : (((W & 7) == 0) ? (W >> 3) : ((W + 3) >> 2));
//        grid_x = (N * C * H * wblks + 127) / 128;   (bwdwt remains grid_x = C, unchanged!)
//      Required pointer alignment for src/dst (and input/grad_out in bwdwt):
//        f32:      16B when W % 4 == 0, else 4B;
//        f16/bf16: 16B when W % 8 == 0, 8B when W % 4 == 0, 4B when W % 2 == 0, else 2B.

namespace b204 {

inline void emit_store_v2_16b(std::ostringstream& out, const std::string& tag, int dt_mode,
                              const std::string& vidx, const std::string& a0_var) {
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  out << "          %sv0_" << tag << " = spirv.Load \"Function\" " << a0_var
      << " : vector<4xf32>\n";
  for (int j = 0; j < 4; ++j) {
    out << "          %fe_" << tag << "_" << j << " = spirv.CompositeExtract %sv0_" << tag << "["
        << j << " : i32] : vector<4xf32>\n";
  }
  if (dt_mode == 1) {
    for (int j = 0; j < 4; ++j) {
      out << "          %fb_" << tag << "_" << j << " = spirv.Bitcast %fe_" << tag << "_" << j
          << " : f32 to i32\n"
          << "          %fs_" << tag << "_" << j << " = spirv.ShiftRightLogical %fb_" << tag << "_"
          << j << ", %c16 : i32, i32\n"
          << "          %fl_" << tag << "_" << j << " = spirv.BitwiseAnd %fs_" << tag << "_" << j
          << ", %c1 : i32\n"
          << "          %fa_" << tag << "_" << j << " = spirv.IAdd %fl_" << tag << "_" << j
          << ", %c_7fff : i32\n"
          << "          %fm_" << tag << "_" << j << " = spirv.IAdd %fb_" << tag << "_" << j
          << ", %fa_" << tag << "_" << j << " : i32\n"
          << "          %fr_" << tag << "_" << j << " = spirv.ShiftRightLogical %fm_" << tag << "_"
          << j << ", %c16 : i32, i32\n";
    }
    out << "          %fh1_" << tag << " = spirv.ShiftLeftLogical %fr_" << tag
        << "_1, %c16 : i32, i32\n"
        << "          %pk0_" << tag << " = spirv.BitwiseOr %fr_" << tag << "_0, %fh1_" << tag
        << " : i32\n"
        << "          %fh3_" << tag << " = spirv.ShiftLeftLogical %fr_" << tag
        << "_3, %c16 : i32, i32\n"
        << "          %pk1_" << tag << " = spirv.BitwiseOr %fr_" << tag << "_2, %fh3_" << tag
        << " : i32\n";
  } else {
    out << "          %pf0_" << tag << " = spirv.CompositeConstruct %fe_" << tag << "_0, %fe_"
        << tag << "_1 : (f32, f32) -> vector<2xf32>\n"
        << "          %ph0_" << tag << " = spirv.FConvert %pf0_" << tag
        << " : vector<2xf32> to vector<2xf16>\n"
        << "          %pk0_" << tag << " = spirv.Bitcast %ph0_" << tag
        << " : vector<2xf16> to i32\n"
        << "          %pf1_" << tag << " = spirv.CompositeConstruct %fe_" << tag << "_2, %fe_"
        << tag << "_3 : (f32, f32) -> vector<2xf32>\n"
        << "          %ph1_" << tag << " = spirv.FConvert %pf1_" << tag
        << " : vector<2xf32> to vector<2xf16>\n"
        << "          %pk1_" << tag << " = spirv.Bitcast %ph1_" << tag
        << " : vector<2xf16> to i32\n";
  }
  out << "          %ov_" << tag << " = spirv.CompositeConstruct %pk0_" << tag << ", %pk1_" << tag
      << " : (i32, i32) -> vector<2xi32>\n"
      << "          %dp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, " << vidx << "] : "
      << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp_" << tag << ", %ov_" << tag
      << " : vector<2xi32>\n";
}

inline void emit_halo_v2_16b_left(std::ostringstream& out, const std::string& tag, int dt_mode,
                                  int halo, const std::string& vssa, std::string* out_hl) {
  for (int e = 0; e < halo; ++e) out_hl[e] = "%hl2_" + tag + "_" + std::to_string(e);
  if (halo == 3) {
    out << "          %hl2w0_" << tag << " = spirv.CompositeExtract " << vssa
        << "[0 : i32] : vector<2xi32>\n";
  }
  out << "          %hl2w1_" << tag << " = spirv.CompositeExtract " << vssa
      << "[1 : i32] : vector<2xi32>\n";
  if (dt_mode == 1) {
    if (halo == 1) {
      out << "          %hl2b0_" << tag << " = spirv.BitwiseAnd %hl2w1_" << tag
          << ", %c_hi16 : i32\n"
          << "          " << out_hl[0] << " = spirv.Bitcast %hl2b0_" << tag << " : i32 to f32\n";
    } else if (halo == 2) {
      out << "          %hl2b0_" << tag << " = spirv.ShiftLeftLogical %hl2w1_" << tag
          << ", %c16 : i32, i32\n"
          << "          %hl2b1_" << tag << " = spirv.BitwiseAnd %hl2w1_" << tag
          << ", %c_hi16 : i32\n"
          << "          " << out_hl[0] << " = spirv.Bitcast %hl2b0_" << tag << " : i32 to f32\n"
          << "          " << out_hl[1] << " = spirv.Bitcast %hl2b1_" << tag << " : i32 to f32\n";
    } else {
      out << "          %hl2b0_" << tag << " = spirv.BitwiseAnd %hl2w0_" << tag
          << ", %c_hi16 : i32\n"
          << "          %hl2b1_" << tag << " = spirv.ShiftLeftLogical %hl2w1_" << tag
          << ", %c16 : i32, i32\n"
          << "          %hl2b2_" << tag << " = spirv.BitwiseAnd %hl2w1_" << tag
          << ", %c_hi16 : i32\n"
          << "          " << out_hl[0] << " = spirv.Bitcast %hl2b0_" << tag << " : i32 to f32\n"
          << "          " << out_hl[1] << " = spirv.Bitcast %hl2b1_" << tag << " : i32 to f32\n"
          << "          " << out_hl[2] << " = spirv.Bitcast %hl2b2_" << tag << " : i32 to f32\n";
    }
  } else {
    if (halo == 3) {
      out << "          %hl2h0_" << tag << " = spirv.Bitcast %hl2w0_" << tag
          << " : i32 to vector<2xf16>\n"
          << "          %hl2f0_" << tag << " = spirv.FConvert %hl2h0_" << tag
          << " : vector<2xf16> to vector<2xf32>\n"
          << "          " << out_hl[0] << " = spirv.CompositeExtract %hl2f0_" << tag
          << "[1 : i32] : vector<2xf32>\n";
    }
    out << "          %hl2h1_" << tag << " = spirv.Bitcast %hl2w1_" << tag
        << " : i32 to vector<2xf16>\n"
        << "          %hl2f1_" << tag << " = spirv.FConvert %hl2h1_" << tag
        << " : vector<2xf16> to vector<2xf32>\n";
    if (halo == 1) {
      out << "          " << out_hl[0] << " = spirv.CompositeExtract %hl2f1_" << tag
          << "[1 : i32] : vector<2xf32>\n";
    } else if (halo == 2) {
      out << "          " << out_hl[0] << " = spirv.CompositeExtract %hl2f1_" << tag
          << "[0 : i32] : vector<2xf32>\n"
          << "          " << out_hl[1] << " = spirv.CompositeExtract %hl2f1_" << tag
          << "[1 : i32] : vector<2xf32>\n";
    } else {
      out << "          " << out_hl[1] << " = spirv.CompositeExtract %hl2f1_" << tag
          << "[0 : i32] : vector<2xf32>\n"
          << "          " << out_hl[2] << " = spirv.CompositeExtract %hl2f1_" << tag
          << "[1 : i32] : vector<2xf32>\n";
    }
  }
}

inline void emit_halo_v2_16b_right(std::ostringstream& out, const std::string& tag, int dt_mode,
                                   int halo, const std::string& vssa, std::string* out_hr) {
  for (int e = 0; e < halo; ++e) out_hr[e] = "%hr2_" + tag + "_" + std::to_string(e);
  out << "          %hr2w0_" << tag << " = spirv.CompositeExtract " << vssa
      << "[0 : i32] : vector<2xi32>\n";
  if (halo == 3) {
    out << "          %hr2w1_" << tag << " = spirv.CompositeExtract " << vssa
        << "[1 : i32] : vector<2xi32>\n";
  }
  if (dt_mode == 1) {
    if (halo == 1) {
      out << "          %hr2b0_" << tag << " = spirv.ShiftLeftLogical %hr2w0_" << tag
          << ", %c16 : i32, i32\n"
          << "          " << out_hr[0] << " = spirv.Bitcast %hr2b0_" << tag << " : i32 to f32\n";
    } else if (halo == 2) {
      out << "          %hr2b0_" << tag << " = spirv.ShiftLeftLogical %hr2w0_" << tag
          << ", %c16 : i32, i32\n"
          << "          %hr2b1_" << tag << " = spirv.BitwiseAnd %hr2w0_" << tag
          << ", %c_hi16 : i32\n"
          << "          " << out_hr[0] << " = spirv.Bitcast %hr2b0_" << tag << " : i32 to f32\n"
          << "          " << out_hr[1] << " = spirv.Bitcast %hr2b1_" << tag << " : i32 to f32\n";
    } else {
      out << "          %hr2b0_" << tag << " = spirv.ShiftLeftLogical %hr2w0_" << tag
          << ", %c16 : i32, i32\n"
          << "          %hr2b1_" << tag << " = spirv.BitwiseAnd %hr2w0_" << tag
          << ", %c_hi16 : i32\n"
          << "          %hr2b2_" << tag << " = spirv.ShiftLeftLogical %hr2w1_" << tag
          << ", %c16 : i32, i32\n"
          << "          " << out_hr[0] << " = spirv.Bitcast %hr2b0_" << tag << " : i32 to f32\n"
          << "          " << out_hr[1] << " = spirv.Bitcast %hr2b1_" << tag << " : i32 to f32\n"
          << "          " << out_hr[2] << " = spirv.Bitcast %hr2b2_" << tag << " : i32 to f32\n";
    }
  } else {
    out << "          %hr2h0_" << tag << " = spirv.Bitcast %hr2w0_" << tag
        << " : i32 to vector<2xf16>\n"
        << "          %hr2f0_" << tag << " = spirv.FConvert %hr2h0_" << tag
        << " : vector<2xf16> to vector<2xf32>\n";
    if (halo == 1) {
      out << "          " << out_hr[0] << " = spirv.CompositeExtract %hr2f0_" << tag
          << "[0 : i32] : vector<2xf32>\n";
    } else if (halo == 2) {
      out << "          " << out_hr[0] << " = spirv.CompositeExtract %hr2f0_" << tag
          << "[0 : i32] : vector<2xf32>\n"
          << "          " << out_hr[1] << " = spirv.CompositeExtract %hr2f0_" << tag
          << "[1 : i32] : vector<2xf32>\n";
    } else {
      out << "          " << out_hr[0] << " = spirv.CompositeExtract %hr2f0_" << tag
          << "[0 : i32] : vector<2xf32>\n"
          << "          " << out_hr[1] << " = spirv.CompositeExtract %hr2f0_" << tag
          << "[1 : i32] : vector<2xf32>\n"
          << "          %hr2h1_" << tag << " = spirv.Bitcast %hr2w1_" << tag
          << " : i32 to vector<2xf16>\n"
          << "          %hr2f1_" << tag << " = spirv.FConvert %hr2h1_" << tag
          << " : vector<2xf16> to vector<2xf32>\n"
          << "          " << out_hr[2] << " = spirv.CompositeExtract %hr2f1_" << tag
          << "[0 : i32] : vector<2xf32>\n";
    }
  }
}

inline void emit_load_sc_16b_dyn(std::ostringstream& out, const std::string& tag,
                                 const char* bi16, const std::string& eidx,
                                 const std::string& dst) {
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  out << "          %lp_" << tag << " = spirv.AccessChain " << bi16 << "[%c0, " << eidx
      << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "          %l16_" << tag << " = spirv.Load \"StorageBuffer\" %lp_" << tag << " : i16\n"
      << "          %lu_" << tag << " = spirv.UConvert %l16_" << tag << " : i16 to i32\n"
      << "          %ls_" << tag << " = spirv.ShiftLeftLogical %lu_" << tag << ", %c16 : i32, i32\n"
      << "          %lbf_" << tag << " = spirv.Bitcast %ls_" << tag << " : i32 to f32\n"
      << "          %lh_" << tag << " = spirv.Bitcast %l16_" << tag << " : i16 to f16\n"
      << "          %lf_" << tag << " = spirv.FConvert %lh_" << tag << " : f16 to f32\n"
      << "          " << dst << " = spirv.Select %dt_bf, %lbf_" << tag << ", %lf_" << tag
      << " : i1, f32\n";
}

inline void emit_unpack_i32_pair_16b(std::ostringstream& out, const std::string& tag, int dt_mode,
                                     const std::string& w_ssa, std::string& out_f0,
                                     std::string& out_f1) {
  out_f0 = "%up2_" + tag + "_0";
  out_f1 = "%up2_" + tag + "_1";
  if (dt_mode == 1) {
    out << "          %upb0_" << tag << " = spirv.ShiftLeftLogical " << w_ssa << ", %c16 : i32, i32\n"
        << "          %upb1_" << tag << " = spirv.BitwiseAnd " << w_ssa << ", %c_hi16 : i32\n"
        << "          " << out_f0 << " = spirv.Bitcast %upb0_" << tag << " : i32 to f32\n"
        << "          " << out_f1 << " = spirv.Bitcast %upb1_" << tag << " : i32 to f32\n";
  } else if (dt_mode == 2) {
    out << "          %uph_" << tag << " = spirv.Bitcast " << w_ssa << " : i32 to vector<2xf16>\n"
        << "          %upf_" << tag << " = spirv.FConvert %uph_" << tag << " : vector<2xf16> to vector<2xf32>\n"
        << "          " << out_f0 << " = spirv.CompositeExtract %upf_" << tag << "[0 : i32] : vector<2xf32>\n"
        << "          " << out_f1 << " = spirv.CompositeExtract %upf_" << tag << "[1 : i32] : vector<2xf32>\n";
  } else {
    out << "          %upb0_" << tag << " = spirv.ShiftLeftLogical " << w_ssa << ", %c16 : i32, i32\n"
        << "          %upb1_" << tag << " = spirv.BitwiseAnd " << w_ssa << ", %c_hi16 : i32\n"
        << "          %upbf0_" << tag << " = spirv.Bitcast %upb0_" << tag << " : i32 to f32\n"
        << "          %upbf1_" << tag << " = spirv.Bitcast %upb1_" << tag << " : i32 to f32\n"
        << "          %uph_" << tag << " = spirv.Bitcast " << w_ssa << " : i32 to vector<2xf16>\n"
        << "          %upf_" << tag << " = spirv.FConvert %uph_" << tag << " : vector<2xf16> to vector<2xf32>\n"
        << "          %uphf0_" << tag << " = spirv.CompositeExtract %upf_" << tag << "[0 : i32] : vector<2xf32>\n"
        << "          %uphf1_" << tag << " = spirv.CompositeExtract %upf_" << tag << "[1 : i32] : vector<2xf32>\n"
        << "          " << out_f0 << " = spirv.Select %dt_bf, %upbf0_" << tag << ", %uphf0_" << tag << " : i1, f32\n"
        << "          " << out_f1 << " = spirv.Select %dt_bf, %upbf1_" << tag << ", %uphf1_" << tag << " : i1, f32\n";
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

}  // namespace b204

namespace b205 {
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
                             std::string&)>& emit_w32_merge);
}  // namespace b205

// =============================================================================
// Task 1: metaflux_general_topk with Exact 8 KB (16 SG/SIMD!) In-LDS Sort
// =============================================================================
std::string build_b204_general_topk_spirv_mlir(const compiler::Kernel& kernel) {
  // Direct SPIR-V 1.6 Wave32 / Cooperative WG TopK & Sort (8192 B LDS -> 16 SG/SIMD full occupancy!):
  //   16-Param ABI (3 BufferU32 + 13 ScalarU32) — 100% compatible with existing callers!
  //     Mode 0 dispatch: grid_x = ceil(total_rows / 4), LocalSize = (128, 1, 1)
  //       - N <= 32:                  ^fast32 (1 Wave32/row, 0 LDS touches, 15 ShuffleXor)
  //       - 32 < N <= 64 (eff_k > 1): ^fast64 (1 Wave32/row, 0 LDS touches, 2 elem/lane bitonic)
  //       - 64 < N <= 1024 (!dt_i64) or 64 < N <= 512 (dt_i64) with (K > 1 || median_mode):
  //           ^m0_lds_coop (cooperative 128-thread WG bitonic sort in EXACTLY 8,192 B LDS:
  //           @shKey[1024] + @shIdx[1024]; dt_i64 splits @shKey into [0..511]=hi, [512..1023]=lo;
  //           median_mode pre-reduces 4-wave NaN stats in @shKey[0..7] with 0 extra LDS bytes!)
  //       - K == 1 (aligned float amax/amin): ^mmf_fast (vectorized vec4, 16 SG/SIMD, 0 regression!)
  //       - K == 1 (argmax/argmin/int) or N > max_lds_n: ^mmf_slow (iterative Wave32 scan)
  //     Mode 1 dispatch: global bitonic compare-exchange step (unchanged).
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbI32Arr = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV4F = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbV4I = "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wg1024 = "!spirv.ptr<!spirv.array<1024 x i32>, Workgroup>";
  const char* const pWgI32 = "!spirv.ptr<i32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, GroupNonUniformBallot, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shKey : " << wg1024 << "\n"
      << "  spirv.GlobalVariable @shIdx : " << wg1024 << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) : " << sbV4F << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) : " << sbV4I << "\n";
  for (std::size_t i = 3U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_key = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_key_lo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bk = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bkl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bk1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bkl1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bi1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pk = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pkl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sz = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_st = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_c = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ek = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_mnan = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_mnidx = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ncnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_fnan = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_macc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mnan_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_base = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bcnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_thk = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_thf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_thi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_thok = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_rk0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rk1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rk2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rk3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ri0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ri1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ri2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ri3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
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
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c96 = spirv.Constant 96 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c_sign = spirv.Constant -2147483648 : i32\n"
      << "    %c_abs = spirv.Constant 2147483647 : i32\n"
      << "    %c_inf = spirv.Constant 2139095040 : i32\n"
      << "    %c_ninf = spirv.Constant -8388608 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_qnan = spirv.Constant 2143289344 : i32\n"
      << "    %c_nan_key = spirv.Constant -4194304 : i32\n"
      << "    %c_qnan_bf16 = spirv.Constant 32704 : i16\n"
      << "    %c_qnan_f16 = spirv.Constant 32256 : i16\n"
      << "    %false_b = spirv.Constant false\n"
      << "    %true_b = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %sg_raw = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %sg_id = spirv.GroupNonUniformShuffle <Subgroup> %sg_raw, %c0 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %lsh1 = spirv.ShiftLeftLogical %c1, %lane : i32, i32\n"
      << "    %lt_lane_mask = spirv.ISub %lsh1, %c1 : i32\n"
      << "    %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %sh_key = spirv.mlir.addressof @shKey : " << wg1024 << "\n"
      << "    %sh_idx = spirv.mlir.addressof @shIdx : " << wg1024 << "\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << sbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << sbI32Arr << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << sbI32Arr << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2 : " << sbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << sbI32Arr << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << sbV4F << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << sbV4I << "\n";
  const char* const s_names[13] = {
      "total_rows", "flags", "N", "K", "inner", "src_outer_stride",
      "dst_outer_stride", "bitonic_k", "bitonic_j", "pad0", "pad1", "pad2", "pad3"};
  for (std::size_t si = 0U; si < 13U; ++si) {
    const std::size_t ai = 3U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << sbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_safe_nz = [&](const char* name, const char* in_ssa) {
    out << "    %z_" << name << " = spirv.IEqual " << in_ssa << ", %c0 : i32\n"
        << "    %" << name << " = spirv.Select %z_" << name << ", %c1, " << in_ssa << " : i1, i32\n";
  };

  auto emit_load_key = [&](const std::string& pfx, const char* bf32, const char* bi16,
                           const char* bi32, const std::string& off_ssa,
                           const std::string& out_khi_ssa, const std::string& out_klo_ssa) {
    out << "          spirv.Store \"Function\" %v_key_lo, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_i64, ^lk_i64_" << pfx << ", ^lk_n64_" << pfx << "\n"
        << "          ^lk_i64_" << pfx << ":\n"
        << "            %lk64_2_" << pfx << " = spirv.ShiftLeftLogical " << off_ssa << ", %c1 : i32, i32\n"
        << "            %lk64_2h_" << pfx << " = spirv.IAdd %lk64_2_" << pfx << ", %c1 : i32\n"
        << "            %lk64_pl_" << pfx << " = spirv.AccessChain " << bi32 << "[%c0, %lk64_2_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %lk64_ph_" << pfx << " = spirv.AccessChain " << bi32 << "[%c0, %lk64_2h_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %lk64_vl_" << pfx << " = spirv.Load \"StorageBuffer\" %lk64_pl_" << pfx << " : i32\n"
        << "            %lk64_vh_" << pfx << " = spirv.Load \"StorageBuffer\" %lk64_ph_" << pfx << " : i32\n"
        << "            %lk64_kh_" << pfx << " = spirv.BitwiseXor %lk64_vh_" << pfx << ", %c_sign : i32\n"
        << "            spirv.Store \"Function\" %v_key, %lk64_kh_" << pfx << " : i32\n"
        << "            spirv.Store \"Function\" %v_key_lo, %lk64_vl_" << pfx << " : i32\n"
        << "            spirv.Branch ^lk_64d_" << pfx << "\n"
        << "          ^lk_n64_" << pfx << ":\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_i32, ^lk_i32_" << pfx << ", ^lk_flt_" << pfx << "\n"
        << "          ^lk_i32_" << pfx << ":\n"
        << "            %lkp_" << pfx << " = spirv.AccessChain " << bi32 << "[%c0, " << off_ssa
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %lkv_" << pfx << " = spirv.Load \"StorageBuffer\" %lkp_" << pfx << " : i32\n"
        << "            %lkk_" << pfx << " = spirv.BitwiseXor %lkv_" << pfx << ", %c_sign : i32\n"
        << "            spirv.Store \"Function\" %v_key, %lkk_" << pfx << " : i32\n"
        << "            spirv.Branch ^lk_d_" << pfx << "\n"
        << "          ^lk_flt_" << pfx << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^lk_f32_" << pfx << ", ^lk_f16_" << pfx << "\n"
        << "            ^lk_f32_" << pfx << ":\n"
        << "              %lfp_" << pfx << " = spirv.AccessChain " << bf32 << "[%c0, " << off_ssa
        << "] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lfv_" << pfx << " = spirv.Load \"StorageBuffer\" %lfp_" << pfx << " : f32\n"
        << "              %lfu_" << pfx << " = spirv.Bitcast %lfv_" << pfx << " : f32 to i32\n"
        << "              spirv.Store \"Function\" %v_key, %lfu_" << pfx << " : i32\n"
        << "              spirv.Branch ^lk_fd_" << pfx << "\n"
        << "            ^lk_f16_" << pfx << ":\n"
        << "              %lhp_" << pfx << " = spirv.AccessChain " << bi16 << "[%c0, " << off_ssa
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lhr_" << pfx << " = spirv.Load \"StorageBuffer\" %lhp_" << pfx << " : i16\n"
        << "              %lhu_" << pfx << " = spirv.UConvert %lhr_" << pfx << " : i16 to i32\n"
        << "              %lbi_" << pfx << " = spirv.ShiftLeftLogical %lhu_" << pfx << ", %c16 : i32, i32\n"
        << "              %lhf_" << pfx << " = spirv.Bitcast %lhr_" << pfx << " : i16 to f16\n"
        << "              %lh3_" << pfx << " = spirv.FConvert %lhf_" << pfx << " : f16 to f32\n"
        << "              %lhi_" << pfx << " = spirv.Bitcast %lh3_" << pfx << " : f32 to i32\n"
        << "              %lsu_" << pfx << " = spirv.Select %dt_bf, %lbi_" << pfx << ", %lhi_" << pfx << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_key, %lsu_" << pfx << " : i32\n"
        << "              spirv.Branch ^lk_fd_" << pfx << "\n"
        << "            ^lk_fd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %ku0_" << pfx << " = spirv.Load \"Function\" %v_key : i32\n"
        << "            %kn0_" << pfx << " = spirv.IEqual %ku0_" << pfx << ", %c_sign : i32\n"
        << "            %ku1_" << pfx << " = spirv.Select %kn0_" << pfx << ", %c0, %ku0_" << pfx << " : i1, i32\n"
        << "            %kau_" << pfx << " = spirv.BitwiseAnd %ku1_" << pfx << ", %c_abs : i32\n"
        << "            %knan_" << pfx << " = spirv.UGreaterThan %kau_" << pfx << ", %c_inf : i32\n"
        << "            %ku2_" << pfx << " = spirv.Select %knan_" << pfx << ", %c_qnan, %ku1_" << pfx << " : i1, i32\n"
        << "            %kneg_" << pfx << " = spirv.SLessThan %ku2_" << pfx << ", %c0 : i32\n"
        << "            %kxn_" << pfx << " = spirv.BitwiseXor %ku2_" << pfx << ", %c_m1 : i32\n"
        << "            %kxp_" << pfx << " = spirv.BitwiseXor %ku2_" << pfx << ", %c_sign : i32\n"
        << "            %kfin0_" << pfx << " = spirv.Select %kneg_" << pfx << ", %kxn_" << pfx << ", %kxp_" << pfx << " : i1, i32\n"
        << "            %knan_m_" << pfx << " = spirv.LogicalAnd %knan_" << pfx << ", %nan_is_min_key : i1\n"
        << "            %kfin_" << pfx << " = spirv.Select %knan_m_" << pfx << ", %c0, %kfin0_" << pfx << " : i1, i32\n"
        << "            spirv.Store \"Function\" %v_key, %kfin_" << pfx << " : i32\n"
        << "            spirv.Branch ^lk_d_" << pfx << "\n"
        << "          ^lk_d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "            spirv.Branch ^lk_64d_" << pfx << "\n"
        << "          ^lk_64d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          " << out_khi_ssa << " = spirv.Load \"Function\" %v_key : i32\n"
        << "          " << out_klo_ssa << " = spirv.Load \"Function\" %v_key_lo : i32\n";
  };

  auto emit_better = [&](const std::string& pfx, const std::string& kAh, const std::string& kAl,
                         const std::string& iA, const std::string& kBh, const std::string& kBl,
                         const std::string& iB, const std::string& out_b) {
    out << "          %bhgt_" << pfx << " = spirv.UGreaterThan " << kAh << ", " << kBh << " : i32\n"
        << "          %bhlt_" << pfx << " = spirv.ULessThan " << kAh << ", " << kBh << " : i32\n"
        << "          %bheq_" << pfx << " = spirv.IEqual " << kAh << ", " << kBh << " : i32\n"
        << "          %blgt_" << pfx << " = spirv.UGreaterThan " << kAl << ", " << kBl << " : i32\n"
        << "          %bllt_" << pfx << " = spirv.ULessThan " << kAl << ", " << kBl << " : i32\n"
        << "          %bleq_" << pfx << " = spirv.IEqual " << kAl << ", " << kBl << " : i32\n"
        << "          %bgt0_" << pfx << " = spirv.LogicalAnd %bheq_" << pfx << ", %blgt_" << pfx << " : i1\n"
        << "          %bgt_" << pfx << " = spirv.LogicalOr %bhgt_" << pfx << ", %bgt0_" << pfx << " : i1\n"
        << "          %blt0_" << pfx << " = spirv.LogicalAnd %bheq_" << pfx << ", %bllt_" << pfx << " : i1\n"
        << "          %blt_" << pfx << " = spirv.LogicalOr %bhlt_" << pfx << ", %blt0_" << pfx << " : i1\n"
        << "          %bkp_" << pfx << " = spirv.Select %largest, %bgt_" << pfx << ", %blt_" << pfx << " : i1, i1\n"
        << "          %beq_" << pfx << " = spirv.LogicalAnd %bheq_" << pfx << ", %bleq_" << pfx << " : i1\n"
        << "          %bil_" << pfx << " = spirv.ULessThan " << iA << ", " << iB << " : i32\n"
        << "          %btb_" << pfx << " = spirv.LogicalAnd %beq_" << pfx << ", %bil_" << pfx << " : i1\n"
        << "          " << out_b << " = spirv.LogicalOr %bkp_" << pfx << ", %btb_" << pfx << " : i1\n";
  };

  auto emit_better32 = [&](const std::string& pfx, const std::string& kA, const std::string& iA,
                           const std::string& kB, const std::string& iB, const std::string& out_b) {
    out << "          %b3gt_" << pfx << " = spirv.UGreaterThan " << kA << ", " << kB << " : i32\n"
        << "          %b3lt_" << pfx << " = spirv.ULessThan " << kA << ", " << kB << " : i32\n"
        << "          %b3eq_" << pfx << " = spirv.IEqual " << kA << ", " << kB << " : i32\n"
        << "          %b3kp_" << pfx << " = spirv.Select %largest, %b3gt_" << pfx << ", %b3lt_" << pfx << " : i1, i1\n"
        << "          %b3il_" << pfx << " = spirv.ULessThan " << iA << ", " << iB << " : i32\n"
        << "          %b3tb_" << pfx << " = spirv.LogicalAnd %b3eq_" << pfx << ", %b3il_" << pfx << " : i1\n"
        << "          " << out_b << " = spirv.LogicalOr %b3kp_" << pfx << ", %b3tb_" << pfx << " : i1\n";
  };

  auto emit_copy_out = [&](const std::string& pfx, const std::string& src_off,
                           const std::string& dst_off, const std::string& idx_ssa) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %write_val, ^cwv_" << pfx << ", ^cwvd_" << pfx << "\n"
        << "          ^cwv_" << pfx << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_i64, ^co64_" << pfx << ", ^con64_" << pfx << "\n"
        << "            ^co64_" << pfx << ":\n"
        << "              %cs64_2_" << pfx << " = spirv.ShiftLeftLogical " << src_off << ", %c1 : i32, i32\n"
        << "              %cs64_2h_" << pfx << " = spirv.IAdd %cs64_2_" << pfx << ", %c1 : i32\n"
        << "              %cd64_2_" << pfx << " = spirv.ShiftLeftLogical " << dst_off << ", %c1 : i32, i32\n"
        << "              %cd64_2h_" << pfx << " = spirv.IAdd %cd64_2_" << pfx << ", %c1 : i32\n"
        << "              %cs64_l_" << pfx << " = spirv.AccessChain %b2_i32[%c0, %cs64_2_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %cs64_h_" << pfx << " = spirv.AccessChain %b2_i32[%c0, %cs64_2h_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %cd64_l_" << pfx << " = spirv.AccessChain %b0_i32[%c0, %cd64_2_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %cd64_h_" << pfx << " = spirv.AccessChain %b0_i32[%c0, %cd64_2h_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %cv64_l_" << pfx << " = spirv.Load \"StorageBuffer\" %cs64_l_" << pfx << " : i32\n"
        << "              %cv64_h_" << pfx << " = spirv.Load \"StorageBuffer\" %cs64_h_" << pfx << " : i32\n"
        << "              spirv.Store \"StorageBuffer\" %cd64_l_" << pfx << ", %cv64_l_" << pfx << " : i32\n"
        << "              spirv.Store \"StorageBuffer\" %cd64_h_" << pfx << ", %cv64_h_" << pfx << " : i32\n"
        << "              spirv.Branch ^co64d_" << pfx << "\n"
        << "            ^con64_" << pfx << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_32b, ^co32_" << pfx << ", ^co16_" << pfx << "\n"
        << "            ^co32_" << pfx << ":\n"
        << "              %cs32_" << pfx << " = spirv.AccessChain %b2_i32[%c0, " << src_off
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %cd32_" << pfx << " = spirv.AccessChain %b0_i32[%c0, " << dst_off
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %cv32_" << pfx << " = spirv.Load \"StorageBuffer\" %cs32_" << pfx << " : i32\n"
        << "              spirv.Store \"StorageBuffer\" %cd32_" << pfx << ", %cv32_" << pfx << " : i32\n"
        << "              spirv.Branch ^cod_" << pfx << "\n"
        << "            ^co16_" << pfx << ":\n"
        << "              %cs16_" << pfx << " = spirv.AccessChain %b2_i16[%c0, " << src_off
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %cd16_" << pfx << " = spirv.AccessChain %b0_i16[%c0, " << dst_off
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %cv16_" << pfx << " = spirv.Load \"StorageBuffer\" %cs16_" << pfx << " : i16\n"
        << "              spirv.Store \"StorageBuffer\" %cd16_" << pfx << ", %cv16_" << pfx << " : i16\n"
        << "              spirv.Branch ^cod_" << pfx << "\n"
        << "            ^cod_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "              spirv.Branch ^co64d_" << pfx << "\n"
        << "            ^co64d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^cwvd_" << pfx << "\n"
        << "          ^cwvd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %write_idx, ^cwi_" << pfx << ", ^cwid_" << pfx << "\n"
        << "          ^cwi_" << pfx << ":\n"
        << "            %ci2_" << pfx << " = spirv.ShiftLeftLogical " << dst_off << ", %c1 : i32, i32\n"
        << "            %ci2h_" << pfx << " = spirv.IAdd %ci2_" << pfx << ", %c1 : i32\n"
        << "            %cil_" << pfx << " = spirv.AccessChain %b1_i32[%c0, %ci2_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %cih_" << pfx << " = spirv.AccessChain %b1_i32[%c0, %ci2h_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %cil_" << pfx << ", " << idx_ssa << " : i32\n"
        << "            spirv.Store \"StorageBuffer\" %cih_" << pfx << ", %c0 : i32\n"
        << "            spirv.Branch ^cwid_" << pfx << "\n"
        << "          ^cwid_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  auto emit_w32_merge = [&](const std::string& pfx, bool is_i64, const std::string& dfwd_ssa,
                            const std::string& in_k, const std::string& in_kl,
                            const std::string& in_i, std::string& out_k, std::string& out_kl,
                            std::string& out_i) {
    const char* const stc[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string ck = in_k, ckl = in_kl, ci = in_i;
    for (int s = 0; s < 5; ++s) {
      const std::string sp = pfx + "_m" + std::to_string(s);
      out << "          %pk_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ck << ", "
          << stc[s] << " : i32, i32\n";
      if (is_i64) {
        out << "          %pkl_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ckl
            << ", " << stc[s] << " : i32, i32\n";
      }
      out << "          %pi_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ci << ", "
          << stc[s] << " : i32, i32\n"
          << "          %as_" << sp << " = spirv.BitwiseAnd %lane, " << stc[s] << " : i32\n"
          << "          %up_" << sp << " = spirv.INotEqual %as_" << sp << ", %c0 : i32\n"
          << "          %wb_" << sp << " = spirv.LogicalNotEqual " << dfwd_ssa << ", %up_" << sp
          << " : i1\n";
      if (is_i64) {
        emit_better(sp, ck, ckl, ci, "%pk_" + sp, "%pkl_" + sp, "%pi_" + sp, "%mb_" + sp);
      } else {
        emit_better32(sp, ck, ci, "%pk_" + sp, "%pi_" + sp, "%mb_" + sp);
      }
      out << "          %km_" << sp << " = spirv.LogicalEqual %wb_" << sp << ", %mb_" << sp << " : i1\n"
          << "          %nk_" << sp << " = spirv.Select %km_" << sp << ", " << ck << ", %pk_" << sp
          << " : i1, i32\n";
      if (is_i64) {
        out << "          %nkl_" << sp << " = spirv.Select %km_" << sp << ", " << ckl << ", %pkl_"
            << sp << " : i1, i32\n";
        ckl = "%nkl_" + sp;
      }
      out << "          %ni_" << sp << " = spirv.Select %km_" << sp << ", " << ci << ", %pi_" << sp
          << " : i1, i32\n";
      ck = "%nk_" + sp;
      ci = "%ni_" + sp;
    }
    out_k = ck;
    out_kl = ckl;
    out_i = ci;
  };

  auto emit_w32_sort = [&](const std::string& pfx, bool is_i64, const std::string& dfwd32_ssa,
                           const std::string& in_k, const std::string& in_kl,
                           const std::string& in_i, std::string& out_k, std::string& out_kl,
                           std::string& out_i) {
    std::string ck = in_k, ckl = in_kl, ci = in_i;
    int step = 0;
    for (int sz = 2; sz <= 32; sz <<= 1) {
      std::string dfwd = dfwd32_ssa;
      if (sz < 32) {
        const char* szc = (sz == 2) ? "%c2" : (sz == 4) ? "%c4" : (sz == 8) ? "%c8" : "%c16";
        dfwd = "%df_" + pfx + "_" + std::to_string(sz);
        out << "          %asz_" << pfx << "_" << sz << " = spirv.BitwiseAnd %lane, " << szc << " : i32\n"
            << "          " << dfwd << " = spirv.IEqual %asz_" << pfx << "_" << sz << ", %c0 : i32\n";
      }
      for (int st = sz >> 1; st >= 1; st >>= 1) {
        const char* stc = (st == 1) ? "%c1" : (st == 2) ? "%c2" : (st == 4) ? "%c4"
                        : (st == 8) ? "%c8" : "%c16";
        const std::string sp = pfx + "_s" + std::to_string(step++);
        out << "          %pk_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ck
            << ", " << stc << " : i32, i32\n";
        if (is_i64) {
          out << "          %pkl_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ckl
              << ", " << stc << " : i32, i32\n";
        }
        out << "          %pi_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ci
            << ", " << stc << " : i32, i32\n"
            << "          %as_" << sp << " = spirv.BitwiseAnd %lane, " << stc << " : i32\n"
            << "          %up_" << sp << " = spirv.INotEqual %as_" << sp << ", %c0 : i32\n"
            << "          %wb_" << sp << " = spirv.LogicalNotEqual " << dfwd << ", %up_" << sp
            << " : i1\n";
        if (is_i64) {
          emit_better(sp, ck, ckl, ci, "%pk_" + sp, "%pkl_" + sp, "%pi_" + sp, "%mb_" + sp);
        } else {
          emit_better32(sp, ck, ci, "%pk_" + sp, "%pi_" + sp, "%mb_" + sp);
        }
        out << "          %km_" << sp << " = spirv.LogicalEqual %wb_" << sp << ", %mb_" << sp << " : i1\n"
            << "          %nk_" << sp << " = spirv.Select %km_" << sp << ", " << ck << ", %pk_" << sp
            << " : i1, i32\n";
        if (is_i64) {
          out << "          %nkl_" << sp << " = spirv.Select %km_" << sp << ", " << ckl << ", %pkl_"
              << sp << " : i1, i32\n";
          ckl = "%nkl_" + sp;
        }
        out << "          %ni_" << sp << " = spirv.Select %km_" << sp << ", " << ci << ", %pi_" << sp
            << " : i1, i32\n";
        ck = "%nk_" + sp;
        ci = "%ni_" + sp;
      }
    }
    out_k = ck;
    out_kl = ckl;
    out_i = ci;
  };

  auto emit_write_med_nan = [&](const std::string& pfx, const std::string& dbase_ssa,
                                const std::string& idx_ssa) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %write_val, ^mn_wv_" << pfx << ", ^mn_wvd_" << pfx << "\n"
        << "            ^mn_wv_" << pfx << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_32b, ^mn_w32_" << pfx << ", ^mn_w16_" << pfx << "\n"
        << "              ^mn_w32_" << pfx << ":\n"
        << "                %mn_dp32_" << pfx << " = spirv.AccessChain %b0_i32[%c0, " << dbase_ssa
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %mn_dp32_" << pfx << ", %c_qnan : i32\n"
        << "                spirv.Branch ^mn_wd_" << pfx << "\n"
        << "              ^mn_w16_" << pfx << ":\n"
        << "                %mn_dp16_" << pfx << " = spirv.AccessChain %b0_i16[%c0, " << dbase_ssa
        << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                %mn_q16_" << pfx << " = spirv.Select %dt_bf, %c_qnan_bf16, %c_qnan_f16 : i1, i16\n"
        << "                spirv.Store \"StorageBuffer\" %mn_dp16_" << pfx << ", %mn_q16_" << pfx << " : i16\n"
        << "                spirv.Branch ^mn_wd_" << pfx << "\n"
        << "              ^mn_wd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^mn_wvd_" << pfx << "\n"
        << "            ^mn_wvd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %write_idx, ^mn_wi_" << pfx << ", ^mn_wid_" << pfx << "\n"
        << "            ^mn_wi_" << pfx << ":\n"
        << "              %mn_i2_" << pfx << " = spirv.ShiftLeftLogical " << dbase_ssa << ", %c1 : i32, i32\n"
        << "              %mn_i2h_" << pfx << " = spirv.IAdd %mn_i2_" << pfx << ", %c1 : i32\n"
        << "              %mn_ipl_" << pfx << " = spirv.AccessChain %b1_i32[%c0, %mn_i2_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %mn_iph_" << pfx << " = spirv.AccessChain %b1_i32[%c0, %mn_i2h_" << pfx
        << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %mn_ipl_" << pfx << ", " << idx_ssa << " : i32\n"
        << "              spirv.Store \"StorageBuffer\" %mn_iph_" << pfx << ", %c0 : i32\n"
        << "              spirv.Branch ^mn_wid_" << pfx << "\n"
        << "            ^mn_wid_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_i32 = spirv.IEqual %dt, %c3 : i32\n"
      << "    %dt_32b = spirv.LogicalOr %dt_f32, %dt_i32 : i1\n"
      << "    %lg_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %lg_b = spirv.BitwiseAnd %lg_sh, %c1 : i32\n"
      << "    %largest = spirv.INotEqual %lg_b, %c0 : i32\n"
      << "    %md_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %mode = spirv.BitwiseAnd %md_sh, %c3 : i32\n"
      << "    %svw_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %svw_b = spirv.BitwiseAnd %svw_sh, %c1 : i32\n"
      << "    %write_val = spirv.IEqual %svw_b, %c0 : i32\n"
      << "    %siw_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %siw_b = spirv.BitwiseAnd %siw_sh, %c1 : i32\n"
      << "    %write_idx = spirv.IEqual %siw_b, %c0 : i32\n"
      << "    %nw_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %nw_b = spirv.BitwiseAnd %nw_sh, %c1 : i32\n"
      << "    %nan_wins = spirv.INotEqual %nw_b, %c0 : i32\n"
      << "    %ko_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %ko_b = spirv.BitwiseAnd %ko_sh, %c1 : i32\n"
      << "    %kth_only = spirv.INotEqual %ko_b, %c0 : i32\n"
      << "    %mm_sh = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "    %mm_b = spirv.BitwiseAnd %mm_sh, %c1 : i32\n"
      << "    %median_mode = spirv.INotEqual %mm_b, %c0 : i32\n"
      << "    %in_sh = spirv.ShiftRightLogical %flags, %c11 : i32, i32\n"
      << "    %in_b = spirv.BitwiseAnd %in_sh, %c1 : i32\n"
      << "    %ignore_nan = spirv.INotEqual %in_b, %c0 : i32\n"
      << "    %d64_sh = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "    %d64_b = spirv.BitwiseAnd %d64_sh, %c1 : i32\n"
      << "    %dt_i64 = spirv.INotEqual %d64_b, %c0 : i32\n"
      << "    %dt_int = spirv.LogicalOr %dt_i32, %dt_i64 : i1\n"
      << "    %not_largest = spirv.LogicalNot %largest : i1\n"
      << "    %not_med = spirv.LogicalNot %median_mode : i1\n"
      << "    %nan_min0 = spirv.LogicalAnd %not_largest, %nan_wins : i1\n"
      << "    %nan_is_min_key = spirv.LogicalAnd %nan_min0, %not_med : i1\n"
      << "    %k_sent = spirv.Select %largest, %c0, %c_m1 : i1, i32\n";
  emit_safe_nz("inner_safe", "%inner");
  emit_safe_nz("N_safe", "%N");
  out << "    %sos_def = spirv.IMul %N, %inner : i32\n"
      << "    %sos_nz = spirv.INotEqual %src_outer_stride, %c0 : i32\n"
      << "    %src_os = spirv.Select %sos_nz, %src_outer_stride, %sos_def : i1, i32\n"
      << "    %k_for_dos = spirv.Select %kth_only, %c1, %K : i1, i32\n"
      << "    %dos0_def = spirv.IMul %k_for_dos, %inner : i32\n"
      << "    %dos_nz = spirv.INotEqual %dst_outer_stride, %c0 : i32\n"
      << "    %dst_os0 = spirv.Select %dos_nz, %dst_outer_stride, %dos0_def : i1, i32\n"
      << "    %dst_os1 = spirv.Select %dos_nz, %dst_outer_stride, %sos_def : i1, i32\n"
      << "    %is_m0 = spirv.IEqual %mode, %c0 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_m0, ^mode0, ^mode1\n"
      // =========================================================================
      // Mode 0: Uniform WG dispatch between Exact-8KB Cooperative LDS Sort
      //         and Per-Wave32 Fast Paths (N<=64, K=1 amax/amin/argmax, N>max)
      // =========================================================================
      << "    ^mode0:\n"
      << "      %w4 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "      %max_lds_n = spirv.Select %dt_i64, %c512, %c1024 : i1, i32\n"
      << "      %n_gt64 = spirv.UGreaterThan %N, %c64 : i32\n"
      << "      %n_le_lds = spirv.ULessThanEqual %N, %max_lds_n : i32\n"
      << "      %k_gt1 = spirv.UGreaterThan %K, %c1 : i32\n"
      << "      %need_sort = spirv.LogicalOr %k_gt1, %median_mode : i1\n"
      << "      %lds_rng = spirv.LogicalAnd %n_gt64, %n_le_lds : i1\n"
      << "      %lds_go = spirv.LogicalAnd %lds_rng, %need_sort : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %lds_go, ^m0_lds_coop, ^m0_per_wave\n"
      // -------------------------------------------------------------------------
      // Cooperative 128-thread In-LDS Bitonic Sort (Exact 8,192 B LDS -> 16 SG/SIMD!)
      // -------------------------------------------------------------------------
      << "      ^m0_lds_coop:\n"
      << "        %wg_ok = spirv.ULessThan %w4, %total_rows : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %wg_ok, ^lc_go, ^lc_end\n"
      << "        ^lc_go:\n"
      << "          %rem_r = spirv.ISub %total_rows, %w4 : i32\n"
      << "          %rem_lt4 = spirv.ULessThan %rem_r, %c4 : i32\n"
      << "          %w_cnt = spirv.Select %rem_lt4, %rem_r, %c4 : i1, i32\n"
      << "          %le128 = spirv.ULessThanEqual %N, %c128 : i32\n"
      << "          %le256 = spirv.ULessThanEqual %N, %c256 : i32\n"
      << "          %le512 = spirv.ULessThanEqual %N, %c512 : i32\n"
      << "          %p0 = spirv.Select %le512, %c512, %c1024 : i1, i32\n"
      << "          %p1 = spirv.Select %le256, %c256, %p0 : i1, i32\n"
      << "          %P = spirv.Select %le128, %c128, %p1 : i1, i32\n"
      << "          %n_ch = spirv.ShiftRightLogical %P, %c5 : i32, i32\n"
      << "          %half_P = spirv.ShiftRightLogical %P, %c1 : i32, i32\n"
      << "          spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^lc_wh\n"
      << "          ^lc_wh:\n"
      << "            %lw = spirv.Load \"Function\" %v_r : i32\n"
      << "            %lw_ok = spirv.ULessThan %lw, %w_cnt : i32\n"
      << "            spirv.BranchConditional %lw_ok, ^lc_wb, ^lc_we\n"
      << "          ^lc_wb:\n"
      << "            %lc_row = spirv.IAdd %w4, %lw : i32\n"
      << "            %lc_out = spirv.UDiv %lc_row, %inner_safe : i32\n"
      << "            %lc_in = spirv.UMod %lc_row, %inner_safe : i32\n"
      << "            %lc_sb0 = spirv.IMul %lc_out, %src_os : i32\n"
      << "            %lc_sbase = spirv.IAdd %lc_sb0, %lc_in : i32\n"
      << "            %lc_db0 = spirv.IMul %lc_out, %dst_os0 : i32\n"
      << "            %lc_dbase = spirv.IAdd %lc_db0, %lc_in : i32\n"
      // Uniform median/nanmedian pre-scan (reuses @shKey[0..7], 0 extra LDS bytes!)
      << "            spirv.Store \"Function\" %v_ek, %K : i32\n"
      << "            spirv.Store \"Function\" %v_mnan, %false_b : i1\n"
      << "            spirv.Store \"Function\" %v_mnidx, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %median_mode, ^cm_pre, ^cm_pree\n"
      << "            ^cm_pre:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_int, ^cm_i, ^cm_f\n"
      << "              ^cm_i:\n"
      << "                %cmip1 = spirv.IAdd %N, %c1 : i32\n"
      << "                %cmik0 = spirv.ShiftRightLogical %cmip1, %c1 : i32, i32\n"
      << "                %cmikz = spirv.IEqual %cmik0, %c0 : i32\n"
      << "                %cmiek = spirv.Select %cmikz, %c1, %cmik0 : i1, i32\n"
      << "                spirv.Store \"Function\" %v_ek, %cmiek : i32\n"
      << "                spirv.Branch ^cm_d\n"
      << "              ^cm_f:\n"
      << "                spirv.Store \"Function\" %v_ncnt, %c0 : i32\n"
      << "                spirv.Store \"Function\" %v_fnan, %c_m1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^cmn_h\n"
      << "                ^cmn_h:\n"
      << "                  %cmn_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %cmn_lt = spirv.ULessThan %cmn_j, %N : i32\n"
      << "                  spirv.BranchConditional %cmn_lt, ^cmn_b, ^cmn_e\n"
      << "                ^cmn_b:\n"
      << "                  %cmn_ji = spirv.IMul %cmn_j, %inner : i32\n"
      << "                  %cmn_so = spirv.IAdd %lc_sbase, %cmn_ji : i32\n";
  emit_load_key("cmn", "%b2_f32", "%b2_i16", "%b2_i32", "%cmn_so", "%cmn_k", "%cmn_kl");
  out << "                  %cmn_isn = spirv.IEqual %cmn_k, %c_nan_key : i32\n"
      << "                  %cmn_inc = spirv.Select %cmn_isn, %c1, %c0 : i1, i32\n"
      << "                  %cmn_c0 = spirv.Load \"Function\" %v_ncnt : i32\n"
      << "                  %cmn_c1 = spirv.IAdd %cmn_c0, %cmn_inc : i32\n"
      << "                  spirv.Store \"Function\" %v_ncnt, %cmn_c1 : i32\n"
      << "                  %cmn_f0 = spirv.Load \"Function\" %v_fnan : i32\n"
      << "                  %cmn_fc = spirv.Select %cmn_isn, %cmn_j, %c_m1 : i1, i32\n"
      << "                  %cmn_flt = spirv.ULessThan %cmn_fc, %cmn_f0 : i32\n"
      << "                  %cmn_f1 = spirv.Select %cmn_flt, %cmn_fc, %cmn_f0 : i1, i32\n"
      << "                  spirv.Store \"Function\" %v_fnan, %cmn_f1 : i32\n"
      << "                  spirv.Branch ^cmn_c\n"
      << "                ^cmn_c:\n"
      << "                  %cmn_jn = spirv.IAdd %cmn_j, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %cmn_jn : i32\n"
      << "                  spirv.Branch ^cmn_h\n"
      << "                ^cmn_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %cmnc_0 = spirv.Load \"Function\" %v_ncnt : i32\n"
      << "                %cmnf_0 = spirv.Load \"Function\" %v_fnan : i32\n";
  const char* const rmasks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  for (int rs = 0; rs < 5; ++rs) {
    const std::string c = std::to_string(rs), n = std::to_string(rs + 1);
    out << "                %cmncp_" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %cmnc_" << c << ", " << rmasks[rs] << " : i32, i32\n"
        << "                %cmnfp_" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %cmnf_" << c << ", " << rmasks[rs] << " : i32, i32\n"
        << "                %cmnc_" << n << " = spirv.IAdd %cmnc_" << c << ", %cmncp_" << c << " : i32\n"
        << "                %cmnfl_" << c << " = spirv.ULessThan %cmnfp_" << c << ", %cmnf_" << c << " : i32\n"
        << "                %cmnf_" << n << " = spirv.Select %cmnfl_" << c << ", %cmnfp_" << c << ", %cmnf_" << c << " : i1, i32\n";
  }
  out << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %lane0, ^cmrw, ^cmrwe\n"
      << "                ^cmrw:\n"
      << "                  %cmri4 = spirv.IAdd %sg_id, %c4 : i32\n"
      << "                  %cmrpc = spirv.AccessChain %sh_key[%sg_id] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                  %cmrpf = spirv.AccessChain %sh_key[%cmri4] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
      << "                  spirv.Store \"Workgroup\" %cmrpc, %cmnc_5 : i32\n"
      << "                  spirv.Store \"Workgroup\" %cmrpf, %cmnf_5 : i32\n"
      << "                  spirv.Branch ^cmrwe\n"
      << "                ^cmrwe:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "                %cmcp_" << w << " = spirv.AccessChain %sh_key[%c" << w << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %cmcv_" << w << " = spirv.Load \"Workgroup\" %cmcp_" << w << " : i32\n"
        << "                %cmfp_" << w << " = spirv.AccessChain %sh_key[%c" << (4 + w) << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %cmfv_" << w << " = spirv.Load \"Workgroup\" %cmfp_" << w << " : i32\n";
  }
  out << "                %cms01 = spirv.IAdd %cmcv_0, %cmcv_1 : i32\n"
      << "                %cms23 = spirv.IAdd %cmcv_2, %cmcv_3 : i32\n"
      << "                %cmtot = spirv.IAdd %cms01, %cms23 : i32\n"
      << "                %cml01 = spirv.ULessThan %cmfv_0, %cmfv_1 : i32\n"
      << "                %cmm01 = spirv.Select %cml01, %cmfv_0, %cmfv_1 : i1, i32\n"
      << "                %cml23 = spirv.ULessThan %cmfv_2, %cmfv_3 : i32\n"
      << "                %cmm23 = spirv.Select %cml23, %cmfv_2, %cmfv_3 : i1, i32\n"
      << "                %cmlf = spirv.ULessThan %cmm01, %cmm23 : i32\n"
      << "                %cmfst = spirv.Select %cmlf, %cmm01, %cmm23 : i1, i32\n"
      << "                %cmhn = spirv.INotEqual %cmtot, %c0 : i32\n"
      << "                %cmvc = spirv.ISub %N, %cmtot : i32\n"
      << "                %cmni = spirv.LogicalNot %ignore_nan : i1\n"
      << "                %cmrg = spirv.LogicalAnd %cmni, %cmhn : i1\n"
      << "                %cmvz = spirv.IEqual %cmvc, %c0 : i32\n"
      << "                %cmal = spirv.LogicalAnd %ignore_nan, %cmvz : i1\n"
      << "                %cmrn = spirv.LogicalOr %cmrg, %cmal : i1\n"
      << "                %cmri = spirv.Select %cmrg, %cmfst, %c0 : i1, i32\n"
      << "                %cmen = spirv.Select %ignore_nan, %cmvc, %N : i1, i32\n"
      << "                %cmp1 = spirv.IAdd %cmen, %c1 : i32\n"
      << "                %cmk0 = spirv.ShiftRightLogical %cmp1, %c1 : i32, i32\n"
      << "                %cmkz = spirv.IEqual %cmk0, %c0 : i32\n"
      << "                %cmek = spirv.Select %cmkz, %c1, %cmk0 : i1, i32\n"
      << "                spirv.Store \"Function\" %v_mnan, %cmrn : i1\n"
      << "                spirv.Store \"Function\" %v_mnidx, %cmri : i32\n"
      << "                spirv.Store \"Function\" %v_ek, %cmek : i32\n"
      << "                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "                spirv.Branch ^cm_d\n"
      << "              ^cm_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^cm_pree\n"
      << "            ^cm_pree:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %cm_nan = spirv.Load \"Function\" %v_mnan : i1\n"
      << "            %cm_ek = spirv.Load \"Function\" %v_ek : i32\n"
      << "            %cm_kr = spirv.ISub %cm_ek, %c1 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %cm_nan, ^lc_mn, ^lc_so\n"
      << "            ^lc_mn:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %tid0, ^lc_mnw, ^lc_mne\n"
      << "              ^lc_mnw:\n"
      << "                %cm_idxv = spirv.Load \"Function\" %v_mnidx : i32\n";
  emit_write_med_nan("lc", "%lc_dbase", "%cm_idxv");
  out << "                spirv.Branch ^lc_mne\n"
      << "              ^lc_mne:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^lc_sd\n"
      << "            ^lc_so:\n";

  // Specialized 32-bit key (!dt_i64, N<=1024) vs 64-bit key (dt_i64, N<=512 in shKey[512..1023]!)
  auto emit_coop_sort = [&](const std::string& pfx, bool is_i64) {
    out << "            spirv.Store \"Function\" %v_c, %sg_id : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^p1h_" << pfx << "\n"
        << "            ^p1h_" << pfx << ":\n"
        << "              %p1_c_" << pfx << " = spirv.Load \"Function\" %v_c : i32\n"
        << "              %p1_lt_" << pfx << " = spirv.ULessThan %p1_c_" << pfx << ", %n_ch : i32\n"
        << "              spirv.BranchConditional %p1_lt_" << pfx << ", ^p1b_" << pfx << ", ^p1e_" << pfx << "\n"
        << "            ^p1b_" << pfx << ":\n"
        << "              %p1_cb_" << pfx << " = spirv.ShiftLeftLogical %p1_c_" << pfx << ", %c5 : i32, i32\n"
        << "              %p1_idx_" << pfx << " = spirv.IAdd %p1_cb_" << pfx << ", %lane : i32\n"
        << "              %p1_in_" << pfx << " = spirv.ULessThan %p1_idx_" << pfx << ", %N : i32\n"
        << "              spirv.Store \"Function\" %v_bk, %k_sent : i32\n"
        << "              spirv.Store \"Function\" %v_bkl, %k_sent : i32\n"
        << "              spirv.Store \"Function\" %v_bi, %c_m1 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %p1_in_" << pfx << ", ^p1ld_" << pfx << ", ^p1lde_" << pfx << "\n"
        << "              ^p1ld_" << pfx << ":\n"
        << "                %p1_ii_" << pfx << " = spirv.IMul %p1_idx_" << pfx << ", %inner : i32\n"
        << "                %p1_so_" << pfx << " = spirv.IAdd %lc_sbase, %p1_ii_" << pfx << " : i32\n";
    emit_load_key("p1_" + pfx, "%b2_f32", "%b2_i16", "%b2_i32", "%p1_so_" + pfx,
                  "%p1_k_" + pfx, "%p1_kl_" + pfx);
    out << "                spirv.Store \"Function\" %v_bk, %p1_k_" << pfx << " : i32\n"
        << "                spirv.Store \"Function\" %v_bkl, %p1_kl_" << pfx << " : i32\n"
        << "                spirv.Store \"Function\" %v_bi, %p1_idx_" << pfx << " : i32\n"
        << "                spirv.Branch ^p1lde_" << pfx << "\n"
        << "              ^p1lde_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %p1_sk0_" << pfx << " = spirv.Load \"Function\" %v_bk : i32\n"
        << "              %p1_skl0_" << pfx << " = spirv.Load \"Function\" %v_bkl : i32\n"
        << "              %p1_si0_" << pfx << " = spirv.Load \"Function\" %v_bi : i32\n"
        << "              %p1_cb1_" << pfx << " = spirv.BitwiseAnd %p1_c_" << pfx << ", %c1 : i32\n"
        << "              %p1_df32_" << pfx << " = spirv.IEqual %p1_cb1_" << pfx << ", %c0 : i32\n";
    std::string p1_ok, p1_okl, p1_oi;
    emit_w32_sort("p1_" + pfx, is_i64, "%p1_df32_" + pfx,
                  "%p1_sk0_" + pfx, "%p1_skl0_" + pfx, "%p1_si0_" + pfx,
                  p1_ok, p1_okl, p1_oi);
    out << "              %p1_pk_" << pfx << " = spirv.AccessChain %sh_key[%p1_idx_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "              %p1_pi_" << pfx << " = spirv.AccessChain %sh_idx[%p1_idx_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %p1_pk_" << pfx << ", " << p1_ok << " : i32\n"
        << "              spirv.Store \"Workgroup\" %p1_pi_" << pfx << ", " << p1_oi << " : i32\n";
    if (is_i64) {
      out << "              %p1_ilo_" << pfx << " = spirv.IAdd %p1_idx_" << pfx << ", %c512 : i32\n"
          << "              %p1_pkl_" << pfx << " = spirv.AccessChain %sh_key[%p1_ilo_" << pfx << "] : "
          << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "              spirv.Store \"Workgroup\" %p1_pkl_" << pfx << ", " << p1_okl << " : i32\n";
    }
    out << "              spirv.Branch ^p1c_" << pfx << "\n"
        << "            ^p1c_" << pfx << ":\n"
        << "              %p1_cn_" << pfx << " = spirv.IAdd %p1_c_" << pfx << ", %c4 : i32\n"
        << "              spirv.Store \"Function\" %v_c, %p1_cn_" << pfx << " : i32\n"
        << "              spirv.Branch ^p1h_" << pfx << "\n"
        << "            ^p1e_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        // Phase 2: Bitonic merge stages sz = 64, 128, ..., P
        << "              spirv.Store \"Function\" %v_sz, %c64 : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^szh_" << pfx << "\n"
        << "              ^szh_" << pfx << ":\n"
        << "                %sz_" << pfx << " = spirv.Load \"Function\" %v_sz : i32\n"
        << "                %sz_ok_" << pfx << " = spirv.ULessThanEqual %sz_" << pfx << ", %P : i32\n"
        << "                spirv.BranchConditional %sz_ok_" << pfx << ", ^szb_" << pfx << ", ^sze_" << pfx << "\n"
        << "              ^szb_" << pfx << ":\n"
        << "                %st0_" << pfx << " = spirv.ShiftRightLogical %sz_" << pfx << ", %c1 : i32, i32\n"
        << "                spirv.Store \"Function\" %v_st, %st0_" << pfx << " : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^sth_" << pfx << "\n"
        << "                ^sth_" << pfx << ":\n"
        << "                  %st_" << pfx << " = spirv.Load \"Function\" %v_st : i32\n"
        << "                  %st_ok_" << pfx << " = spirv.UGreaterThanEqual %st_" << pfx << ", %c32 : i32\n"
        << "                  spirv.BranchConditional %st_ok_" << pfx << ", ^stb_" << pfx << ", ^ste_" << pfx << "\n"
        << "                ^stb_" << pfx << ":\n"
        << "                  %stm1_" << pfx << " = spirv.ISub %st_" << pfx << ", %c1 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                  spirv.mlir.loop {\n"
        << "                    spirv.Branch ^ph_" << pfx << "\n"
        << "                  ^ph_" << pfx << ":\n"
        << "                    %pp_" << pfx << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                    %pp_ok_" << pfx << " = spirv.ULessThan %pp_" << pfx << ", %half_P : i32\n"
        << "                    spirv.BranchConditional %pp_ok_" << pfx << ", ^pb_" << pfx << ", ^pe_" << pfx << "\n"
        << "                  ^pb_" << pfx << ":\n"
        << "                    %lo_" << pfx << " = spirv.BitwiseAnd %pp_" << pfx << ", %stm1_" << pfx << " : i32\n"
        << "                    %hi0_" << pfx << " = spirv.ISub %pp_" << pfx << ", %lo_" << pfx << " : i32\n"
        << "                    %hi_" << pfx << " = spirv.ShiftLeftLogical %hi0_" << pfx << ", %c1 : i32, i32\n"
        << "                    %ia_" << pfx << " = spirv.IAdd %hi_" << pfx << ", %lo_" << pfx << " : i32\n"
        << "                    %ib_" << pfx << " = spirv.IAdd %ia_" << pfx << ", %st_" << pfx << " : i32\n"
        << "                    %asz_" << pfx << " = spirv.BitwiseAnd %ia_" << pfx << ", %sz_" << pfx << " : i32\n"
        << "                    %dfwd_" << pfx << " = spirv.IEqual %asz_" << pfx << ", %c0 : i32\n"
        << "                    %pka_" << pfx << " = spirv.AccessChain %sh_key[%ia_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                    %pkb_" << pfx << " = spirv.AccessChain %sh_key[%ib_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                    %pia_" << pfx << " = spirv.AccessChain %sh_idx[%ia_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                    %pib_" << pfx << " = spirv.AccessChain %sh_idx[%ib_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                    %ka_" << pfx << " = spirv.Load \"Workgroup\" %pka_" << pfx << " : i32\n"
        << "                    %kb_" << pfx << " = spirv.Load \"Workgroup\" %pkb_" << pfx << " : i32\n"
        << "                    %xa_" << pfx << " = spirv.Load \"Workgroup\" %pia_" << pfx << " : i32\n"
        << "                    %xb_" << pfx << " = spirv.Load \"Workgroup\" %pib_" << pfx << " : i32\n";
    if (is_i64) {
      out << "                    %ial_" << pfx << " = spirv.IAdd %ia_" << pfx << ", %c512 : i32\n"
          << "                    %ibl_" << pfx << " = spirv.IAdd %ib_" << pfx << ", %c512 : i32\n"
          << "                    %pkla_" << pfx << " = spirv.AccessChain %sh_key[%ial_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                    %pklb_" << pfx << " = spirv.AccessChain %sh_key[%ibl_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                    %kla_" << pfx << " = spirv.Load \"Workgroup\" %pkla_" << pfx << " : i32\n"
          << "                    %klb_" << pfx << " = spirv.Load \"Workgroup\" %pklb_" << pfx << " : i32\n";
      emit_better("cx_" + pfx, "%ka_" + pfx, "%kla_" + pfx, "%xa_" + pfx,
                  "%kb_" + pfx, "%klb_" + pfx, "%xb_" + pfx, "%ab_" + pfx);
    } else {
      emit_better32("cx_" + pfx, "%ka_" + pfx, "%xa_" + pfx,
                    "%kb_" + pfx, "%xb_" + pfx, "%ab_" + pfx);
    }
    out << "                    %kpa_" << pfx << " = spirv.LogicalEqual %dfwd_" << pfx << ", %ab_" << pfx << " : i1\n"
        << "                    %nka_" << pfx << " = spirv.Select %kpa_" << pfx << ", %ka_" << pfx << ", %kb_" << pfx << " : i1, i32\n"
        << "                    %nkb_" << pfx << " = spirv.Select %kpa_" << pfx << ", %kb_" << pfx << ", %ka_" << pfx << " : i1, i32\n"
        << "                    %nxa_" << pfx << " = spirv.Select %kpa_" << pfx << ", %xa_" << pfx << ", %xb_" << pfx << " : i1, i32\n"
        << "                    %nxb_" << pfx << " = spirv.Select %kpa_" << pfx << ", %xb_" << pfx << ", %xa_" << pfx << " : i1, i32\n"
        << "                    spirv.Store \"Workgroup\" %pka_" << pfx << ", %nka_" << pfx << " : i32\n"
        << "                    spirv.Store \"Workgroup\" %pkb_" << pfx << ", %nkb_" << pfx << " : i32\n"
        << "                    spirv.Store \"Workgroup\" %pia_" << pfx << ", %nxa_" << pfx << " : i32\n"
        << "                    spirv.Store \"Workgroup\" %pib_" << pfx << ", %nxb_" << pfx << " : i32\n";
    if (is_i64) {
      out << "                    %nkla_" << pfx << " = spirv.Select %kpa_" << pfx << ", %kla_" << pfx << ", %klb_" << pfx << " : i1, i32\n"
          << "                    %nklb_" << pfx << " = spirv.Select %kpa_" << pfx << ", %klb_" << pfx << ", %kla_" << pfx << " : i1, i32\n"
          << "                    spirv.Store \"Workgroup\" %pkla_" << pfx << ", %nkla_" << pfx << " : i32\n"
          << "                    spirv.Store \"Workgroup\" %pklb_" << pfx << ", %nklb_" << pfx << " : i32\n";
    }
    out << "                    spirv.Branch ^pc_" << pfx << "\n"
        << "                  ^pc_" << pfx << ":\n"
        << "                    %ppn_" << pfx << " = spirv.IAdd %pp_" << pfx << ", %c128 : i32\n"
        << "                    spirv.Store \"Function\" %v_j, %ppn_" << pfx << " : i32\n"
        << "                    spirv.Branch ^ph_" << pfx << "\n"
        << "                  ^pe_" << pfx << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "                  spirv.Branch ^stc_" << pfx << "\n"
        << "                ^stc_" << pfx << ":\n"
        << "                  %stn_" << pfx << " = spirv.ShiftRightLogical %st_" << pfx << ", %c1 : i32, i32\n"
        << "                  spirv.Store \"Function\" %v_st, %stn_" << pfx << " : i32\n"
        << "                  spirv.Branch ^sth_" << pfx << "\n"
        << "                ^ste_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %last_sz_" << pfx << " = spirv.IEqual %sz_" << pfx << ", %P : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %last_sz_" << pfx << ", ^fin_" << pfx << ", ^mid_" << pfx << "\n"
        << "                ^mid_" << pfx << ":\n"
        << "                  spirv.Store \"Function\" %v_c, %sg_id : i32\n"
        << "                  spirv.mlir.loop {\n"
        << "                    spirv.Branch ^m2h_" << pfx << "\n"
        << "                  ^m2h_" << pfx << ":\n"
        << "                    %m2c_" << pfx << " = spirv.Load \"Function\" %v_c : i32\n"
        << "                    %m2ok_" << pfx << " = spirv.ULessThan %m2c_" << pfx << ", %n_ch : i32\n"
        << "                    spirv.BranchConditional %m2ok_" << pfx << ", ^m2b_" << pfx << ", ^m2e_" << pfx << "\n"
        << "                  ^m2b_" << pfx << ":\n"
        << "                    %m2cb_" << pfx << " = spirv.ShiftLeftLogical %m2c_" << pfx << ", %c5 : i32, i32\n"
        << "                    %m2idx_" << pfx << " = spirv.IAdd %m2cb_" << pfx << ", %lane : i32\n"
        << "                    %m2as_" << pfx << " = spirv.BitwiseAnd %m2cb_" << pfx << ", %sz_" << pfx << " : i32\n"
        << "                    %m2df_" << pfx << " = spirv.IEqual %m2as_" << pfx << ", %c0 : i32\n"
        << "                    %m2pk_" << pfx << " = spirv.AccessChain %sh_key[%m2idx_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                    %m2pi_" << pfx << " = spirv.AccessChain %sh_idx[%m2idx_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                    %m2k0_" << pfx << " = spirv.Load \"Workgroup\" %m2pk_" << pfx << " : i32\n"
        << "                    %m2i0_" << pfx << " = spirv.Load \"Workgroup\" %m2pi_" << pfx << " : i32\n";
    std::string m2_kl0 = "%c0";
    if (is_i64) {
      out << "                    %m2ilo_" << pfx << " = spirv.IAdd %m2idx_" << pfx << ", %c512 : i32\n"
          << "                    %m2pkl_" << pfx << " = spirv.AccessChain %sh_key[%m2ilo_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                    %m2kl0_" << pfx << " = spirv.Load \"Workgroup\" %m2pkl_" << pfx << " : i32\n";
      m2_kl0 = "%m2kl0_" + pfx;
    }
    std::string m2_ok, m2_okl, m2_oi;
    emit_w32_merge("m2_" + pfx, is_i64, "%m2df_" + pfx,
                   "%m2k0_" + pfx, m2_kl0, "%m2i0_" + pfx, m2_ok, m2_okl, m2_oi);
    out << "                    spirv.Store \"Workgroup\" %m2pk_" << pfx << ", " << m2_ok << " : i32\n"
        << "                    spirv.Store \"Workgroup\" %m2pi_" << pfx << ", " << m2_oi << " : i32\n";
    if (is_i64) {
      out << "                    spirv.Store \"Workgroup\" %m2pkl_" << pfx << ", " << m2_okl << " : i32\n";
    }
    out << "                    spirv.Branch ^m2c_" << pfx << "\n"
        << "                  ^m2c_" << pfx << ":\n"
        << "                    %m2cn_" << pfx << " = spirv.IAdd %m2c_" << pfx << ", %c4 : i32\n"
        << "                    spirv.Store \"Function\" %v_c, %m2cn_" << pfx << " : i32\n"
        << "                    spirv.Branch ^m2h_" << pfx << "\n"
        << "                  ^m2e_" << pfx << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "                  spirv.Branch ^fmd_" << pfx << "\n"
        << "                ^fin_" << pfx << ":\n"
        << "                  %f_krch_" << pfx << " = spirv.ShiftRightLogical %cm_kr, %c5 : i32, i32\n"
        << "                  %f_cs_" << pfx << " = spirv.Select %kth_only, %f_krch_" << pfx << ", %c0 : i1, i32\n"
        << "                  %f_ekp_" << pfx << " = spirv.IAdd %cm_ek, %c31 : i32\n"
        << "                  %f_ekc_" << pfx << " = spirv.ShiftRightLogical %f_ekp_" << pfx << ", %c5 : i32, i32\n"
        << "                  %f_krp1_" << pfx << " = spirv.IAdd %f_krch_" << pfx << ", %c1 : i32\n"
        << "                  %f_ce0_" << pfx << " = spirv.Select %kth_only, %f_krp1_" << pfx << ", %f_ekc_" << pfx << " : i1, i32\n"
        << "                  %f_clt_" << pfx << " = spirv.ULessThan %f_ce0_" << pfx << ", %n_ch : i32\n"
        << "                  %f_ce_" << pfx << " = spirv.Select %f_clt_" << pfx << ", %f_ce0_" << pfx << ", %n_ch : i1, i32\n"
        << "                  %f_c0_" << pfx << " = spirv.IAdd %f_cs_" << pfx << ", %sg_id : i32\n"
        << "                  spirv.Store \"Function\" %v_c, %f_c0_" << pfx << " : i32\n"
        << "                  spirv.mlir.loop {\n"
        << "                    spirv.Branch ^f2h_" << pfx << "\n"
        << "                  ^f2h_" << pfx << ":\n"
        << "                    %f2c_" << pfx << " = spirv.Load \"Function\" %v_c : i32\n"
        << "                    %f2ok_" << pfx << " = spirv.ULessThan %f2c_" << pfx << ", %f_ce_" << pfx << " : i32\n"
        << "                    spirv.BranchConditional %f2ok_" << pfx << ", ^f2b_" << pfx << ", ^f2e_" << pfx << "\n"
        << "                  ^f2b_" << pfx << ":\n"
        << "                    %f2cb_" << pfx << " = spirv.ShiftLeftLogical %f2c_" << pfx << ", %c5 : i32, i32\n"
        << "                    %f2idx_" << pfx << " = spirv.IAdd %f2cb_" << pfx << ", %lane : i32\n"
        << "                    %f2pk_" << pfx << " = spirv.AccessChain %sh_key[%f2idx_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                    %f2pi_" << pfx << " = spirv.AccessChain %sh_idx[%f2idx_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                    %f2k0_" << pfx << " = spirv.Load \"Workgroup\" %f2pk_" << pfx << " : i32\n"
        << "                    %f2i0_" << pfx << " = spirv.Load \"Workgroup\" %f2pi_" << pfx << " : i32\n";
    std::string f2_kl0 = "%c0";
    if (is_i64) {
      out << "                    %f2ilo_" << pfx << " = spirv.IAdd %f2idx_" << pfx << ", %c512 : i32\n"
          << "                    %f2pkl_" << pfx << " = spirv.AccessChain %sh_key[%f2ilo_" << pfx << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                    %f2kl0_" << pfx << " = spirv.Load \"Workgroup\" %f2pkl_" << pfx << " : i32\n";
      f2_kl0 = "%f2kl0_" + pfx;
    }
    std::string f2_ok, f2_okl, f2_oi;
    emit_w32_merge("f2_" + pfx, is_i64, "%true_b",
                   "%f2k0_" + pfx, f2_kl0, "%f2i0_" + pfx, f2_ok, f2_okl, f2_oi);
    out << "                    %f2_ltk_" << pfx << " = spirv.ULessThan %f2idx_" << pfx << ", %cm_ek : i32\n"
        << "                    %f2_eqk_" << pfx << " = spirv.IEqual %f2idx_" << pfx << ", %cm_kr : i32\n"
        << "                    %f2_sel_" << pfx << " = spirv.Select %kth_only, %f2_eqk_" << pfx << ", %f2_ltk_" << pfx << " : i1, i1\n"
        << "                    %f2_iok_" << pfx << " = spirv.INotEqual " << f2_oi << ", %c_m1 : i32\n"
        << "                    %f2_wr_" << pfx << " = spirv.LogicalAnd %f2_sel_" << pfx << ", %f2_iok_" << pfx << " : i1\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %f2_wr_" << pfx << ", ^f2st_" << pfx << ", ^f2ste_" << pfx << "\n"
        << "                    ^f2st_" << pfx << ":\n"
        << "                      %f2_si_" << pfx << " = spirv.IMul " << f2_oi << ", %inner : i32\n"
        << "                      %f2_so_" << pfx << " = spirv.IAdd %lc_sbase, %f2_si_" << pfx << " : i32\n"
        << "                      %f2_di0_" << pfx << " = spirv.IMul %f2idx_" << pfx << ", %inner : i32\n"
        << "                      %f2_di_" << pfx << " = spirv.Select %kth_only, %c0, %f2_di0_" << pfx << " : i1, i32\n"
        << "                      %f2_do_" << pfx << " = spirv.IAdd %lc_dbase, %f2_di_" << pfx << " : i32\n";
    emit_copy_out("f2_" + pfx, "%f2_so_" + pfx, "%f2_do_" + pfx, f2_oi);
    out << "                      spirv.Branch ^f2ste_" << pfx << "\n"
        << "                    ^f2ste_" << pfx << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^f2c_" << pfx << "\n"
        << "                  ^f2c_" << pfx << ":\n"
        << "                    %f2cn_" << pfx << " = spirv.IAdd %f2c_" << pfx << ", %c4 : i32\n"
        << "                    spirv.Store \"Function\" %v_c, %f2cn_" << pfx << " : i32\n"
        << "                    spirv.Branch ^f2h_" << pfx << "\n"
        << "                  ^f2e_" << pfx << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^fmd_" << pfx << "\n"
        << "                ^fmd_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^szc_" << pfx << "\n"
        << "              ^szc_" << pfx << ":\n"
        << "                %szn_" << pfx << " = spirv.ShiftLeftLogical %sz_" << pfx << ", %c1 : i32, i32\n"
        << "                spirv.Store \"Function\" %v_sz, %szn_" << pfx << " : i32\n"
        << "                spirv.Branch ^szh_" << pfx << "\n"
        << "              ^sze_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  };

  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_i64, ^lc_64, ^lc_32\n"
      << "              ^lc_64:\n";
  emit_coop_sort("k64", true);
  out << "                spirv.Branch ^lc_dt_d\n"
      << "              ^lc_32:\n";
  emit_coop_sort("k32", false);
  out << "                spirv.Branch ^lc_dt_d\n"
      << "              ^lc_dt_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^lc_sd\n"
      << "            ^lc_sd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            spirv.Branch ^lc_wc\n"
      << "          ^lc_wc:\n"
      << "            %lwn = spirv.IAdd %lw, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_r, %lwn : i32\n"
      << "            spirv.Branch ^lc_wh\n"
      << "          ^lc_we:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^lc_end\n"
      << "        ^lc_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m0_all_d\n"
      // -------------------------------------------------------------------------
      // B205 Streaming 8 KB LDS TopK for N > 1024 (1 <= K <= 128, !dt_i64 && !median_mode)
      // vs Per-Wave32 Fast Paths (N <= 64, aligned AMAX_K1 ^mmf_fast, fallback ^mmf_slow)
      // -------------------------------------------------------------------------
      << "      ^m0_per_wave:\n"
      << "      %st_ngt = spirv.UGreaterThan %N, %c1024 : i32\n"
      << "      %st_kle = spirv.ULessThanEqual %K, %c128 : i32\n"
      << "      %st_kgt = spirv.UGreaterThan %K, %c0 : i32\n"
      << "      %st_n64 = spirv.LogicalNot %dt_i64 : i1\n"
      << "      %st_nkth = spirv.LogicalNot %kth_only : i1\n"
      << "      %st_nint = spirv.LogicalNot %dt_int : i1\n"
      << "      %st_k1 = spirv.IEqual %K, %c1 : i32\n"
      << "      %st_in1 = spirv.IEqual %inner, %c1 : i32\n"
      << "      %st_nowi = spirv.LogicalNot %write_idx : i1\n"
      << "      %st_m0 = spirv.LogicalAnd %not_med, %st_nkth : i1\n"
      << "      %st_m1 = spirv.LogicalAnd %st_m0, %st_nint : i1\n"
      << "      %st_m2 = spirv.LogicalAnd %st_m1, %st_k1 : i1\n"
      << "      %st_m3 = spirv.LogicalAnd %st_m2, %st_in1 : i1\n"
      << "      %st_m4 = spirv.LogicalAnd %st_m3, %st_nowi : i1\n"
      << "      %st_m5 = spirv.LogicalAnd %st_m4, %write_val : i1\n"
      << "      %st_mb = spirv.LogicalAnd %st_m5, %nan_wins : i1\n"
      << "      %st_alm = spirv.Select %dt_f32, %c3, %c7 : i1, i32\n"
      << "      %st_nb = spirv.BitwiseAnd %N, %st_alm : i32\n"
      << "      %st_ob = spirv.BitwiseAnd %src_os, %st_alm : i32\n"
      << "      %st_nal = spirv.IEqual %st_nb, %c0 : i32\n"
      << "      %st_oal = spirv.IEqual %st_ob, %c0 : i32\n"
      << "      %st_alok = spirv.LogicalAnd %st_nal, %st_oal : i1\n"
      << "      %st_is_mmf = spirv.LogicalAnd %st_mb, %st_alok : i1\n"
      << "      %st_nmmf = spirv.LogicalNot %st_is_mmf : i1\n"
      << "      %st_g0 = spirv.LogicalAnd %st_ngt, %st_kle : i1\n"
      << "      %st_g1 = spirv.LogicalAnd %st_kgt, %st_n64 : i1\n"
      << "      %st_g2 = spirv.LogicalAnd %not_med, %st_nmmf : i1\n"
      << "      %st_g3 = spirv.LogicalAnd %st_g0, %st_g1 : i1\n"
      << "      %st_go_all = spirv.LogicalAnd %st_g3, %st_g2 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %st_go_all, ^m0_stream_gt1024, ^m0_pw_real\n"
      << "      ^m0_pw_real:\n"
      << "      %row = spirv.IAdd %w4, %sg_id : i32\n"
      << "      %row_ok = spirv.ULessThan %row, %total_rows : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %row_ok, ^m0_go, ^m0_end\n"
      << "      ^m0_go:\n"
      << "        %out_i = spirv.UDiv %row, %inner_safe : i32\n"
      << "        %in_i = spirv.UMod %row, %inner_safe : i32\n"
      << "        %sb0 = spirv.IMul %out_i, %src_os : i32\n"
      << "        %sbase = spirv.IAdd %sb0, %in_i : i32\n"
      << "        %db0 = spirv.IMul %out_i, %dst_os0 : i32\n"
      << "        %dbase = spirv.IAdd %db0, %in_i : i32\n"
      << "        spirv.Store \"Function\" %v_ek, %K : i32\n"
      << "        spirv.Store \"Function\" %v_mnan, %false_b : i1\n"
      << "        spirv.Store \"Function\" %v_mnidx, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %median_mode, ^med_pre, ^med_pred\n"
      << "        ^med_pre:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_int, ^med_i32, ^med_flt\n"
      << "          ^med_i32:\n"
      << "            %mi_p1 = spirv.IAdd %N, %c1 : i32\n"
      << "            %mi_k0 = spirv.ShiftRightLogical %mi_p1, %c1 : i32, i32\n"
      << "            %mi_kz = spirv.IEqual %mi_k0, %c0 : i32\n"
      << "            %mi_ek = spirv.Select %mi_kz, %c1, %mi_k0 : i1, i32\n"
      << "            spirv.Store \"Function\" %v_ek, %mi_ek : i32\n"
      << "            spirv.Branch ^med_dtd\n"
      << "          ^med_flt:\n"
      << "            spirv.Store \"Function\" %v_ncnt, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_fnan, %c_m1 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^mn_jh\n"
      << "            ^mn_jh:\n"
      << "              %mn_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %mn_lt = spirv.ULessThan %mn_j, %N : i32\n"
      << "              spirv.BranchConditional %mn_lt, ^mn_jb, ^mn_je\n"
      << "            ^mn_jb:\n"
      << "              %mn_ji = spirv.IMul %mn_j, %inner : i32\n"
      << "              %mn_so = spirv.IAdd %sbase, %mn_ji : i32\n";
  emit_load_key("mn", "%b2_f32", "%b2_i16", "%b2_i32", "%mn_so", "%mn_k", "%mn_kl");
  out << "              %mn_isn = spirv.IEqual %mn_k, %c_nan_key : i32\n"
      << "              %mn_inc = spirv.Select %mn_isn, %c1, %c0 : i1, i32\n"
      << "              %mn_c0 = spirv.Load \"Function\" %v_ncnt : i32\n"
      << "              %mn_c1 = spirv.IAdd %mn_c0, %mn_inc : i32\n"
      << "              spirv.Store \"Function\" %v_ncnt, %mn_c1 : i32\n"
      << "              %mn_f0 = spirv.Load \"Function\" %v_fnan : i32\n"
      << "              %mn_cand = spirv.Select %mn_isn, %mn_j, %c_m1 : i1, i32\n"
      << "              %mn_flt = spirv.ULessThan %mn_cand, %mn_f0 : i32\n"
      << "              %mn_f1 = spirv.Select %mn_flt, %mn_cand, %mn_f0 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_fnan, %mn_f1 : i32\n"
      << "              %mn_jn = spirv.IAdd %mn_j, %c32 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %mn_jn : i32\n"
      << "              spirv.Branch ^mn_jh\n"
      << "            ^mn_je:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %mnc_0 = spirv.Load \"Function\" %v_ncnt : i32\n"
      << "            %mnf_0 = spirv.Load \"Function\" %v_fnan : i32\n";
  const char* const mn_masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  for (int rs = 0; rs < 5; ++rs) {
    const std::string cur = std::to_string(rs);
    const std::string nxt = std::to_string(rs + 1);
    out << "            %mncp_" << cur << " = spirv.GroupNonUniformShuffleXor <Subgroup> %mnc_" << cur << ", " << mn_masks[rs] << " : i32, i32\n"
        << "            %mnfp_" << cur << " = spirv.GroupNonUniformShuffleXor <Subgroup> %mnf_" << cur << ", " << mn_masks[rs] << " : i32, i32\n"
        << "            %mnc_" << nxt << " = spirv.IAdd %mnc_" << cur << ", %mncp_" << cur << " : i32\n"
        << "            %mnfl_" << cur << " = spirv.ULessThan %mnfp_" << cur << ", %mnf_" << cur << " : i32\n"
        << "            %mnf_" << nxt << " = spirv.Select %mnfl_" << cur << ", %mnfp_" << cur << ", %mnf_" << cur << " : i1, i32\n";
  }
  out << "            %tot_nan = spirv.GroupNonUniformShuffle <Subgroup> %mnc_5, %c0 : i32, i32\n"
      << "            %fst_nan = spirv.GroupNonUniformShuffle <Subgroup> %mnf_5, %c0 : i32, i32\n"
      << "            %has_nan = spirv.INotEqual %tot_nan, %c0 : i32\n"
      << "            %val_cnt = spirv.ISub %N, %tot_nan : i32\n"
      << "            %not_ign = spirv.LogicalNot %ignore_nan : i1\n"
      << "            %rn_reg = spirv.LogicalAnd %not_ign, %has_nan : i1\n"
      << "            %vc_z = spirv.IEqual %val_cnt, %c0 : i32\n"
      << "            %rn_all = spirv.LogicalAnd %ignore_nan, %vc_z : i1\n"
      << "            %rn_any = spirv.LogicalOr %rn_reg, %rn_all : i1\n"
      << "            %rn_idx = spirv.Select %rn_reg, %fst_nan, %c0 : i1, i32\n"
      << "            %eff_n = spirv.Select %ignore_nan, %val_cnt, %N : i1, i32\n"
      << "            %mf_p1 = spirv.IAdd %eff_n, %c1 : i32\n"
      << "            %mf_k0 = spirv.ShiftRightLogical %mf_p1, %c1 : i32, i32\n"
      << "            %mf_kz = spirv.IEqual %mf_k0, %c0 : i32\n"
      << "            %mf_ek = spirv.Select %mf_kz, %c1, %mf_k0 : i1, i32\n"
      << "            spirv.Store \"Function\" %v_mnan, %rn_any : i1\n"
      << "            spirv.Store \"Function\" %v_mnidx, %rn_idx : i32\n"
      << "            spirv.Store \"Function\" %v_ek, %mf_ek : i32\n"
      << "            spirv.Branch ^med_dtd\n"
      << "          ^med_dtd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^med_pred\n"
      << "        ^med_pred:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %med_nan = spirv.Load \"Function\" %v_mnan : i1\n"
      << "        %eff_k = spirv.Load \"Function\" %v_ek : i32\n"
      << "        %kth_rank = spirv.ISub %eff_k, %c1 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %med_nan, ^m0_mnan, ^m0_sort\n"
      << "        ^m0_mnan:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %lane0, ^m0_mn_w, ^m0_mn_e\n"
      << "          ^m0_mn_w:\n"
      << "            %mn_idxv = spirv.Load \"Function\" %v_mnidx : i32\n";
  emit_write_med_nan("pw", "%dbase", "%mn_idxv");
  out << "            spirv.Branch ^m0_mn_e\n"
      << "          ^m0_mn_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m0_ms_d\n"
      << "        ^m0_sort:\n"
      << "        %n_le32 = spirv.ULessThanEqual %N, %c32 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %n_le32, ^fast32, ^gt32_chk\n"
      << "        ^fast32:\n"
      << "          spirv.Store \"Function\" %v_bk, %k_sent : i32\n"
      << "          spirv.Store \"Function\" %v_bkl, %k_sent : i32\n"
      << "          spirv.Store \"Function\" %v_bi, %c_m1 : i32\n"
      << "          %l_lt_n = spirv.ULessThan %lane, %N : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %l_lt_n, ^f32_ld, ^f32_lde\n"
      << "          ^f32_ld:\n"
      << "            %f_li = spirv.IMul %lane, %inner : i32\n"
      << "            %f_so = spirv.IAdd %sbase, %f_li : i32\n";
  emit_load_key("f32", "%b2_f32", "%b2_i16", "%b2_i32", "%f_so", "%f_k", "%f_kl");
  out << "            spirv.Store \"Function\" %v_bk, %f_k : i32\n"
      << "            spirv.Store \"Function\" %v_bkl, %f_kl : i32\n"
      << "            spirv.Store \"Function\" %v_bi, %lane : i32\n"
      << "            spirv.Branch ^f32_lde\n"
      << "          ^f32_lde:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %bk_0 = spirv.Load \"Function\" %v_bk : i32\n"
      << "          %bkl_0 = spirv.Load \"Function\" %v_bkl : i32\n"
      << "          %bi_0 = spirv.Load \"Function\" %v_bi : i32\n";
  std::string f32_ok, f32_okl, f32_oi;
  emit_w32_sort("f32", true, "%true_b", "%bk_0", "%bkl_0", "%bi_0", f32_ok, f32_okl, f32_oi);
  out << "          %l_lt_k = spirv.ULessThan %lane, %eff_k : i32\n"
      << "          %l_eq_k = spirv.IEqual %lane, %kth_rank : i32\n"
      << "          %l_sel = spirv.Select %kth_only, %l_eq_k, %l_lt_k : i1, i1\n"
      << "          %bi_ok = spirv.INotEqual " << f32_oi << ", %c_m1 : i32\n"
      << "          %f_wr = spirv.LogicalAnd %l_sel, %bi_ok : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %f_wr, ^f32_st, ^f32_ste\n"
      << "          ^f32_st:\n"
      << "            %f_si = spirv.IMul " << f32_oi << ", %inner : i32\n"
      << "            %f_sof = spirv.IAdd %sbase, %f_si : i32\n"
      << "            %f_di0 = spirv.IMul %lane, %inner : i32\n"
      << "            %f_di = spirv.Select %kth_only, %c0, %f_di0 : i1, i32\n"
      << "            %f_dof = spirv.IAdd %dbase, %f_di : i32\n";
  emit_copy_out("f32", "%f_sof", "%f_dof", f32_oi);
  out << "            spirv.Branch ^f32_ste\n"
      << "          ^f32_ste:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m0_pd\n"
      << "        ^gt32_chk:\n"
      << "          %n_le64 = spirv.ULessThanEqual %N, %c64 : i32\n"
      << "          %ek_gt1 = spirv.UGreaterThan %eff_k, %c1 : i32\n"
      << "          %f64_go = spirv.LogicalAnd %n_le64, %ek_gt1 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %f64_go, ^fast64, ^iter_gt32\n"
      << "          ^fast64:\n"
      << "            %l0_li = spirv.IMul %lane, %inner : i32\n"
      << "            %l0_so = spirv.IAdd %sbase, %l0_li : i32\n";
  emit_load_key("f64a", "%b2_f32", "%b2_i16", "%b2_i32", "%l0_so", "%f64_k0", "%f64_kl0");
  out << "            spirv.Store \"Function\" %v_bk1, %k_sent : i32\n"
      << "            spirv.Store \"Function\" %v_bkl1, %k_sent : i32\n"
      << "            spirv.Store \"Function\" %v_bi1, %c_m1 : i32\n"
      << "            %l1_idx = spirv.IAdd %lane, %c32 : i32\n"
      << "            %l1_in = spirv.ULessThan %l1_idx, %N : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %l1_in, ^f64_ld1, ^f64_ld1e\n"
      << "            ^f64_ld1:\n"
      << "              %l1_li = spirv.IMul %l1_idx, %inner : i32\n"
      << "              %l1_so = spirv.IAdd %sbase, %l1_li : i32\n";
  emit_load_key("f64b", "%b2_f32", "%b2_i16", "%b2_i32", "%l1_so", "%f64_k1r", "%f64_kl1r");
  out << "              spirv.Store \"Function\" %v_bk1, %f64_k1r : i32\n"
      << "              spirv.Store \"Function\" %v_bkl1, %f64_kl1r : i32\n"
      << "              spirv.Store \"Function\" %v_bi1, %l1_idx : i32\n"
      << "              spirv.Branch ^f64_ld1e\n"
      << "            ^f64_ld1e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %f64_k1 = spirv.Load \"Function\" %v_bk1 : i32\n"
      << "            %f64_kl1 = spirv.Load \"Function\" %v_bkl1 : i32\n"
      << "            %f64_i1 = spirv.Load \"Function\" %v_bi1 : i32\n";
  std::string s0_k, s0_kl, s0_i, s1_k, s1_kl, s1_i;
  emit_w32_sort("f64s0", true, "%true_b", "%f64_k0", "%f64_kl0", "%lane", s0_k, s0_kl, s0_i);
  emit_w32_sort("f64s1", true, "%false_b", "%f64_k1", "%f64_kl1", "%f64_i1", s1_k, s1_kl, s1_i);
  emit_better("f64x", s0_k, s0_kl, s0_i, s1_k, s1_kl, s1_i, "%f64_0b");
  out << "            %f64_m0k = spirv.Select %f64_0b, " << s0_k << ", " << s1_k << " : i1, i32\n"
      << "            %f64_m0kl = spirv.Select %f64_0b, " << s0_kl << ", " << s1_kl << " : i1, i32\n"
      << "            %f64_m0i = spirv.Select %f64_0b, " << s0_i << ", " << s1_i << " : i1, i32\n"
      << "            %f64_m1k = spirv.Select %f64_0b, " << s1_k << ", " << s0_k << " : i1, i32\n"
      << "            %f64_m1kl = spirv.Select %f64_0b, " << s1_kl << ", " << s0_kl << " : i1, i32\n"
      << "            %f64_m1i = spirv.Select %f64_0b, " << s1_i << ", " << s0_i << " : i1, i32\n";
  std::string m0_k, m0_kl, m0_i, m1_k, m1_kl, m1_i;
  emit_w32_merge("f64m0", true, "%true_b", "%f64_m0k", "%f64_m0kl", "%f64_m0i", m0_k, m0_kl, m0_i);
  out << "            %f64_lt0 = spirv.ULessThan %lane, %eff_k : i32\n"
      << "            %f64_eq0 = spirv.IEqual %lane, %kth_rank : i32\n"
      << "            %f64_s0 = spirv.Select %kth_only, %f64_eq0, %f64_lt0 : i1, i1\n"
      << "            %f64_ok0 = spirv.INotEqual " << m0_i << ", %c_m1 : i32\n"
      << "            %f64_w0 = spirv.LogicalAnd %f64_s0, %f64_ok0 : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %f64_w0, ^f64_st0, ^f64_st0e\n"
      << "            ^f64_st0:\n"
      << "              %f64_si0 = spirv.IMul " << m0_i << ", %inner : i32\n"
      << "              %f64_so0 = spirv.IAdd %sbase, %f64_si0 : i32\n"
      << "              %f64_di00 = spirv.IMul %lane, %inner : i32\n"
      << "              %f64_di0 = spirv.Select %kth_only, %c0, %f64_di00 : i1, i32\n"
      << "              %f64_do0 = spirv.IAdd %dbase, %f64_di0 : i32\n";
  emit_copy_out("f64_0", "%f64_so0", "%f64_do0", m0_i);
  out << "              spirv.Branch ^f64_st0e\n"
      << "            ^f64_st0e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %f64_need1 = spirv.UGreaterThan %eff_k, %c32 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %f64_need1, ^f64_hi, ^f64_hie\n"
      << "            ^f64_hi:\n";
  emit_w32_merge("f64m1", true, "%true_b", "%f64_m1k", "%f64_m1kl", "%f64_m1i", m1_k, m1_kl, m1_i);
  out << "              %f64_lt1 = spirv.ULessThan %l1_idx, %eff_k : i32\n"
      << "              %f64_eq1 = spirv.IEqual %l1_idx, %kth_rank : i32\n"
      << "              %f64_s1 = spirv.Select %kth_only, %f64_eq1, %f64_lt1 : i1, i1\n"
      << "              %f64_ok1 = spirv.INotEqual " << m1_i << ", %c_m1 : i32\n"
      << "              %f64_w1 = spirv.LogicalAnd %f64_s1, %f64_ok1 : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %f64_w1, ^f64_st1, ^f64_st1e\n"
      << "              ^f64_st1:\n"
      << "                %f64_si1 = spirv.IMul " << m1_i << ", %inner : i32\n"
      << "                %f64_so1 = spirv.IAdd %sbase, %f64_si1 : i32\n"
      << "                %f64_di10 = spirv.IMul %l1_idx, %inner : i32\n"
      << "                %f64_di1 = spirv.Select %kth_only, %c0, %f64_di10 : i1, i32\n"
      << "                %f64_do1 = spirv.IAdd %dbase, %f64_di1 : i32\n";
  emit_copy_out("f64_1", "%f64_so1", "%f64_do1", m1_i);
  out << "                spirv.Branch ^f64_st1e\n"
      << "              ^f64_st1e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^f64_hie\n"
      << "            ^f64_hie:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^gt32_d\n"
      << "          ^iter_gt32:\n"
      << "          %mmf_not_kth = spirv.LogicalNot %kth_only : i1\n"
      << "          %mmf_not_int = spirv.LogicalNot %dt_int : i1\n"
      << "          %mmf_k1 = spirv.IEqual %K, %c1 : i32\n"
      << "          %mmf_in1 = spirv.IEqual %inner, %c1 : i32\n"
      << "          %mmf_nowi = spirv.LogicalNot %write_idx : i1\n"
      << "          %mmf_a0 = spirv.LogicalAnd %not_med, %mmf_not_kth : i1\n"
      << "          %mmf_a1 = spirv.LogicalAnd %mmf_a0, %mmf_not_int : i1\n"
      << "          %mmf_a2 = spirv.LogicalAnd %mmf_a1, %mmf_k1 : i1\n"
      << "          %mmf_a3 = spirv.LogicalAnd %mmf_a2, %mmf_in1 : i1\n"
      << "          %mmf_a4 = spirv.LogicalAnd %mmf_a3, %mmf_nowi : i1\n"
      << "          %mmf_a5 = spirv.LogicalAnd %mmf_a4, %write_val : i1\n"
      << "          %mmf_a6 = spirv.LogicalAnd %mmf_a5, %nan_wins : i1\n"
      << "          %mmf_al_m = spirv.Select %dt_f32, %c3, %c7 : i1, i32\n"
      << "          %mmf_al_b = spirv.BitwiseAnd %sbase, %mmf_al_m : i32\n"
      << "          %mmf_al_ok = spirv.IEqual %mmf_al_b, %c0 : i32\n"
      << "          %mmf_go = spirv.LogicalAnd %mmf_a6, %mmf_al_ok : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %mmf_go, ^mmf_fast, ^mmf_slow\n"
      << "          ^mmf_fast:\n"
      << "            %mmf_init_i = spirv.Select %largest, %c_ninf, %c_inf : i1, i32\n"
      << "            %mmf_init_f = spirv.Bitcast %mmf_init_i : i32 to f32\n"
      << "            spirv.Store \"Function\" %v_macc, %mmf_init_f : f32\n"
      << "            spirv.Store \"Function\" %v_mnan_i, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^mmf_f32, ^mmf_16\n"
      << "            ^mmf_f32:\n"
      << "              %mf32_n4 = spirv.ShiftRightLogical %N, %c2 : i32, i32\n"
      << "              %mf32_sb4 = spirv.ShiftRightLogical %sbase, %c2 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^mf32_h\n"
      << "              ^mf32_h:\n"
      << "                %mf32_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mf32_lt = spirv.ULessThan %mf32_j, %mf32_n4 : i32\n"
      << "                spirv.BranchConditional %mf32_lt, ^mf32_b, ^mf32_e\n"
      << "              ^mf32_b:\n"
      << "                %mf32_vi = spirv.IAdd %mf32_sb4, %mf32_j : i32\n"
      << "                %mf32_vp = spirv.AccessChain %b2_v4f[%c0, %mf32_vi] : " << sbV4F << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %mf32_v = spirv.Load \"StorageBuffer\" %mf32_vp : vector<4xf32>\n"
      << "                %mf32_e0 = spirv.CompositeExtract %mf32_v[0 : i32] : vector<4xf32>\n"
      << "                %mf32_e1 = spirv.CompositeExtract %mf32_v[1 : i32] : vector<4xf32>\n"
      << "                %mf32_e2 = spirv.CompositeExtract %mf32_v[2 : i32] : vector<4xf32>\n"
      << "                %mf32_e3 = spirv.CompositeExtract %mf32_v[3 : i32] : vector<4xf32>\n"
      << "                %mf32_n0 = spirv.FUnordNotEqual %mf32_e0, %mf32_e0 : f32\n"
      << "                %mf32_n1 = spirv.FUnordNotEqual %mf32_e1, %mf32_e1 : f32\n"
      << "                %mf32_n2 = spirv.FUnordNotEqual %mf32_e2, %mf32_e2 : f32\n"
      << "                %mf32_n3 = spirv.FUnordNotEqual %mf32_e3, %mf32_e3 : f32\n"
      << "                %mf32_n01 = spirv.LogicalOr %mf32_n0, %mf32_n1 : i1\n"
      << "                %mf32_n23 = spirv.LogicalOr %mf32_n2, %mf32_n3 : i1\n"
      << "                %mf32_na = spirv.LogicalOr %mf32_n01, %mf32_n23 : i1\n"
      << "                %mf32_ni = spirv.Select %mf32_na, %c1, %c0 : i1, i32\n"
      << "                %mf32_np = spirv.Load \"Function\" %v_mnan_i : i32\n"
      << "                %mf32_nn = spirv.BitwiseOr %mf32_np, %mf32_ni : i32\n"
      << "                spirv.Store \"Function\" %v_mnan_i, %mf32_nn : i32\n"
      << "                %mf32_x01 = spirv.GL.FMax %mf32_e0, %mf32_e1 : f32\n"
      << "                %mf32_x23 = spirv.GL.FMax %mf32_e2, %mf32_e3 : f32\n"
      << "                %mf32_xm = spirv.GL.FMax %mf32_x01, %mf32_x23 : f32\n"
      << "                %mf32_m01 = spirv.GL.FMin %mf32_e0, %mf32_e1 : f32\n"
      << "                %mf32_m23 = spirv.GL.FMin %mf32_e2, %mf32_e3 : f32\n"
      << "                %mf32_mm = spirv.GL.FMin %mf32_m01, %mf32_m23 : f32\n"
      << "                %mf32_cur = spirv.Load \"Function\" %v_macc : f32\n"
      << "                %mf32_ax = spirv.GL.FMax %mf32_cur, %mf32_xm : f32\n"
      << "                %mf32_an = spirv.GL.FMin %mf32_cur, %mf32_mm : f32\n"
      << "                %mf32_nx = spirv.Select %largest, %mf32_ax, %mf32_an : i1, f32\n"
      << "                spirv.Store \"Function\" %v_macc, %mf32_nx : f32\n"
      << "                %mf32_jn = spirv.IAdd %mf32_j, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mf32_jn : i32\n"
      << "                spirv.Branch ^mf32_h\n"
      << "              ^mf32_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %mf32_tb = spirv.ShiftLeftLogical %mf32_n4, %c2 : i32, i32\n"
      << "              %mf32_t0 = spirv.IAdd %mf32_tb, %lane : i32\n"
      << "              spirv.Store \"Function\" %v_j, %mf32_t0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^mf32t_h\n"
      << "              ^mf32t_h:\n"
      << "                %mf32t_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mf32t_lt = spirv.ULessThan %mf32t_j, %N : i32\n"
      << "                spirv.BranchConditional %mf32t_lt, ^mf32t_b, ^mf32t_e\n"
      << "              ^mf32t_b:\n"
      << "                %mf32t_si = spirv.IAdd %sbase, %mf32t_j : i32\n"
      << "                %mf32t_p = spirv.AccessChain %b2_f32[%c0, %mf32t_si] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                %mf32t_e = spirv.Load \"StorageBuffer\" %mf32t_p : f32\n"
      << "                %mf32t_na = spirv.FUnordNotEqual %mf32t_e, %mf32t_e : f32\n"
      << "                %mf32t_ni = spirv.Select %mf32t_na, %c1, %c0 : i1, i32\n"
      << "                %mf32t_np = spirv.Load \"Function\" %v_mnan_i : i32\n"
      << "                %mf32t_nn = spirv.BitwiseOr %mf32t_np, %mf32t_ni : i32\n"
      << "                spirv.Store \"Function\" %v_mnan_i, %mf32t_nn : i32\n"
      << "                %mf32t_cur = spirv.Load \"Function\" %v_macc : f32\n"
      << "                %mf32t_ax = spirv.GL.FMax %mf32t_cur, %mf32t_e : f32\n"
      << "                %mf32t_an = spirv.GL.FMin %mf32t_cur, %mf32t_e : f32\n"
      << "                %mf32t_nx = spirv.Select %largest, %mf32t_ax, %mf32t_an : i1, f32\n"
      << "                spirv.Store \"Function\" %v_macc, %mf32t_nx : f32\n"
      << "                %mf32t_jn = spirv.IAdd %mf32t_j, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mf32t_jn : i32\n"
      << "                spirv.Branch ^mf32t_h\n"
      << "              ^mf32t_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^mmf_red\n"
      << "            ^mmf_16:\n"
      << "              %mf16_n8 = spirv.ShiftRightLogical %N, %c3 : i32, i32\n"
      << "              %mf16_sb8 = spirv.ShiftRightLogical %sbase, %c3 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^mf16_h\n"
      << "              ^mf16_h:\n"
      << "                %mf16_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mf16_lt = spirv.ULessThan %mf16_j, %mf16_n8 : i32\n"
      << "                spirv.BranchConditional %mf16_lt, ^mf16_b, ^mf16_e\n"
      << "              ^mf16_b:\n"
      << "                %mf16_vi = spirv.IAdd %mf16_sb8, %mf16_j : i32\n"
      << "                %mf16_vp = spirv.AccessChain %b2_v4i[%c0, %mf16_vi] : " << sbV4I << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %mf16_v = spirv.Load \"StorageBuffer\" %mf16_vp : vector<4xi32>\n";
  for (int w = 0; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    out << "                %m16_w" << ws << " = spirv.CompositeExtract %mf16_v[" << ws << " : i32] : vector<4xi32>\n"
        << "                %m16_bl" << ws << " = spirv.ShiftLeftLogical %m16_w" << ws << ", %c16 : i32, i32\n"
        << "                %m16_bh" << ws << " = spirv.BitwiseAnd %m16_w" << ws << ", %c_hi16 : i32\n"
        << "                %m16_bfl" << ws << " = spirv.Bitcast %m16_bl" << ws << " : i32 to f32\n"
        << "                %m16_bfh" << ws << " = spirv.Bitcast %m16_bh" << ws << " : i32 to f32\n"
        << "                %m16_h2" << ws << " = spirv.Bitcast %m16_w" << ws << " : i32 to vector<2xf16>\n"
        << "                %m16_f2" << ws << " = spirv.FConvert %m16_h2" << ws << " : vector<2xf16> to vector<2xf32>\n"
        << "                %m16_ffl" << ws << " = spirv.CompositeExtract %m16_f2" << ws << "[0 : i32] : vector<2xf32>\n"
        << "                %m16_ffh" << ws << " = spirv.CompositeExtract %m16_f2" << ws << "[1 : i32] : vector<2xf32>\n"
        << "                %m16_e" << (2 * w) << " = spirv.Select %dt_bf, %m16_bfl" << ws << ", %m16_ffl" << ws << " : i1, f32\n"
        << "                %m16_e" << (2 * w + 1) << " = spirv.Select %dt_bf, %m16_bfh" << ws << ", %m16_ffh" << ws << " : i1, f32\n"
        << "                %m16_nl" << ws << " = spirv.FUnordNotEqual %m16_e" << (2 * w) << ", %m16_e" << (2 * w) << " : f32\n"
        << "                %m16_nh" << ws << " = spirv.FUnordNotEqual %m16_e" << (2 * w + 1) << ", %m16_e" << (2 * w + 1) << " : f32\n"
        << "                %m16_nw" << ws << " = spirv.LogicalOr %m16_nl" << ws << ", %m16_nh" << ws << " : i1\n"
        << "                %m16_xw" << ws << " = spirv.GL.FMax %m16_e" << (2 * w) << ", %m16_e" << (2 * w + 1) << " : f32\n"
        << "                %m16_mw" << ws << " = spirv.GL.FMin %m16_e" << (2 * w) << ", %m16_e" << (2 * w + 1) << " : f32\n";
  }
  out << "                %m16_n01 = spirv.LogicalOr %m16_nw0, %m16_nw1 : i1\n"
      << "                %m16_n23 = spirv.LogicalOr %m16_nw2, %m16_nw3 : i1\n"
      << "                %m16_na = spirv.LogicalOr %m16_n01, %m16_n23 : i1\n"
      << "                %m16_ni = spirv.Select %m16_na, %c1, %c0 : i1, i32\n"
      << "                %m16_np = spirv.Load \"Function\" %v_mnan_i : i32\n"
      << "                %m16_nn = spirv.BitwiseOr %m16_np, %m16_ni : i32\n"
      << "                spirv.Store \"Function\" %v_mnan_i, %m16_nn : i32\n"
      << "                %m16_x01 = spirv.GL.FMax %m16_xw0, %m16_xw1 : f32\n"
      << "                %m16_x23 = spirv.GL.FMax %m16_xw2, %m16_xw3 : f32\n"
      << "                %m16_xm = spirv.GL.FMax %m16_x01, %m16_x23 : f32\n"
      << "                %m16_m01 = spirv.GL.FMin %m16_mw0, %m16_mw1 : f32\n"
      << "                %m16_m23 = spirv.GL.FMin %m16_mw2, %m16_mw3 : f32\n"
      << "                %m16_mm = spirv.GL.FMin %m16_m01, %m16_m23 : f32\n"
      << "                %m16_cur = spirv.Load \"Function\" %v_macc : f32\n"
      << "                %m16_ax = spirv.GL.FMax %m16_cur, %m16_xm : f32\n"
      << "                %m16_an = spirv.GL.FMin %m16_cur, %m16_mm : f32\n"
      << "                %m16_nx = spirv.Select %largest, %m16_ax, %m16_an : i1, f32\n"
      << "                spirv.Store \"Function\" %v_macc, %m16_nx : f32\n"
      << "                %mf16_jn = spirv.IAdd %mf16_j, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mf16_jn : i32\n"
      << "                spirv.Branch ^mf16_h\n"
      << "              ^mf16_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %mf16_tb = spirv.ShiftLeftLogical %mf16_n8, %c3 : i32, i32\n"
      << "              %mf16_t0 = spirv.IAdd %mf16_tb, %lane : i32\n"
      << "              spirv.Store \"Function\" %v_j, %mf16_t0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^mf16t_h\n"
      << "              ^mf16t_h:\n"
      << "                %mf16t_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mf16t_lt = spirv.ULessThan %mf16t_j, %N : i32\n"
      << "                spirv.BranchConditional %mf16t_lt, ^mf16t_b, ^mf16t_e\n"
      << "              ^mf16t_b:\n"
      << "                %mf16t_si = spirv.IAdd %sbase, %mf16t_j : i32\n"
      << "                %mf16t_p = spirv.AccessChain %b2_i16[%c0, %mf16t_si] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %mf16t_r = spirv.Load \"StorageBuffer\" %mf16t_p : i16\n"
      << "                %mf16t_u = spirv.UConvert %mf16t_r : i16 to i32\n"
      << "                %mf16t_bi = spirv.ShiftLeftLogical %mf16t_u, %c16 : i32, i32\n"
      << "                %mf16t_bf = spirv.Bitcast %mf16t_bi : i32 to f32\n"
      << "                %mf16t_fh = spirv.Bitcast %mf16t_r : i16 to f16\n"
      << "                %mf16t_ff = spirv.FConvert %mf16t_fh : f16 to f32\n"
      << "                %mf16t_e = spirv.Select %dt_bf, %mf16t_bf, %mf16t_ff : i1, f32\n"
      << "                %mf16t_na = spirv.FUnordNotEqual %mf16t_e, %mf16t_e : f32\n"
      << "                %mf16t_ni = spirv.Select %mf16t_na, %c1, %c0 : i1, i32\n"
      << "                %mf16t_np = spirv.Load \"Function\" %v_mnan_i : i32\n"
      << "                %mf16t_nn = spirv.BitwiseOr %mf16t_np, %mf16t_ni : i32\n"
      << "                spirv.Store \"Function\" %v_mnan_i, %mf16t_nn : i32\n"
      << "                %mf16t_cur = spirv.Load \"Function\" %v_macc : f32\n"
      << "                %mf16t_ax = spirv.GL.FMax %mf16t_cur, %mf16t_e : f32\n"
      << "                %mf16t_an = spirv.GL.FMin %mf16t_cur, %mf16t_e : f32\n"
      << "                %mf16t_nx = spirv.Select %largest, %mf16t_ax, %mf16t_an : i1, f32\n"
      << "                spirv.Store \"Function\" %v_macc, %mf16t_nx : f32\n"
      << "                %mf16t_jn = spirv.IAdd %mf16t_j, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mf16t_jn : i32\n"
      << "                spirv.Branch ^mf16t_h\n"
      << "              ^mf16t_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^mmf_red\n"
      << "            ^mmf_red:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %mmr_a0 = spirv.Load \"Function\" %v_macc : f32\n"
      << "            %mmr_n0 = spirv.Load \"Function\" %v_mnan_i : i32\n";
  const char* const mm_masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  for (int rs = 0; rs < 5; ++rs) {
    const std::string c = std::to_string(rs);
    const std::string n = std::to_string(rs + 1);
    out << "            %mmr_ap" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %mmr_a" << c << ", " << mm_masks[rs] << " : f32, i32\n"
        << "            %mmr_np" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %mmr_n" << c << ", " << mm_masks[rs] << " : i32, i32\n"
        << "            %mmr_ax" << c << " = spirv.GL.FMax %mmr_a" << c << ", %mmr_ap" << c << " : f32\n"
        << "            %mmr_an" << c << " = spirv.GL.FMin %mmr_a" << c << ", %mmr_ap" << c << " : f32\n"
        << "            %mmr_a" << n << " = spirv.Select %largest, %mmr_ax" << c << ", %mmr_an" << c << " : i1, f32\n"
        << "            %mmr_n" << n << " = spirv.BitwiseOr %mmr_n" << c << ", %mmr_np" << c << " : i32\n";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %lane0, ^mmw_go, ^mmw_e\n"
      << "            ^mmw_go:\n"
      << "              %mmw_hn = spirv.INotEqual %mmr_n5, %c0 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_f32, ^mmw_32, ^mmw_16\n"
      << "              ^mmw_32:\n"
      << "                %mmw_bi = spirv.Bitcast %mmr_a5 : f32 to i32\n"
      << "                %mmw_o32 = spirv.Select %mmw_hn, %c_qnan, %mmw_bi : i1, i32\n"
      << "                %mmw_p32 = spirv.AccessChain %b0_i32[%c0, %dbase] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %mmw_p32, %mmw_o32 : i32\n"
      << "                spirv.Branch ^mmw_d\n"
      << "              ^mmw_16:\n"
      << "                %mmw_b32 = spirv.Bitcast %mmr_a5 : f32 to i32\n"
      << "                %mmw_bsh = spirv.ShiftRightLogical %mmw_b32, %c16 : i32, i32\n"
      << "                %mmw_bf = spirv.UConvert %mmw_bsh : i32 to i16\n"
      << "                %mmw_fh = spirv.FConvert %mmr_a5 : f32 to f16\n"
      << "                %mmw_f16 = spirv.Bitcast %mmw_fh : f16 to i16\n"
      << "                %mmw_v16 = spirv.Select %dt_bf, %mmw_bf, %mmw_f16 : i1, i16\n"
      << "                %mmw_q16 = spirv.Select %dt_bf, %c_qnan_bf16, %c_qnan_f16 : i1, i16\n"
      << "                %mmw_o16 = spirv.Select %mmw_hn, %mmw_q16, %mmw_v16 : i1, i16\n"
      << "                %mmw_p16 = spirv.AccessChain %b0_i16[%c0, %dbase] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %mmw_p16, %mmw_o16 : i16\n"
      << "                spirv.Branch ^mmw_d\n"
      << "              ^mmw_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^mmw_e\n"
      << "            ^mmw_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^mmf_d\n"
      << "          ^mmf_slow:\n"
      << "          spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_pk, %k_sent : i32\n"
      << "          spirv.Store \"Function\" %v_pkl, %k_sent : i32\n"
      << "          spirv.Store \"Function\" %v_pi, %c_m1 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^it_rh\n"
      << "          ^it_rh:\n"
      << "            %it_r = spirv.Load \"Function\" %v_r : i32\n"
      << "            %it_rlt = spirv.ULessThan %it_r, %eff_k : i32\n"
      << "            spirv.BranchConditional %it_rlt, ^it_rb, ^it_re\n"
      << "          ^it_rb:\n"
      << "            %it_r0 = spirv.IEqual %it_r, %c0 : i32\n"
      << "            %it_pk = spirv.Load \"Function\" %v_pk : i32\n"
      << "            %it_pkl = spirv.Load \"Function\" %v_pkl : i32\n"
      << "            %it_pi = spirv.Load \"Function\" %v_pi : i32\n"
      << "            spirv.Store \"Function\" %v_bk, %k_sent : i32\n"
      << "            spirv.Store \"Function\" %v_bkl, %k_sent : i32\n"
      << "            spirv.Store \"Function\" %v_bi, %c_m1 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^it_jh\n"
      << "            ^it_jh:\n"
      << "              %it_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %it_jlt = spirv.ULessThan %it_j, %N : i32\n"
      << "              spirv.BranchConditional %it_jlt, ^it_jb, ^it_je\n"
      << "            ^it_jb:\n"
      << "              %it_ji = spirv.IMul %it_j, %inner : i32\n"
      << "              %it_so = spirv.IAdd %sbase, %it_ji : i32\n";
  emit_load_key("it", "%b2_f32", "%b2_i16", "%b2_i32", "%it_so", "%it_k", "%it_kl");
  emit_better("it_af", "%it_pk", "%it_pkl", "%it_pi", "%it_k", "%it_kl", "%it_j", "%it_after");
  out << "              %it_el = spirv.LogicalOr %it_r0, %it_after : i1\n"
      << "              %it_cbk = spirv.Load \"Function\" %v_bk : i32\n"
      << "              %it_cbkl = spirv.Load \"Function\" %v_bkl : i32\n"
      << "              %it_cbi = spirv.Load \"Function\" %v_bi : i32\n";
  emit_better("it_im", "%it_k", "%it_kl", "%it_j", "%it_cbk", "%it_cbkl", "%it_cbi", "%it_imp");
  out << "              %it_tk = spirv.LogicalAnd %it_el, %it_imp : i1\n"
      << "              %it_nbk = spirv.Select %it_tk, %it_k, %it_cbk : i1, i32\n"
      << "              %it_nbkl = spirv.Select %it_tk, %it_kl, %it_cbkl : i1, i32\n"
      << "              %it_nbi = spirv.Select %it_tk, %it_j, %it_cbi : i1, i32\n"
      << "              spirv.Store \"Function\" %v_bk, %it_nbk : i32\n"
      << "              spirv.Store \"Function\" %v_bkl, %it_nbkl : i32\n"
      << "              spirv.Store \"Function\" %v_bi, %it_nbi : i32\n"
      << "              spirv.Branch ^it_jc\n"
      << "            ^it_jc:\n"
      << "              %it_jn = spirv.IAdd %it_j, %c32 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %it_jn : i32\n"
      << "              spirv.Branch ^it_jh\n"
      << "            ^it_je:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rk_0 = spirv.Load \"Function\" %v_bk : i32\n"
      << "            %rkl_0 = spirv.Load \"Function\" %v_bkl : i32\n"
      << "            %ri_0 = spirv.Load \"Function\" %v_bi : i32\n";
  const char* const rconsts[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  for (int rs = 0; rs < 5; ++rs) {
    const std::string cur = std::to_string(rs);
    const std::string nxt = std::to_string(rs + 1);
    out << "            %rpk_" << cur << " = spirv.GroupNonUniformShuffleXor <Subgroup> %rk_" << cur << ", " << rconsts[rs] << " : i32, i32\n"
        << "            %rpkl_" << cur << " = spirv.GroupNonUniformShuffleXor <Subgroup> %rkl_" << cur << ", " << rconsts[rs] << " : i32, i32\n"
        << "            %rpi_" << cur << " = spirv.GroupNonUniformShuffleXor <Subgroup> %ri_" << cur << ", " << rconsts[rs] << " : i32, i32\n";
    emit_better("rd" + cur, "%rpk_" + cur, "%rpkl_" + cur, "%rpi_" + cur,
                "%rk_" + cur, "%rkl_" + cur, "%ri_" + cur, "%rpw_" + cur);
    out << "            %rk_" << nxt << " = spirv.Select %rpw_" << cur << ", %rpk_" << cur << ", %rk_" << cur << " : i1, i32\n"
        << "            %rkl_" << nxt << " = spirv.Select %rpw_" << cur << ", %rpkl_" << cur << ", %rkl_" << cur << " : i1, i32\n"
        << "            %ri_" << nxt << " = spirv.Select %rpw_" << cur << ", %rpi_" << cur << ", %ri_" << cur << " : i1, i32\n";
  }
  out << "            %win_k = spirv.GroupNonUniformShuffle <Subgroup> %rk_5, %c0 : i32, i32\n"
      << "            %win_kl = spirv.GroupNonUniformShuffle <Subgroup> %rkl_5, %c0 : i32, i32\n"
      << "            %win_i = spirv.GroupNonUniformShuffle <Subgroup> %ri_5, %c0 : i32, i32\n"
      << "            %w_ok = spirv.INotEqual %win_i, %c_m1 : i32\n"
      << "            %r_eq_k = spirv.IEqual %it_r, %kth_rank : i32\n"
      << "            %r_wr = spirv.Select %kth_only, %r_eq_k, %true_b : i1, i1\n"
      << "            %w_st0 = spirv.LogicalAnd %lane0, %w_ok : i1\n"
      << "            %w_st = spirv.LogicalAnd %w_st0, %r_wr : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %w_st, ^it_st, ^it_ste\n"
      << "            ^it_st:\n"
      << "              %it_wsi = spirv.IMul %win_i, %inner : i32\n"
      << "              %it_wso = spirv.IAdd %sbase, %it_wsi : i32\n"
      << "              %it_wdi0 = spirv.IMul %it_r, %inner : i32\n"
      << "              %it_wdi = spirv.Select %kth_only, %c0, %it_wdi0 : i1, i32\n"
      << "              %it_wdo = spirv.IAdd %dbase, %it_wdi : i32\n";
  emit_copy_out("it", "%it_wso", "%it_wdo", "%win_i");
  out << "              spirv.Branch ^it_ste\n"
      << "            ^it_ste:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Store \"Function\" %v_pk, %win_k : i32\n"
      << "            spirv.Store \"Function\" %v_pkl, %win_kl : i32\n"
      << "            spirv.Store \"Function\" %v_pi, %win_i : i32\n"
      << "            spirv.Branch ^it_rc\n"
      << "          ^it_rc:\n"
      << "            %it_rn = spirv.IAdd %it_r, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_r, %it_rn : i32\n"
      << "            spirv.Branch ^it_rh\n"
      << "          ^it_re:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "            spirv.Branch ^mmf_d\n"
      << "          ^mmf_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "            spirv.Branch ^gt32_d\n"
      << "          ^gt32_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m0_pd\n"
      << "        ^m0_pd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m0_ms_d\n"
      << "        ^m0_ms_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m0_end\n"
      << "      ^m0_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "        spirv.Branch ^m0_st_d\n"
      << "      ^m0_stream_gt1024:\n";
  b205::emit_topk_stream_gt1024(out, emit_load_key, emit_better32, emit_copy_out, emit_w32_sort,
                                emit_w32_merge);
  out << "        spirv.Branch ^m0_st_d\n"
      << "      ^m0_st_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "        spirv.Branch ^m0_all_d\n"
      << "      ^m0_all_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^m_done\n"
      // =========================================================================
      // Mode 1: Global Bitonic compare-exchange step (in-place on arg0 & arg1)
      // =========================================================================
      << "    ^mode1:\n"
      << "      %m1_wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "      %m1_g = spirv.IAdd %m1_wb, %tid : i32\n"
      << "      %m1_tot = spirv.IMul %total_rows, %N : i32\n"
      << "      %m1_ok = spirv.ULessThan %m1_g, %m1_tot : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %m1_ok, ^m1_go, ^m1_end\n"
      << "      ^m1_go:\n"
      << "        %m1_i = spirv.UMod %m1_g, %N_safe : i32\n"
      << "        %m1_row = spirv.UDiv %m1_g, %N_safe : i32\n"
      << "        %m1_ixj = spirv.BitwiseXor %m1_i, %bitonic_j : i32\n"
      << "        %m1_gt = spirv.UGreaterThan %m1_ixj, %m1_i : i32\n"
      << "        %m1_lt = spirv.ULessThan %m1_ixj, %N : i32\n"
      << "        %m1_pair = spirv.LogicalAnd %m1_gt, %m1_lt : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m1_pair, ^m1_sw, ^m1_swe\n"
      << "        ^m1_sw:\n"
      << "          %m1_out = spirv.UDiv %m1_row, %inner_safe : i32\n"
      << "          %m1_in = spirv.UMod %m1_row, %inner_safe : i32\n"
      << "          %m1_b0 = spirv.IMul %m1_out, %dst_os1 : i32\n"
      << "          %m1_b = spirv.IAdd %m1_b0, %m1_in : i32\n"
      << "          %m1_ii = spirv.IMul %m1_i, %inner : i32\n"
      << "          %m1_oi = spirv.IAdd %m1_b, %m1_ii : i32\n"
      << "          %m1_ji = spirv.IMul %m1_ixj, %inner : i32\n"
      << "          %m1_oj = spirv.IAdd %m1_b, %m1_ji : i32\n";
  emit_load_key("m1i", "%b0_f32", "%b0_i16", "%b0_i32", "%m1_oi", "%m1_ki", "%m1_kil");
  emit_load_key("m1j", "%b0_f32", "%b0_i16", "%b0_i32", "%m1_oj", "%m1_kj", "%m1_kjl");
  out << "          %m1_i2 = spirv.ShiftLeftLogical %m1_oi, %c1 : i32, i32\n"
      << "          %m1_i2h = spirv.IAdd %m1_i2, %c1 : i32\n"
      << "          %m1_j2 = spirv.ShiftLeftLogical %m1_oj, %c1 : i32, i32\n"
      << "          %m1_j2h = spirv.IAdd %m1_j2, %c1 : i32\n"
      << "          %m1_pil = spirv.AccessChain %b1_i32[%c0, %m1_i2] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %m1_pih = spirv.AccessChain %b1_i32[%c0, %m1_i2h] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %m1_pjl = spirv.AccessChain %b1_i32[%c0, %m1_j2] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %m1_pjh = spirv.AccessChain %b1_i32[%c0, %m1_j2h] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %m1_il = spirv.Load \"StorageBuffer\" %m1_pil : i32\n"
      << "          %m1_jl = spirv.Load \"StorageBuffer\" %m1_pjl : i32\n"
      << "          %m1_ak = spirv.BitwiseAnd %m1_i, %bitonic_k : i32\n"
      << "          %m1_df = spirv.IEqual %m1_ak, %c0 : i32\n";
  emit_better("m1", "%m1_ki", "%m1_kil", "%m1_il", "%m1_kj", "%m1_kjl", "%m1_jl", "%m1_ib");
  out << "          %m1_do = spirv.LogicalNotEqual %m1_df, %m1_ib : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %m1_do, ^m1_ex, ^m1_exe\n"
      << "          ^m1_ex:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %write_val, ^m1_wv, ^m1_wvd\n"
      << "            ^m1_wv:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_i64, ^sw64, ^swn64\n"
      << "              ^sw64:\n"
      << "                %s64il = spirv.AccessChain %b0_i32[%c0, %m1_i2] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s64ih = spirv.AccessChain %b0_i32[%c0, %m1_i2h] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s64jl = spirv.AccessChain %b0_i32[%c0, %m1_j2] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s64jh = spirv.AccessChain %b0_i32[%c0, %m1_j2h] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %v64il = spirv.Load \"StorageBuffer\" %s64il : i32\n"
      << "                %v64ih = spirv.Load \"StorageBuffer\" %s64ih : i32\n"
      << "                %v64jl = spirv.Load \"StorageBuffer\" %s64jl : i32\n"
      << "                %v64jh = spirv.Load \"StorageBuffer\" %s64jh : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s64il, %v64jl : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s64ih, %v64jh : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s64jl, %v64il : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s64jh, %v64ih : i32\n"
      << "                spirv.Branch ^sw64d\n"
      << "              ^swn64:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_32b, ^sw32, ^sw16\n"
      << "              ^sw32:\n"
      << "                %s32i = spirv.AccessChain %b0_i32[%c0, %m1_oi] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s32j = spirv.AccessChain %b0_i32[%c0, %m1_oj] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %v32i = spirv.Load \"StorageBuffer\" %s32i : i32\n"
      << "                %v32j = spirv.Load \"StorageBuffer\" %s32j : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s32i, %v32j : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s32j, %v32i : i32\n"
      << "                spirv.Branch ^swd\n"
      << "              ^sw16:\n"
      << "                %s16i = spirv.AccessChain %b0_i16[%c0, %m1_oi] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %s16j = spirv.AccessChain %b0_i16[%c0, %m1_oj] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %v16i = spirv.Load \"StorageBuffer\" %s16i : i16\n"
      << "                %v16j = spirv.Load \"StorageBuffer\" %s16j : i16\n"
      << "                spirv.Store \"StorageBuffer\" %s16i, %v16j : i16\n"
      << "                spirv.Store \"StorageBuffer\" %s16j, %v16i : i16\n"
      << "                spirv.Branch ^swd\n"
      << "              ^swd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "                spirv.Branch ^sw64d\n"
      << "              ^sw64d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m1_wvd\n"
      << "            ^m1_wvd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %write_idx, ^m1_wi, ^m1_wid\n"
      << "            ^m1_wi:\n"
      << "              %m1_ih = spirv.Load \"StorageBuffer\" %m1_pih : i32\n"
      << "              %m1_jh = spirv.Load \"StorageBuffer\" %m1_pjh : i32\n"
      << "              spirv.Store \"StorageBuffer\" %m1_pil, %m1_jl : i32\n"
      << "              spirv.Store \"StorageBuffer\" %m1_pih, %m1_jh : i32\n"
      << "              spirv.Store \"StorageBuffer\" %m1_pjl, %m1_il : i32\n"
      << "              spirv.Store \"StorageBuffer\" %m1_pjh, %m1_ih : i32\n"
      << "              spirv.Branch ^m1_wid\n"
      << "            ^m1_wid:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m1_exe\n"
      << "          ^m1_exe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m1_swe\n"
      << "        ^m1_swe:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m1_end\n"
      << "      ^m1_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^m_done\n"
      << "    ^m_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@shKey, @shIdx, "
      << "@arg0_f32, @arg0_i32, @arg2_f32, @arg2_i32, @arg2_v4f, @arg2_v4i";
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Task 2: Multi-Tier Width Support in dwconv2d_{3x3,5x5,7x7}s1_{fwd_bwdin,bwdwt}
// =============================================================================
std::string build_b204_dwconv2d_fwd_bwdin_spirv_mlir(const compiler::Kernel& kernel, int K) {
  // Compact 7-param DepthwiseConv2d KxK s=1 p=K/2 d=1 dm=1 fwd/bwd_in (0 B LDS, 0 atomics):
  //   arg0 (W): dst (f32/bf16/f16, N*C*H*W)
  //   arg1 (R): bias (f32/bf16/f16, C; ignored unless fwd && bit 6)
  //   arg2 (R): src (f32/bf16/f16, N*C*H*W)
  //   arg3 (R): weight (f32/bf16/f16, C*K*K)
  //   arg4: flags (bits[1:0]=dt 0=f32/1=bf16/2=f16, bit2=is_bwd_in, bit6=has_bias)
  //   arg5: pack_nc = (N<<16)|(C&0xFFFF)
  //   arg6: pack_hw = (H<<16)|(W&0xFFFF)
  //   Supports ANY 1 <= N, C, H, W <= 65535:
  //     f32:      (W & 3) == 0 -> vec4 (16B, unrolled); else -> 4-px/thread guarded scalar (4B)
  //     bf16/f16: (W & 7) == 0 -> vec8 (v4i, 16B, unrolled, 0 regression on 56x56);
  //               (W & 3) == 0 -> vec4 (v2i, 8B, compact kh-loop for K>=5, unlocks 28x28);
  //               else         -> 4-px/thread shared 16b guarded scalar (2B, unlocks 14x14 & 7x7).
  //   grid_x = ceil((N * C * H * wblks) / 128), LocalSize = (128, 1, 1).
  const int R = K / 2;
  const int KK = K * K;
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
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << sbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3_f32 bind(0, 3) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg3_i16 bind(0, 3) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_f0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_row = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_kh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_c2a0 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_c2a1 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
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
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << sbV4F32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << sbV4I32 << "\n"
      << "    %b3_f32 = spirv.mlir.addressof @arg3_f32 : " << sbF32 << "\n"
      << "    %b3_i16 = spirv.mlir.addressof @arg3_i16 : " << sbI16 << "\n"
      << "    %p4 = spirv.mlir.addressof @arg4 : " << sbI32 << "\n"
      << "    %p4_0 = spirv.AccessChain %p4[%c0] : " << sbI32
      << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %flags = spirv.Load \"StorageBuffer\" %p4_0 : i32\n"
      << "    %p5 = spirv.mlir.addressof @arg5 : " << sbI32 << "\n"
      << "    %p5_0 = spirv.AccessChain %p5[%c0] : " << sbI32
      << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %pack_nc = spirv.Load \"StorageBuffer\" %p5_0 : i32\n"
      << "    %p6 = spirv.mlir.addressof @arg6 : " << sbI32 << "\n"
      << "    %p6_0 = spirv.AccessChain %p6[%c0] : " << sbI32
      << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %pack_hw = spirv.Load \"StorageBuffer\" %p6_0 : i32\n"
      << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %bwd_b = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %is_bwd = spirv.INotEqual %bwd_b, %c0 : i32\n"
      << "    %is_fwd = spirv.LogicalNot %is_bwd : i1\n"
      << "    %bi_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %bi_b = spirv.BitwiseAnd %bi_sh, %c1 : i32\n"
      << "    %has_bias = spirv.INotEqual %bi_b, %c0 : i32\n"
      << "    %use_bi = spirv.LogicalAnd %is_fwd, %has_bias : i1\n"
      << "    %N = spirv.ShiftRightLogical %pack_nc, %c16 : i32, i32\n"
      << "    %C = spirv.BitwiseAnd %pack_nc, %c_ffff : i32\n"
      << "    %H = spirv.ShiftRightLogical %pack_hw, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %pack_hw, %c_ffff : i32\n"
      << "    %HW = spirv.IMul %H, %W : i32\n"
      << "    %w_m8 = spirv.BitwiseAnd %W, %c7 : i32\n"
      << "    %w_al8 = spirv.IEqual %w_m8, %c0 : i32\n"
      << "    %w_m4 = spirv.BitwiseAnd %W, %c3 : i32\n"
      << "    %w_al4 = spirv.IEqual %w_m4, %c0 : i32\n"
      << "    %w_m2 = spirv.BitwiseAnd %W, %c1 : i32\n"
      << "    %w_al2 = spirv.IEqual %w_m2, %c0 : i32\n";

  // Helper: emit aligned vector fast path:
  //   mode_v = 0: f32 v4f (vw=4, W%4==0, unrolled)
  //   mode_v = 1: bf16/f16 v4i (vw=8, W%8==0, unrolled — exact 0-regression 56x56 fast path!)
  //   mode_v = 2: bf16/f16 v2i (vw=4, W%4==0, compact kh-loop for K>=5 -> low VGPR & small ISA!)
  auto emit_vec = [&](const std::string& dtag, int dt_mode, int mode_v) {
    const int vw = (mode_v == 1) ? 8 : 4;
    const int vsh = (mode_v == 1) ? 3 : 2;
    const char* const vecTy =
        (mode_v == 0) ? "vector<4xf32>" : ((mode_v == 1) ? "vector<4xi32>" : "vector<2xi32>");
    const char* const sbVec = (mode_v == 0) ? sbV4F32 : ((mode_v == 1) ? sbV4I32 : sbV2I32);
    const char* const b2v = (mode_v == 0) ? "%b2_v4f" : ((mode_v == 1) ? "%b2_v4i" : "%b2_v2i");
    const char* const zv = (mode_v == 0) ? "%z_v4f" : ((mode_v == 1) ? "%z_v4i" : "%z_v2i");
    const int nh = (vw == 8) ? 2 : 1;
    const bool use_kh_loop = (mode_v == 2 && K >= 5);

    out << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %W, %c" << vsh << " : i32, i32\n"
        << "      %nc_" << dtag << " = spirv.IMul %N, %C : i32\n"
        << "      %nch_" << dtag << " = spirv.IMul %nc_" << dtag << ", %H : i32\n"
        << "      %tv_" << dtag << " = spirv.IMul %nch_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "      %tok_" << dtag << " = spirv.ULessThan %gidx, %tv_" << dtag << " : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %tok_" << dtag << ", ^go_" << dtag << ", ^dn_" << dtag
        << "\n"
        << "      ^go_" << dtag << ":\n"
        << "        %wb_" << dtag << " = spirv.UMod %gidx, %wblks_" << dtag << " : i32\n"
        << "        %t0_" << dtag << " = spirv.UDiv %gidx, %wblks_" << dtag << " : i32\n"
        << "        %h_" << dtag << " = spirv.UMod %t0_" << dtag << ", %H : i32\n"
        << "        %nci_" << dtag << " = spirv.UDiv %t0_" << dtag << ", %H : i32\n"
        << "        %c_" << dtag << " = spirv.UMod %nci_" << dtag << ", %C : i32\n"
        << "        %hasl_" << dtag << " = spirv.INotEqual %wb_" << dtag << ", %c0 : i32\n"
        << "        %wbp1_" << dtag << " = spirv.IAdd %wb_" << dtag << ", %c1 : i32\n"
        << "        %hasr_" << dtag << " = spirv.ULessThan %wbp1_" << dtag << ", %wblks_" << dtag
        << " : i32\n"
        << "        %nch0_" << dtag << " = spirv.IMul %nci_" << dtag << ", %H : i32\n"
        << "        %nchv_" << dtag << " = spirv.IMul %nch0_" << dtag << ", %wblks_" << dtag
        << " : i32\n"
        << "        %wbase_" << dtag << " = spirv.IMul %c_" << dtag << ", %c_kk : i32\n";
    if (K == 3 && mode_v != 2) {
      out << "        %w0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c" << vsh
          << " : i32, i32\n"
          << "        %w0m1_" << dtag << " = spirv.ISub %w0_" << dtag << ", %c1 : i32\n"
          << "        %w0pv_" << dtag << " = spirv.IAdd %w0_" << dtag << ", %c" << vw << " : i32\n"
          << "        %nche_" << dtag << " = spirv.IMul %nci_" << dtag << ", %HW : i32\n";
    } else {
      out << "        %wbm1_" << dtag << " = spirv.ISub %wb_" << dtag << ", %c1 : i32\n"
          << "        %wbl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %wbm1_" << dtag
          << ", %wb_" << dtag << " : i1, i32\n"
          << "        %wbr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %wbp1_" << dtag
          << ", %wb_" << dtag << " : i1, i32\n";
    }
    out << "        spirv.Store \"Function\" %v_f0, %z_f : f32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %use_bi, ^bi_" << dtag << ", ^bie_" << dtag << "\n"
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
        << "        spirv.Store \"Function\" %v_c2a0, %biv_" << dtag << " : vector<4xf32>\n";
    if (nh == 2) {
      out << "        spirv.Store \"Function\" %v_c2a1, %biv_" << dtag << " : vector<4xf32>\n";
    }
    if (use_kh_loop) {
      const std::string kp = dtag + "_kl";
      out << "        spirv.Store \"Function\" %v_kh, %c0 : i32\n"
          << "        spirv.mlir.loop {\n"
          << "          spirv.Branch ^khh_" << kp << "\n"
          << "        ^khh_" << kp << ":\n"
          << "          %kh_" << kp << " = spirv.Load \"Function\" %v_kh : i32\n"
          << "          %khlt_" << kp << " = spirv.ULessThan %kh_" << kp << ", %c_k : i32\n"
          << "          spirv.BranchConditional %khlt_" << kp << ", ^khb_" << kp << ", ^khe_" << kp
          << "\n"
          << "        ^khb_" << kp << ":\n"
          << "          %hkh_" << kp << " = spirv.IAdd %h_" << dtag << ", %kh_" << kp << " : i32\n"
          << "          %hc_" << kp << " = spirv.ISub %hkh_" << kp << ", %c_r : i32\n"
          << "          %hok_" << kp << " = spirv.ULessThan %hc_" << kp << ", %H : i32\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %hok_" << kp << ", ^r_" << kp << ", ^re_" << kp
          << "\n"
          << "          ^r_" << kp << ":\n"
          << "            %hvw_" << kp << " = spirv.IMul %hc_" << kp << ", %wblks_" << dtag
          << " : i32\n"
          << "            %rb_" << kp << " = spirv.IAdd %nchv_" << dtag << ", %hvw_" << kp
          << " : i32\n"
          << "            %rc_" << kp << " = spirv.IAdd %rb_" << kp << ", %wb_" << dtag << " : i32\n"
          << "            %rl_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbl_" << dtag
          << " : i32\n"
          << "            %rr_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbr_" << dtag
          << " : i32\n"
          << "            %xcp_" << kp << " = spirv.AccessChain " << b2v << "[%c0, %rc_" << kp
          << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
          << "            %xlp_" << kp << " = spirv.AccessChain " << b2v << "[%c0, %rl_" << kp
          << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
          << "            %xrp_" << kp << " = spirv.AccessChain " << b2v << "[%c0, %rr_" << kp
          << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
          << "            %xcv_" << kp << " = spirv.Load \"StorageBuffer\" %xcp_" << kp << " : "
          << vecTy << "\n"
          << "            %xlraw_" << kp << " = spirv.Load \"StorageBuffer\" %xlp_" << kp << " : "
          << vecTy << "\n"
          << "            %xrraw_" << kp << " = spirv.Load \"StorageBuffer\" %xrp_" << kp << " : "
          << vecTy << "\n"
          << "            %xlv_" << kp << " = spirv.Select %hasl_" << dtag << ", %xlraw_" << kp
          << ", " << zv << " : i1, " << vecTy << "\n"
          << "            %xrv_" << kp << " = spirv.Select %hasr_" << dtag << ", %xrraw_" << kp
          << ", " << zv << " : i1, " << vecTy << "\n"
          << "            %trow_" << kp << " = spirv.IMul %kh_" << kp << ", %c_k : i32\n";
      std::string hl[3], hr[3], xf[4], win[10];
      b204::emit_halo_v2_16b_left(out, kp, dt_mode, R, "%xlv_" + kp, hl);
      emit_compact_p2_unpack_v2_16b(out, kp, dt_mode, "%xcv_" + kp, xf);
      b204::emit_halo_v2_16b_right(out, kp, dt_mode, R, "%xrv_" + kp, hr);
      for (int e = 0; e < R; ++e) win[e] = hl[e];
      for (int e = 0; e < 4; ++e) win[R + e] = xf[e];
      for (int e = 0; e < R; ++e) win[R + 4 + e] = hr[e];
      out << "            %ac0_" << kp << " = spirv.Load \"Function\" %v_c2a0 : vector<4xf32>\n";
      std::string cur_acc = "%ac0_" + kp;
      for (int kw = 0; kw < K; ++kw) {
        const std::string wt = kp + "_w" + std::to_string(kw);
        out << "            %ckw_" << wt << " = spirv.Constant " << kw << " : i32\n"
            << "            %ckr_" << wt << " = spirv.Constant " << (KK - 1 - kw) << " : i32\n"
            << "            %tf_" << wt << " = spirv.IAdd %trow_" << kp << ", %ckw_" << wt
            << " : i32\n"
            << "            %tr_" << wt << " = spirv.ISub %ckr_" << wt << ", %trow_" << kp
            << " : i32\n"
            << "            %wf_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tf_" << wt
            << " : i32\n"
            << "            %wr_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tr_" << wt
            << " : i32\n"
            << "            %wi_" << wt << " = spirv.Select %is_bwd, %wr_" << wt << ", %wf_" << wt
            << " : i1, i32\n";
        emit_compact_p2_load_sc(out, wt, dt_mode, "%b3_f32", "%b3_i16", "%wi_" + wt, "%wv_" + wt);
        out << "            %w4_" << wt << " = spirv.CompositeConstruct %wv_" << wt << ", %wv_"
            << wt << ", %wv_" << wt << ", %wv_" << wt
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "            %vx_" << wt << " = spirv.CompositeConstruct "
            << win[kw] << ", " << win[kw + 1] << ", " << win[kw + 2] << ", " << win[kw + 3]
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "            %an_" << wt << " = spirv.GL.Fma %w4_" << wt << ", %vx_" << wt << ", "
            << cur_acc << " : vector<4xf32>\n";
        cur_acc = "%an_" + wt;
      }
      out << "            spirv.Store \"Function\" %v_c2a0, " << cur_acc << " : vector<4xf32>\n"
          << "            spirv.Branch ^re_" << kp << "\n"
          << "          ^re_" << kp << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          spirv.Branch ^khc_" << kp << "\n"
          << "        ^khc_" << kp << ":\n"
          << "          %khn_" << kp << " = spirv.IAdd %kh_" << kp << ", %c1 : i32\n"
          << "          spirv.Store \"Function\" %v_kh, %khn_" << kp << " : i32\n"
          << "          spirv.Branch ^khh_" << kp << "\n"
          << "        ^khe_" << kp << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    } else {
      for (int kh = 0; kh < K; ++kh) {
        const std::string kp = dtag + "_k" + std::to_string(kh);
        const int dh = kh - R;
        if (dh < 0) {
          out << "        %dc_" << kp << " = spirv.Constant " << (-dh) << " : i32\n"
              << "        %hc_" << kp << " = spirv.ISub %h_" << dtag << ", %dc_" << kp << " : i32\n";
        } else if (dh == 0) {
          out << "        %hc_" << kp << " = spirv.IAdd %h_" << dtag << ", %c0 : i32\n";
        } else {
          out << "        %dc_" << kp << " = spirv.Constant " << dh << " : i32\n"
              << "        %hc_" << kp << " = spirv.IAdd %h_" << dtag << ", %dc_" << kp << " : i32\n";
        }
        out << "        %hok_" << kp << " = spirv.ULessThan %hc_" << kp << ", %H : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %hok_" << kp << ", ^r_" << kp << ", ^re_" << kp
            << "\n"
            << "        ^r_" << kp << ":\n"
            << "          %hvw_" << kp << " = spirv.IMul %hc_" << kp << ", %wblks_" << dtag
            << " : i32\n"
            << "          %rb_" << kp << " = spirv.IAdd %nchv_" << dtag << ", %hvw_" << kp
            << " : i32\n"
            << "          %rc_" << kp << " = spirv.IAdd %rb_" << kp << ", %wb_" << dtag << " : i32\n"
            << "          %xcp_" << kp << " = spirv.AccessChain " << b2v << "[%c0, %rc_" << kp
            << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
            << "          %xcv_" << kp << " = spirv.Load \"StorageBuffer\" %xcp_" << kp << " : "
            << vecTy << "\n";
        std::string win[14];
        std::string xf[8];
        if (K == 3 && mode_v != 2) {
          out << "          %he0_" << kp << " = spirv.IMul %hc_" << kp << ", %W : i32\n"
              << "          %re_" << kp << " = spirv.IAdd %nche_" << dtag << ", %he0_" << kp
              << " : i32\n"
              << "          spirv.Store \"Function\" %v_f0, %z_f : f32\n"
              << "          spirv.mlir.selection {\n"
              << "            spirv.BranchConditional %hasl_" << dtag << ", ^l_" << kp << ", ^le_"
              << kp << "\n"
              << "          ^l_" << kp << ":\n"
              << "            %li_" << kp << " = spirv.IAdd %re_" << kp << ", %w0m1_" << dtag
              << " : i32\n";
          emit_compact_p2_load_sc(out, kp + "_hl", dt_mode, "%b2_f32", "%b2_i16", "%li_" + kp,
                                  "%hlv_" + kp);
          out << "            spirv.Store \"Function\" %v_f0, %hlv_" << kp << " : f32\n"
              << "            spirv.Branch ^le_" << kp << "\n"
              << "          ^le_" << kp << ":\n"
              << "            spirv.mlir.merge\n"
              << "          }\n"
              << "          %hl_" << kp << " = spirv.Load \"Function\" %v_f0 : f32\n"
              << "          spirv.Store \"Function\" %v_row, %z_f : f32\n"
              << "          spirv.mlir.selection {\n"
              << "            spirv.BranchConditional %hasr_" << dtag << ", ^rh_" << kp << ", ^rhe_"
              << kp << "\n"
              << "          ^rh_" << kp << ":\n"
              << "            %ri_" << kp << " = spirv.IAdd %re_" << kp << ", %w0pv_" << dtag
              << " : i32\n";
          emit_compact_p2_load_sc(out, kp + "_hr", dt_mode, "%b2_f32", "%b2_i16", "%ri_" + kp,
                                  "%hrv_" + kp);
          out << "            spirv.Store \"Function\" %v_row, %hrv_" << kp << " : f32\n"
              << "            spirv.Branch ^rhe_" << kp << "\n"
              << "          ^rhe_" << kp << ":\n"
              << "            spirv.mlir.merge\n"
              << "          }\n"
              << "          %hr_" << kp << " = spirv.Load \"Function\" %v_row : f32\n";
          emit_compact_p2_unpack_v4(out, kp, dt_mode, "%xcv_" + kp, xf);
          win[0] = "%hl_" + kp;
          for (int e = 0; e < vw; ++e) win[1 + e] = xf[e];
          win[1 + vw] = "%hr_" + kp;
        } else {
          out << "          %rl_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbl_" << dtag
              << " : i32\n"
              << "          %rr_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbr_" << dtag
              << " : i32\n"
              << "          %xlp_" << kp << " = spirv.AccessChain " << b2v << "[%c0, %rl_" << kp
              << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
              << "          %xrp_" << kp << " = spirv.AccessChain " << b2v << "[%c0, %rr_" << kp
              << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
              << "          %xlraw_" << kp << " = spirv.Load \"StorageBuffer\" %xlp_" << kp << " : "
              << vecTy << "\n"
              << "          %xrraw_" << kp << " = spirv.Load \"StorageBuffer\" %xrp_" << kp << " : "
              << vecTy << "\n"
              << "          %xlv_" << kp << " = spirv.Select %hasl_" << dtag << ", %xlraw_" << kp
              << ", " << zv << " : i1, " << vecTy << "\n"
              << "          %xrv_" << kp << " = spirv.Select %hasr_" << dtag << ", %xrraw_" << kp
              << ", " << zv << " : i1, " << vecTy << "\n";
          std::string hl[3], hr[3];
          if (mode_v == 2) {
            b204::emit_halo_v2_16b_left(out, kp, dt_mode, R, "%xlv_" + kp, hl);
            emit_compact_p2_unpack_v2_16b(out, kp, dt_mode, "%xcv_" + kp, xf);
            b204::emit_halo_v2_16b_right(out, kp, dt_mode, R, "%xrv_" + kp, hr);
          } else if (K == 5) {
            emit_compact_dw5_halo2_left(out, kp, dt_mode, "%xlv_" + kp, hl);
            emit_compact_p2_unpack_v4(out, kp, dt_mode, "%xcv_" + kp, xf);
            emit_compact_dw5_halo2_right(out, kp, dt_mode, "%xrv_" + kp, hr);
          } else {
            emit_compact_dw7_halo3_left(out, kp, dt_mode, "%xlv_" + kp, hl);
            emit_compact_p2_unpack_v4(out, kp, dt_mode, "%xcv_" + kp, xf);
            emit_compact_dw7_halo3_right(out, kp, dt_mode, "%xrv_" + kp, hr);
          }
          for (int e = 0; e < R; ++e) win[e] = hl[e];
          for (int e = 0; e < vw; ++e) win[R + e] = xf[e];
          for (int e = 0; e < R; ++e) win[R + vw + e] = hr[e];
        }
        if (K == 3) {
          std::string ws[3];
          for (int kw = 0; kw < 3; ++kw) {
            const int t = kh * 3 + kw;
            const std::string wt = kp + "_w" + std::to_string(kw);
            out << "          %wf_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %c" << t
                << " : i32\n"
                << "          %wr_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %c" << (8 - t)
                << " : i32\n"
                << "          %wi_" << wt << " = spirv.Select %is_bwd, %wr_" << wt << ", %wf_" << wt
                << " : i1, i32\n";
            ws[kw] = "%wv_" + wt;
            emit_compact_p2_load_sc(out, wt, dt_mode, "%b3_f32", "%b3_i16", "%wi_" + wt, ws[kw]);
          }
          out << "          %wl4_" << kp << " = spirv.CompositeConstruct " << ws[0] << ", " << ws[0]
              << ", " << ws[0] << ", " << ws[0] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
              << "          %wm4_" << kp << " = spirv.CompositeConstruct " << ws[1] << ", " << ws[1]
              << ", " << ws[1] << ", " << ws[1] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
              << "          %wr4_" << kp << " = spirv.CompositeConstruct " << ws[2] << ", " << ws[2]
              << ", " << ws[2] << ", " << ws[2] << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
          for (int h = 0; h < nh; ++h) {
            const std::string ht = kp + "_h" + std::to_string(h);
            const char* const avar = (h == 0) ? "%v_c2a0" : "%v_c2a1";
            out << "          %ac_" << ht << " = spirv.Load \"Function\" " << avar
                << " : vector<4xf32>\n"
                << "          %vL_" << ht << " = spirv.CompositeConstruct "
                << win[h * 4 + 0] << ", " << win[h * 4 + 1] << ", " << win[h * 4 + 2] << ", "
                << win[h * 4 + 3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
                << "          %vM_" << ht << " = spirv.CompositeConstruct "
                << win[h * 4 + 1] << ", " << win[h * 4 + 2] << ", " << win[h * 4 + 3] << ", "
                << win[h * 4 + 4] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
                << "          %vR_" << ht << " = spirv.CompositeConstruct "
                << win[h * 4 + 2] << ", " << win[h * 4 + 3] << ", " << win[h * 4 + 4] << ", "
                << win[h * 4 + 5] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
                << "          %a0_" << ht << " = spirv.GL.Fma %wl4_" << kp << ", %vL_" << ht
                << ", %ac_" << ht << " : vector<4xf32>\n"
                << "          %a1_" << ht << " = spirv.GL.Fma %wm4_" << kp << ", %vM_" << ht
                << ", %a0_" << ht << " : vector<4xf32>\n"
                << "          %a2_" << ht << " = spirv.GL.Fma %wr4_" << kp << ", %vR_" << ht
                << ", %a1_" << ht << " : vector<4xf32>\n"
                << "          spirv.Store \"Function\" " << avar << ", %a2_" << ht
                << " : vector<4xf32>\n";
          }
        } else {
          for (int kw = 0; kw < K; ++kw) {
            const int t = kh * K + kw;
            const std::string wt = kp + "_w" + std::to_string(kw);
            out << "          %cf_" << wt << " = spirv.Constant " << t << " : i32\n"
                << "          %cr_" << wt << " = spirv.Constant " << (KK - 1 - t) << " : i32\n"
                << "          %wf_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %cf_" << wt
                << " : i32\n"
                << "          %wr_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %cr_" << wt
                << " : i32\n"
                << "          %wi_" << wt << " = spirv.Select %is_bwd, %wr_" << wt << ", %wf_" << wt
                << " : i1, i32\n";
            std::string wv = "%wv_" + wt;
            emit_compact_p2_load_sc(out, wt, dt_mode, "%b3_f32", "%b3_i16", "%wi_" + wt, wv);
            out << "          %w4_" << wt << " = spirv.CompositeConstruct " << wv << ", " << wv
                << ", " << wv << ", " << wv << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
            for (int h = 0; h < nh; ++h) {
              const std::string ht = wt + "_h" + std::to_string(h);
              const char* const avar = (h == 0) ? "%v_c2a0" : "%v_c2a1";
              out << "          %ac_" << ht << " = spirv.Load \"Function\" " << avar
                  << " : vector<4xf32>\n"
                  << "          %vx_" << ht << " = spirv.CompositeConstruct "
                  << win[h * 4 + 0 + kw] << ", " << win[h * 4 + 1 + kw] << ", "
                  << win[h * 4 + 2 + kw] << ", " << win[h * 4 + 3 + kw]
                  << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
                  << "          %an_" << ht << " = spirv.GL.Fma %w4_" << wt << ", %vx_" << ht
                  << ", %ac_" << ht << " : vector<4xf32>\n"
                  << "          spirv.Store \"Function\" " << avar << ", %an_" << ht
                  << " : vector<4xf32>\n";
            }
          }
        }
        out << "          spirv.Branch ^re_" << kp << "\n"
            << "        ^re_" << kp << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n";
      }
    }
    if (mode_v == 2) {
      b204::emit_store_v2_16b(out, dtag, dt_mode, "%gidx", "%v_c2a0");
    } else {
      emit_compact_p2_store_v4(out, dtag, dt_mode, "%gidx", "%v_c2a0", "%v_c2a1");
    }
    out << "        spirv.Branch ^dn_" << dtag << "\n"
        << "      ^dn_" << dtag << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  };

  // Arbitrary-W (W % 4 != 0) 4-pixel/thread path specialized per dt_mode (0=f32, 1=bf16, 2=f16),
  // using a compact kh-loop so specializing bf16 vs f16 adds <2 KB ISA & 0 VGPRs while eliminating
  // 5 dynamic conversion instructions per loaded pixel (big speedup on 14x14 and 7x7!).
  auto emit_arb = [&](const std::string& dtag, int dt_mode) {
    const int nwin = 4 + 2 * R;
    out << "      %wp3_" << dtag << " = spirv.IAdd %W, %c3 : i32\n"
        << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %wp3_" << dtag << ", %c2 : i32, i32\n"
        << "      %nc_" << dtag << " = spirv.IMul %N, %C : i32\n"
        << "      %nch_" << dtag << " = spirv.IMul %nc_" << dtag << ", %H : i32\n"
        << "      %tv_" << dtag << " = spirv.IMul %nch_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "      %tok_" << dtag << " = spirv.ULessThan %gidx, %tv_" << dtag << " : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %tok_" << dtag << ", ^go_" << dtag << ", ^dn_" << dtag
        << "\n"
        << "      ^go_" << dtag << ":\n"
        << "        %wb_" << dtag << " = spirv.UMod %gidx, %wblks_" << dtag << " : i32\n"
        << "        %t0_" << dtag << " = spirv.UDiv %gidx, %wblks_" << dtag << " : i32\n"
        << "        %h_" << dtag << " = spirv.UMod %t0_" << dtag << ", %H : i32\n"
        << "        %nci_" << dtag << " = spirv.UDiv %t0_" << dtag << ", %H : i32\n"
        << "        %c_" << dtag << " = spirv.UMod %nci_" << dtag << ", %C : i32\n"
        << "        %w0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c2 : i32, i32\n"
        << "        %nche_" << dtag << " = spirv.IMul %nci_" << dtag << ", %HW : i32\n"
        << "        %wbase_" << dtag << " = spirv.IMul %c_" << dtag << ", %c_kk : i32\n"
        << "        spirv.Store \"Function\" %v_f0, %z_f : f32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %use_bi, ^bi_" << dtag << ", ^bie_" << dtag << "\n"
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
        << "        spirv.Store \"Function\" %v_c2a0, %biv_" << dtag << " : vector<4xf32>\n"
        << "        spirv.Store \"Function\" %v_kh, %c0 : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khh_" << dtag << ":\n"
        << "          %kh_" << dtag << " = spirv.Load \"Function\" %v_kh : i32\n"
        << "          %khlt_" << dtag << " = spirv.ULessThan %kh_" << dtag << ", %c_k : i32\n"
        << "          spirv.BranchConditional %khlt_" << dtag << ", ^khb_" << dtag << ", ^khe_" << dtag
        << "\n"
        << "        ^khb_" << dtag << ":\n"
        << "          %hkh_" << dtag << " = spirv.IAdd %h_" << dtag << ", %kh_" << dtag << " : i32\n"
        << "          %hc_" << dtag << " = spirv.ISub %hkh_" << dtag << ", %c_r : i32\n"
        << "          %hok_" << dtag << " = spirv.ULessThan %hc_" << dtag << ", %H : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %hok_" << dtag << ", ^r_" << dtag << ", ^re_" << dtag
        << "\n"
        << "          ^r_" << dtag << ":\n"
        << "            %he0_" << dtag << " = spirv.IMul %hc_" << dtag << ", %W : i32\n"
        << "            %re_" << dtag << " = spirv.IAdd %nche_" << dtag << ", %he0_" << dtag
        << " : i32\n"
        << "            %trow_" << dtag << " = spirv.IMul %kh_" << dtag << ", %c_k : i32\n";
    std::string win[10];
    for (int s = 0; s < nwin; ++s) {
      const int off = s - R;
      const std::string sp = dtag + "_s" + std::to_string(s);
      if (off < 0) {
        out << "            %oc_" << sp << " = spirv.Constant " << (-off) << " : i32\n"
            << "            %wc_" << sp << " = spirv.ISub %w0_" << dtag << ", %oc_" << sp
            << " : i32\n";
      } else if (off == 0) {
        out << "            %wc_" << sp << " = spirv.IAdd %w0_" << dtag << ", %c0 : i32\n";
      } else {
        out << "            %oc_" << sp << " = spirv.Constant " << off << " : i32\n"
            << "            %wc_" << sp << " = spirv.IAdd %w0_" << dtag << ", %oc_" << sp
            << " : i32\n";
      }
      out << "            %wok_" << sp << " = spirv.ULessThan %wc_" << sp << ", %W : i32\n"
          << "            %sw_" << sp << " = spirv.Select %wok_" << sp << ", %wc_" << sp
          << ", %c0 : i1, i32\n"
          << "            %ei_" << sp << " = spirv.IAdd %re_" << dtag << ", %sw_" << sp
          << " : i32\n";
      emit_compact_p2_load_sc(out, sp, dt_mode, "%b2_f32", "%b2_i16", "%ei_" + sp, "%rv_" + sp);
      win[s] = "%wv_" + sp;
      out << "            " << win[s] << " = spirv.Select %wok_" << sp << ", %rv_" << sp
          << ", %z_f : i1, f32\n";
    }
    out << "            %ac0_" << dtag << " = spirv.Load \"Function\" %v_c2a0 : vector<4xf32>\n";
    std::string cur_acc = "%ac0_" + dtag;
    for (int kw = 0; kw < K; ++kw) {
      const std::string wt = dtag + "_kw" + std::to_string(kw);
      out << "            %ckw_" << wt << " = spirv.Constant " << kw << " : i32\n"
          << "            %ckr_" << wt << " = spirv.Constant " << (KK - 1 - kw) << " : i32\n"
          << "            %tf_" << wt << " = spirv.IAdd %trow_" << dtag << ", %ckw_" << wt
          << " : i32\n"
          << "            %tr_" << wt << " = spirv.ISub %ckr_" << wt << ", %trow_" << dtag
          << " : i32\n"
          << "            %wf_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tf_" << wt
          << " : i32\n"
          << "            %wr_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tr_" << wt
          << " : i32\n"
          << "            %wi_" << wt << " = spirv.Select %is_bwd, %wr_" << wt << ", %wf_" << wt
          << " : i1, i32\n";
      emit_compact_p2_load_sc(out, wt, dt_mode, "%b3_f32", "%b3_i16", "%wi_" + wt, "%w_" + wt);
      out << "            %w4_" << wt << " = spirv.CompositeConstruct %w_" << wt << ", %w_" << wt
          << ", %w_" << wt << ", %w_" << wt << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %vx_" << wt << " = spirv.CompositeConstruct "
          << win[kw] << ", " << win[kw + 1] << ", " << win[kw + 2] << ", " << win[kw + 3]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %an_" << wt << " = spirv.GL.Fma %w4_" << wt << ", %vx_" << wt << ", "
          << cur_acc << " : vector<4xf32>\n";
      cur_acc = "%an_" + wt;
    }
    out << "            spirv.Store \"Function\" %v_c2a0, " << cur_acc << " : vector<4xf32>\n"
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
        << "        %ohw_" << dtag << " = spirv.IMul %h_" << dtag << ", %W : i32\n"
        << "        %ore_" << dtag << " = spirv.IAdd %nche_" << dtag << ", %ohw_" << dtag
        << " : i32\n"
        << "        %fv_" << dtag << " = spirv.Load \"Function\" %v_c2a0 : vector<4xf32>\n";
    for (int j = 0; j < 4; ++j) {
      const std::string jp = dtag + "_o" + std::to_string(j);
      out << "        %fe_" << jp << " = spirv.CompositeExtract %fv_" << dtag << "[" << j
          << " : i32] : vector<4xf32>\n"
          << "        %ow_" << jp << " = spirv.IAdd %w0_" << dtag << ", %c" << j << " : i32\n"
          << "        %oi_" << jp << " = spirv.IAdd %ore_" << dtag << ", %ow_" << jp << " : i32\n";
      if (j == 0) {
        emit_compact_p2_store_sc(out, jp, dt_mode, "%oi_" + jp, "%fe_" + jp);
      } else {
        out << "        %ok_" << jp << " = spirv.ULessThan %ow_" << jp << ", %W : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %ok_" << jp << ", ^st_" << jp << ", ^ste_" << jp
            << "\n"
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

  // Even-W (W % 2 == 0 && W % 4 != 0, e.g. 14x14) u32 (2-elem packed) 4-px/thread 16b path:
  auto emit_even16 = [&](const std::string& dtag, int dt_mode) {
    const int nwin = 4 + 2 * R;
    const int dp_min = (R == 3) ? -2 : -1;
    const int dp_max = (R == 3) ? 3 : 2;
    out << "      %wp3_" << dtag << " = spirv.IAdd %W, %c3 : i32\n"
        << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %wp3_" << dtag << ", %c2 : i32, i32\n"
        << "      %whalf_" << dtag << " = spirv.ShiftRightLogical %W, %c1 : i32, i32\n"
        << "      %hwh_" << dtag << " = spirv.IMul %H, %whalf_" << dtag << " : i32\n"
        << "      %nc_" << dtag << " = spirv.IMul %N, %C : i32\n"
        << "      %nch_" << dtag << " = spirv.IMul %nc_" << dtag << ", %H : i32\n"
        << "      %tv_" << dtag << " = spirv.IMul %nch_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "      %tok_" << dtag << " = spirv.ULessThan %gidx, %tv_" << dtag << " : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %tok_" << dtag << ", ^go_" << dtag << ", ^dn_" << dtag << "\n"
        << "      ^go_" << dtag << ":\n"
        << "        %wb_" << dtag << " = spirv.UMod %gidx, %wblks_" << dtag << " : i32\n"
        << "        %t0_" << dtag << " = spirv.UDiv %gidx, %wblks_" << dtag << " : i32\n"
        << "        %h_" << dtag << " = spirv.UMod %t0_" << dtag << ", %H : i32\n"
        << "        %nci_" << dtag << " = spirv.UDiv %t0_" << dtag << ", %H : i32\n"
        << "        %c_" << dtag << " = spirv.UMod %nci_" << dtag << ", %C : i32\n"
        << "        %p0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c1 : i32, i32\n"
        << "        %nchp_" << dtag << " = spirv.IMul %nci_" << dtag << ", %hwh_" << dtag << " : i32\n"
        << "        %wbase_" << dtag << " = spirv.IMul %c_" << dtag << ", %c_kk : i32\n"
        << "        spirv.Store \"Function\" %v_f0, %z_f : f32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %use_bi, ^bi_" << dtag << ", ^bie_" << dtag << "\n"
        << "        ^bi_" << dtag << ":\n";
    emit_compact_p2_load_sc(out, dtag + "_bi", dt_mode, "%b1_f32", "%b1_i16", "%c_" + dtag, "%bv_" + dtag);
    out << "          spirv.Store \"Function\" %v_f0, %bv_" << dtag << " : f32\n"
        << "          spirv.Branch ^bie_" << dtag << "\n"
        << "        ^bie_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %bi_" << dtag << " = spirv.Load \"Function\" %v_f0 : f32\n"
        << "        %biv_" << dtag << " = spirv.CompositeConstruct %bi_" << dtag << ", %bi_" << dtag
        << ", %bi_" << dtag << ", %bi_" << dtag << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "        spirv.Store \"Function\" %v_c2a0, %biv_" << dtag << " : vector<4xf32>\n"
        << "        spirv.Store \"Function\" %v_kh, %c0 : i32\n"
        << "        spirv.mlir.loop {\n"
        << "          spirv.Branch ^khh_" << dtag << "\n"
        << "        ^khh_" << dtag << ":\n"
        << "          %kh_" << dtag << " = spirv.Load \"Function\" %v_kh : i32\n"
        << "          %khlt_" << dtag << " = spirv.ULessThan %kh_" << dtag << ", %c_k : i32\n"
        << "          spirv.BranchConditional %khlt_" << dtag << ", ^khb_" << dtag << ", ^khe_" << dtag << "\n"
        << "        ^khb_" << dtag << ":\n"
        << "          %hkh_" << dtag << " = spirv.IAdd %h_" << dtag << ", %kh_" << dtag << " : i32\n"
        << "          %hc_" << dtag << " = spirv.ISub %hkh_" << dtag << ", %c_r : i32\n"
        << "          %hok_" << dtag << " = spirv.ULessThan %hc_" << dtag << ", %H : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %hok_" << dtag << ", ^r_" << dtag << ", ^re_" << dtag << "\n"
        << "          ^r_" << dtag << ":\n"
        << "            %hp0_" << dtag << " = spirv.IMul %hc_" << dtag << ", %whalf_" << dtag << " : i32\n"
        << "            %rp_" << dtag << " = spirv.IAdd %nchp_" << dtag << ", %hp0_" << dtag << " : i32\n"
        << "            %trow_" << dtag << " = spirv.IMul %kh_" << dtag << ", %c_k : i32\n";
    std::string win[10];
    for (int dp = dp_min; dp <= dp_max; ++dp) {
      const std::string sp = dtag + "_p" + std::to_string(dp - dp_min);
      if (dp == 0) {
        out << "            %ei_" << sp << " = spirv.IAdd %rp_" << dtag << ", %p0_" << dtag << " : i32\n"
            << "            %lp_" << sp << " = spirv.AccessChain %b2_i32[%c0, %ei_" << sp << "] : " << sbI32Arr
            << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "            %wd_" << sp << " = spirv.Load \"StorageBuffer\" %lp_" << sp << " : i32\n";
      } else {
        if (dp < 0) {
          out << "            %pc_" << sp << " = spirv.ISub %p0_" << dtag << ", %c" << (-dp) << " : i32\n";
        } else {
          out << "            %pc_" << sp << " = spirv.IAdd %p0_" << dtag << ", %c" << dp << " : i32\n";
        }
        out << "            %pok_" << sp << " = spirv.ULessThan %pc_" << sp << ", %whalf_" << dtag << " : i32\n"
            << "            %ps_" << sp << " = spirv.Select %pok_" << sp << ", %pc_" << sp << ", %p0_" << dtag << " : i1, i32\n"
            << "            %ei_" << sp << " = spirv.IAdd %rp_" << dtag << ", %ps_" << sp << " : i32\n"
            << "            %lp_" << sp << " = spirv.AccessChain %b2_i32[%c0, %ei_" << sp << "] : " << sbI32Arr
            << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "            %rw_" << sp << " = spirv.Load \"StorageBuffer\" %lp_" << sp << " : i32\n"
            << "            %wd_" << sp << " = spirv.Select %pok_" << sp << ", %rw_" << sp << ", %c0 : i1, i32\n";
      }
      std::string f0, f1;
      b204::emit_unpack_i32_pair_16b(out, sp, dt_mode, "%wd_" + sp, f0, f1);
      const int s0 = 2 * dp + R;
      const int s1 = 2 * dp + 1 + R;
      if (s0 >= 0 && s0 < nwin) win[s0] = f0;
      if (s1 >= 0 && s1 < nwin) win[s1] = f1;
    }
    out << "            %ac0_" << dtag << " = spirv.Load \"Function\" %v_c2a0 : vector<4xf32>\n";
    std::string cur_acc = "%ac0_" + dtag;
    for (int kw = 0; kw < K; ++kw) {
      const std::string wt = dtag + "_kw" + std::to_string(kw);
      out << "            %ckw_" << wt << " = spirv.Constant " << kw << " : i32\n"
          << "            %ckr_" << wt << " = spirv.Constant " << (KK - 1 - kw) << " : i32\n"
          << "            %tf_" << wt << " = spirv.IAdd %trow_" << dtag << ", %ckw_" << wt << " : i32\n"
          << "            %tr_" << wt << " = spirv.ISub %ckr_" << wt << ", %trow_" << dtag << " : i32\n"
          << "            %wf_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tf_" << wt << " : i32\n"
          << "            %wr_" << wt << " = spirv.IAdd %wbase_" << dtag << ", %tr_" << wt << " : i32\n"
          << "            %wi_" << wt << " = spirv.Select %is_bwd, %wr_" << wt << ", %wf_" << wt << " : i1, i32\n";
      emit_compact_p2_load_sc(out, wt, dt_mode, "%b3_f32", "%b3_i16", "%wi_" + wt, "%w_" + wt);
      out << "            %w4_" << wt << " = spirv.CompositeConstruct %w_" << wt << ", %w_" << wt
          << ", %w_" << wt << ", %w_" << wt << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %vx_" << wt << " = spirv.CompositeConstruct "
          << win[kw] << ", " << win[kw + 1] << ", " << win[kw + 2] << ", " << win[kw + 3]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %an_" << wt << " = spirv.GL.Fma %w4_" << wt << ", %vx_" << wt << ", "
          << cur_acc << " : vector<4xf32>\n";
      cur_acc = "%an_" + wt;
    }
    out << "            spirv.Store \"Function\" %v_c2a0, " << cur_acc << " : vector<4xf32>\n"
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
        << "        %ohp_" << dtag << " = spirv.IMul %h_" << dtag << ", %whalf_" << dtag << " : i32\n"
        << "        %orp_" << dtag << " = spirv.IAdd %nchp_" << dtag << ", %ohp_" << dtag << " : i32\n"
        << "        %fv_" << dtag << " = spirv.Load \"Function\" %v_c2a0 : vector<4xf32>\n"
        << "        %f0_" << dtag << " = spirv.CompositeExtract %fv_" << dtag << "[0 : i32] : vector<4xf32>\n"
        << "        %f1_" << dtag << " = spirv.CompositeExtract %fv_" << dtag << "[1 : i32] : vector<4xf32>\n"
        << "        %f2_" << dtag << " = spirv.CompositeExtract %fv_" << dtag << "[2 : i32] : vector<4xf32>\n"
        << "        %f3_" << dtag << " = spirv.CompositeExtract %fv_" << dtag << "[3 : i32] : vector<4xf32>\n"
        << "        %oi0_" << dtag << " = spirv.IAdd %orp_" << dtag << ", %p0_" << dtag << " : i32\n";
    b204::emit_pack_store_i32_16b(out, dtag + "_o0", dt_mode, "%oi0_" + dtag, "%f0_" + dtag, "%f1_" + dtag);
    out << "        %p1_" << dtag << " = spirv.IAdd %p0_" << dtag << ", %c1 : i32\n"
        << "        %ok1_" << dtag << " = spirv.ULessThan %p1_" << dtag << ", %whalf_" << dtag << " : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %ok1_" << dtag << ", ^st1_" << dtag << ", ^st1e_" << dtag << "\n"
        << "        ^st1_" << dtag << ":\n"
        << "          %oi1_" << dtag << " = spirv.IAdd %orp_" << dtag << ", %p1_" << dtag << " : i32\n";
    b204::emit_pack_store_i32_16b(out, dtag + "_o1", dt_mode, "%oi1_" + dtag, "%f2_" + dtag, "%f3_" + dtag);
    out << "          spirv.Branch ^st1e_" << dtag << "\n"
        << "        ^st1e_" << dtag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^dn_" << dtag << "\n"
        << "      ^dn_" << dtag << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %dt_f32, ^dt_f32, ^dt_16\n"
      << "    ^dt_f32:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %w_al4, ^f32_v4, ^f32_arb\n"
      << "      ^f32_v4:\n";
  emit_vec("f32", 0, 0);
  out << "        spirv.Branch ^f32_wd\n"
      << "      ^f32_arb:\n";
  emit_arb("f32a", 0);
  out << "        spirv.Branch ^f32_wd\n"
      << "      ^f32_wd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^dt_d\n"
      << "    ^dt_16:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %w_al8, ^b16_v8, ^b16_n8\n"
      << "      ^b16_v8:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_bf, ^bf_v8, ^f16_v8\n"
      << "        ^bf_v8:\n";
  emit_vec("bf", 1, 1);
  out << "          spirv.Branch ^b16_v8d\n"
      << "        ^f16_v8:\n";
  emit_vec("f16", 2, 1);
  out << "          spirv.Branch ^b16_v8d\n"
      << "        ^b16_v8d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^b16_wd\n"
      << "      ^b16_n8:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %w_al4, ^b16_v4, ^b16_arb\n"
      << "        ^b16_v4:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^bf_v4, ^f16_v4\n"
      << "          ^bf_v4:\n";
  emit_vec("bf4", 1, 2);
  out << "            spirv.Branch ^b16_v4d\n"
      << "          ^f16_v4:\n";
  emit_vec("f164", 2, 2);
  out << "            spirv.Branch ^b16_v4d\n"
      << "          ^b16_v4d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b16_n8d\n"
      << "        ^b16_arb:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %w_al2, ^b16_v2, ^b16_odd\n"
      << "          ^b16_v2:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^bf_v2, ^f16_v2\n"
      << "            ^bf_v2:\n";
  emit_even16("bf2", 1);
  out << "              spirv.Branch ^b16_v2d\n"
      << "            ^f16_v2:\n";
  emit_even16("f162", 2);
  out << "              spirv.Branch ^b16_v2d\n"
      << "            ^b16_v2d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b16_arbd\n"
      << "          ^b16_odd:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^bf_arb, ^f16_arb\n"
      << "            ^bf_arb:\n";
  emit_arb("bfa", 1);
  out << "              spirv.Branch ^b16_oddd\n"
      << "            ^f16_arb:\n";
  emit_arb("f16a", 2);
  out << "              spirv.Branch ^b16_oddd\n"
      << "            ^b16_oddd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b16_arbd\n"
      << "          ^b16_arbd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b16_n8d\n"
      << "        ^b16_n8d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^b16_wd\n"
      << "      ^b16_wd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^dt_d\n"
      << "    ^dt_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, @arg0_i32, @arg0_v2i, @arg0_v4f, @arg0_v4i, "
      << "@arg1_f32, @arg1_i16, "
      << "@arg2_f32, @arg2_i16, @arg2_i32, @arg2_v2i, @arg2_v4f, @arg2_v4i, "
      << "@arg3_f32, @arg3_i16, @arg4, @arg5, @arg6\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

std::string build_b204_dwconv2d_bwdwt_spirv_mlir(const compiler::Kernel& kernel, int K) {
  // Compact 6-param DepthwiseConv2d KxK s=1 p=K/2 d=1 dm=1 bwd_wt (0 atomics):
  //   arg0 (W): grad_weight (f32/bf16/f16, C*K*K)
  //   arg1 (R): input (f32/bf16/f16, N*C*H*W)
  //   arg2 (R): grad_out (f32/bf16/f16, N*C*H*W)
  //   arg3: flags (bits[1:0]=dt 0=f32/1=bf16/2=f16)
  //   arg4: pack_nc = (N<<16)|(C&0xFFFF)
  //   arg5: pack_hw = (H<<16)|(W&0xFFFF)
  //   Supports ANY 1 <= N, C, H, W <= 65535; grid_x = C, LocalSize = (128, 1, 1).
  //   Single deduplicated Wave32 ShuffleXor + 4-warp LDS reduction epilogue keeps ISA compact!
  const int R = K / 2;
  const int KK = K * K;
  const int sh_elems = KK * 4;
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
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) {non_writable} : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << sbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << sbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << sbI32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << sbI32 << "\n"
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
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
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
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << sbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << sbV4F32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << sbV4I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << sbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << sbV4F32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << sbV4I32 << "\n"
      << "    %p3 = spirv.mlir.addressof @arg3 : " << sbI32 << "\n"
      << "    %p3_0 = spirv.AccessChain %p3[%c0] : " << sbI32
      << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %flags = spirv.Load \"StorageBuffer\" %p3_0 : i32\n"
      << "    %p4 = spirv.mlir.addressof @arg4 : " << sbI32 << "\n"
      << "    %p4_0 = spirv.AccessChain %p4[%c0] : " << sbI32
      << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %pack_nc = spirv.Load \"StorageBuffer\" %p4_0 : i32\n"
      << "    %p5 = spirv.mlir.addressof @arg5 : " << sbI32 << "\n"
      << "    %p5_0 = spirv.AccessChain %p5[%c0] : " << sbI32
      << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %pack_hw = spirv.Load \"StorageBuffer\" %p5_0 : i32\n"
      << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %N = spirv.ShiftRightLogical %pack_nc, %c16 : i32, i32\n"
      << "    %C = spirv.BitwiseAnd %pack_nc, %c_ffff : i32\n"
      << "    %H = spirv.ShiftRightLogical %pack_hw, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %pack_hw, %c_ffff : i32\n"
      << "    %HW = spirv.IMul %H, %W : i32\n"
      << "    %w_m8 = spirv.BitwiseAnd %W, %c7 : i32\n"
      << "    %w_al8 = spirv.IEqual %w_m8, %c0 : i32\n"
      << "    %w_m4 = spirv.BitwiseAnd %W, %c3 : i32\n"
      << "    %w_al4 = spirv.IEqual %w_m4, %c0 : i32\n"
      << "    %w_m2 = spirv.BitwiseAnd %W, %c1 : i32\n"
      << "    %w_al2 = spirv.IEqual %w_m2, %c0 : i32\n"
      << "    %cok = spirv.ULessThan %wid, %C : i32\n"
      << "    %hnz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %wnz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %go0 = spirv.LogicalAnd %cok, %hnz : i1\n"
      << "    %go_c = spirv.LogicalAnd %go0, %wnz : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_c, ^go_all, ^end_all\n"
      << "    ^go_all:\n";
  for (int t = 0; t < KK; ++t) {
    out << "      spirv.Store \"Function\" %v_dw" << t << ", %z_f : f32\n";
  }

  auto emit_vec_acc = [&](const std::string& dtag, int dt_mode, int mode_v) {
    const int vw = (mode_v == 1) ? 8 : 4;
    const int vsh = (mode_v == 1) ? 3 : 2;
    const char* const vecTy =
        (mode_v == 0) ? "vector<4xf32>" : ((mode_v == 1) ? "vector<4xi32>" : "vector<2xi32>");
    const char* const sbVec = (mode_v == 0) ? sbV4F32 : ((mode_v == 1) ? sbV4I32 : sbV2I32);
    const char* const b1v = (mode_v == 0) ? "%b1_v4f" : ((mode_v == 1) ? "%b1_v4i" : "%b1_v2i");
    const char* const b2v = (mode_v == 0) ? "%b2_v4f" : ((mode_v == 1) ? "%b2_v4i" : "%b2_v2i");
    const char* const zv = (mode_v == 0) ? "%z_v4f" : ((mode_v == 1) ? "%z_v4i" : "%z_v2i");
    out << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %W, %c" << vsh << " : i32, i32\n"
        << "      %hwv_" << dtag << " = spirv.IMul %H, %wblks_" << dtag << " : i32\n"
        << "      %trb_" << dtag << " = spirv.IMul %N, %hwv_" << dtag << " : i32\n"
        << "      %chv_" << dtag << " = spirv.IMul %C, %hwv_" << dtag << " : i32\n"
        << "      %cv0_" << dtag << " = spirv.IMul %wid, %hwv_" << dtag << " : i32\n";
    if (K == 3 && mode_v != 2) {
      out << "      %che_" << dtag << " = spirv.IMul %C, %HW : i32\n"
          << "      %ce0_" << dtag << " = spirv.IMul %wid, %HW : i32\n";
    }
    out << "      spirv.Store \"Function\" %v_i, %tid : i32\n"
        << "      spirv.mlir.loop {\n"
        << "        spirv.Branch ^lh_" << dtag << "\n"
        << "      ^lh_" << dtag << ":\n"
        << "        %rb_" << dtag << " = spirv.Load \"Function\" %v_i : i32\n"
        << "        %rlt_" << dtag << " = spirv.ULessThan %rb_" << dtag << ", %trb_" << dtag
        << " : i32\n"
        << "        spirv.BranchConditional %rlt_" << dtag << ", ^lb_" << dtag << ", ^le_" << dtag
        << "\n"
        << "      ^lb_" << dtag << ":\n"
        << "        %n8_" << dtag << " = spirv.UDiv %rb_" << dtag << ", %hwv_" << dtag << " : i32\n"
        << "        %n8m_" << dtag << " = spirv.IMul %n8_" << dtag << ", %hwv_" << dtag << " : i32\n"
        << "        %rem_" << dtag << " = spirv.ISub %rb_" << dtag << ", %n8m_" << dtag << " : i32\n"
        << "        %oh_" << dtag << " = spirv.UDiv %rem_" << dtag << ", %wblks_" << dtag
        << " : i32\n"
        << "        %ohm_" << dtag << " = spirv.IMul %oh_" << dtag << ", %wblks_" << dtag
        << " : i32\n"
        << "        %wb_" << dtag << " = spirv.ISub %rem_" << dtag << ", %ohm_" << dtag
        << " : i32\n"
        << "        %hasl_" << dtag << " = spirv.INotEqual %wb_" << dtag << ", %c0 : i32\n"
        << "        %wbp_" << dtag << " = spirv.IAdd %wb_" << dtag << ", %c1 : i32\n"
        << "        %hasr_" << dtag << " = spirv.ULessThan %wbp_" << dtag << ", %wblks_" << dtag
        << " : i32\n"
        << "        %ncv0_" << dtag << " = spirv.IMul %n8_" << dtag << ", %chv_" << dtag
        << " : i32\n"
        << "        %ncv_" << dtag << " = spirv.IAdd %ncv0_" << dtag << ", %cv0_" << dtag
        << " : i32\n"
        << "        %gi_" << dtag << " = spirv.IAdd %ncv_" << dtag << ", %rem_" << dtag << " : i32\n"
        << "        %gp_" << dtag << " = spirv.AccessChain " << b2v << "[%c0, %gi_" << dtag
        << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
        << "        %gv_" << dtag << " = spirv.Load \"StorageBuffer\" %gp_" << dtag << " : "
        << vecTy << "\n";
    if (K == 3 && mode_v != 2) {
      out << "        %w0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c" << vsh
          << " : i32, i32\n"
          << "        %w0m_" << dtag << " = spirv.ISub %w0_" << dtag << ", %c1 : i32\n"
          << "        %w0p_" << dtag << " = spirv.IAdd %w0_" << dtag << ", %c" << vw << " : i32\n"
          << "        %nce0_" << dtag << " = spirv.IMul %n8_" << dtag << ", %che_" << dtag
          << " : i32\n"
          << "        %nce_" << dtag << " = spirv.IAdd %nce0_" << dtag << ", %ce0_" << dtag
          << " : i32\n";
    } else {
      out << "        %wbm_" << dtag << " = spirv.ISub %wb_" << dtag << ", %c1 : i32\n"
          << "        %wbl_" << dtag << " = spirv.Select %hasl_" << dtag << ", %wbm_" << dtag
          << ", %wb_" << dtag << " : i1, i32\n"
          << "        %wbr_" << dtag << " = spirv.Select %hasr_" << dtag << ", %wbp_" << dtag
          << ", %wb_" << dtag << " : i1, i32\n";
    }
    std::string gf[8];
    if (mode_v == 2) {
      emit_compact_p2_unpack_v2_16b(out, dtag + "_g", dt_mode, "%gv_" + dtag, gf);
    } else {
      emit_compact_p2_unpack_v4(out, dtag + "_g", dt_mode, "%gv_" + dtag, gf);
    }
    for (int kh = 0; kh < K; ++kh) {
      const std::string kp = dtag + "_k" + std::to_string(kh);
      const int dh = kh - R;
      if (dh < 0) {
        out << "        %dc_" << kp << " = spirv.Constant " << (-dh) << " : i32\n"
            << "        %hc_" << kp << " = spirv.ISub %oh_" << dtag << ", %dc_" << kp << " : i32\n";
      } else if (dh == 0) {
        out << "        %hc_" << kp << " = spirv.IAdd %oh_" << dtag << ", %c0 : i32\n";
      } else {
        out << "        %dc_" << kp << " = spirv.Constant " << dh << " : i32\n"
            << "        %hc_" << kp << " = spirv.IAdd %oh_" << dtag << ", %dc_" << kp << " : i32\n";
      }
      out << "        %hok_" << kp << " = spirv.ULessThan %hc_" << kp << ", %H : i32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %hok_" << kp << ", ^r_" << kp << ", ^re_" << kp
          << "\n"
          << "        ^r_" << kp << ":\n"
          << "          %hvw_" << kp << " = spirv.IMul %hc_" << kp << ", %wblks_" << dtag
          << " : i32\n"
          << "          %rb_" << kp << " = spirv.IAdd %ncv_" << dtag << ", %hvw_" << kp << " : i32\n"
          << "          %rc_" << kp << " = spirv.IAdd %rb_" << kp << ", %wb_" << dtag << " : i32\n"
          << "          %xcp_" << kp << " = spirv.AccessChain " << b1v << "[%c0, %rc_" << kp
          << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
          << "          %xcv_" << kp << " = spirv.Load \"StorageBuffer\" %xcp_" << kp << " : "
          << vecTy << "\n";
      std::string win[14];
      std::string xf[8];
      if (K == 3 && mode_v != 2) {
        out << "          %he0_" << kp << " = spirv.IMul %hc_" << kp << ", %W : i32\n"
            << "          %re_" << kp << " = spirv.IAdd %nce_" << dtag << ", %he0_" << kp
            << " : i32\n"
            << "          %rw0_" << kp << " = spirv.IAdd %re_" << kp << ", %w0_" << dtag
            << " : i32\n"
            << "          %li_raw_" << kp << " = spirv.IAdd %re_" << kp << ", %w0m_" << dtag
            << " : i32\n"
            << "          %li_" << kp << " = spirv.Select %hasl_" << dtag << ", %li_raw_" << kp
            << ", %rw0_" << kp << " : i1, i32\n";
        emit_compact_p2_load_sc(out, kp + "_hl", dt_mode, "%b1_f32", "%b1_i16", "%li_" + kp,
                                "%hlv_" + kp);
        out << "          %hl_" << kp << " = spirv.Select %hasl_" << dtag << ", %hlv_" << kp
            << ", %z_f : i1, f32\n"
            << "          %ri_raw_" << kp << " = spirv.IAdd %re_" << kp << ", %w0p_" << dtag
            << " : i32\n"
            << "          %ri_" << kp << " = spirv.Select %hasr_" << dtag << ", %ri_raw_" << kp
            << ", %rw0_" << kp << " : i1, i32\n";
        emit_compact_p2_load_sc(out, kp + "_hr", dt_mode, "%b1_f32", "%b1_i16", "%ri_" + kp,
                                "%hrv_" + kp);
        out << "          %hr_" << kp << " = spirv.Select %hasr_" << dtag << ", %hrv_" << kp
            << ", %z_f : i1, f32\n";
        emit_compact_p2_unpack_v4(out, kp + "_x", dt_mode, "%xcv_" + kp, xf);
        win[0] = "%hl_" + kp;
        for (int e = 0; e < vw; ++e) win[1 + e] = xf[e];
        win[1 + vw] = "%hr_" + kp;
      } else {
        out << "          %rl_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbl_" << dtag
            << " : i32\n"
            << "          %rr_" << kp << " = spirv.IAdd %rb_" << kp << ", %wbr_" << dtag
            << " : i32\n"
            << "          %xlp_" << kp << " = spirv.AccessChain " << b1v << "[%c0, %rl_" << kp
            << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
            << "          %xrp_" << kp << " = spirv.AccessChain " << b1v << "[%c0, %rr_" << kp
            << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
            << "          %xlraw_" << kp << " = spirv.Load \"StorageBuffer\" %xlp_" << kp << " : "
            << vecTy << "\n"
            << "          %xrraw_" << kp << " = spirv.Load \"StorageBuffer\" %xrp_" << kp << " : "
            << vecTy << "\n"
            << "          %xlv_" << kp << " = spirv.Select %hasl_" << dtag << ", %xlraw_" << kp
            << ", " << zv << " : i1, " << vecTy << "\n"
            << "          %xrv_" << kp << " = spirv.Select %hasr_" << dtag << ", %xrraw_" << kp
            << ", " << zv << " : i1, " << vecTy << "\n";
        std::string hl[3], hr[3];
        if (mode_v == 2) {
          b204::emit_halo_v2_16b_left(out, kp, dt_mode, R, "%xlv_" + kp, hl);
          emit_compact_p2_unpack_v2_16b(out, kp + "_x", dt_mode, "%xcv_" + kp, xf);
          b204::emit_halo_v2_16b_right(out, kp, dt_mode, R, "%xrv_" + kp, hr);
        } else if (K == 5) {
          emit_compact_dw5_halo2_left(out, kp, dt_mode, "%xlv_" + kp, hl);
          emit_compact_p2_unpack_v4(out, kp + "_x", dt_mode, "%xcv_" + kp, xf);
          emit_compact_dw5_halo2_right(out, kp, dt_mode, "%xrv_" + kp, hr);
        } else {
          emit_compact_dw7_halo3_left(out, kp, dt_mode, "%xlv_" + kp, hl);
          emit_compact_p2_unpack_v4(out, kp + "_x", dt_mode, "%xcv_" + kp, xf);
          emit_compact_dw7_halo3_right(out, kp, dt_mode, "%xrv_" + kp, hr);
        }
        for (int e = 0; e < R; ++e) win[e] = hl[e];
        for (int e = 0; e < vw; ++e) win[R + e] = xf[e];
        for (int e = 0; e < R; ++e) win[R + vw + e] = hr[e];
      }
      for (int kw = 0; kw < K; ++kw) {
        const int wi = kh * K + kw;
        const std::string wt = kp + "_kw" + std::to_string(kw);
        out << "          %aa0_" << wt << " = spirv.Load \"Function\" %v_dw" << wi << " : f32\n";
        std::string cur = "%aa0_" + wt;
        for (int e = 0; e < vw; ++e) {
          const std::string nxt = "%aa_" + wt + "_" + std::to_string(e);
          out << "          " << nxt << " = spirv.GL.Fma " << gf[e] << ", " << win[e + kw] << ", "
              << cur << " : f32\n";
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

  auto emit_arb_acc = [&](const std::string& dtag, bool is_f32) {
    const int nwin = 4 + 2 * R;
    out << "      %wp3_" << dtag << " = spirv.IAdd %W, %c3 : i32\n"
        << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %wp3_" << dtag << ", %c2 : i32, i32\n"
        << "      %hwv_" << dtag << " = spirv.IMul %H, %wblks_" << dtag << " : i32\n"
        << "      %trb_" << dtag << " = spirv.IMul %N, %hwv_" << dtag << " : i32\n"
        << "      %che_" << dtag << " = spirv.IMul %C, %HW : i32\n"
        << "      %ce0_" << dtag << " = spirv.IMul %wid, %HW : i32\n"
        << "      spirv.Store \"Function\" %v_i, %tid : i32\n"
        << "      spirv.mlir.loop {\n"
        << "        spirv.Branch ^lh_" << dtag << "\n"
        << "      ^lh_" << dtag << ":\n"
        << "        %rb_" << dtag << " = spirv.Load \"Function\" %v_i : i32\n"
        << "        %rlt_" << dtag << " = spirv.ULessThan %rb_" << dtag << ", %trb_" << dtag
        << " : i32\n"
        << "        spirv.BranchConditional %rlt_" << dtag << ", ^lb_" << dtag << ", ^le_" << dtag
        << "\n"
        << "      ^lb_" << dtag << ":\n"
        << "        %n8_" << dtag << " = spirv.UDiv %rb_" << dtag << ", %hwv_" << dtag << " : i32\n"
        << "        %n8m_" << dtag << " = spirv.IMul %n8_" << dtag << ", %hwv_" << dtag << " : i32\n"
        << "        %rem_" << dtag << " = spirv.ISub %rb_" << dtag << ", %n8m_" << dtag << " : i32\n"
        << "        %oh_" << dtag << " = spirv.UDiv %rem_" << dtag << ", %wblks_" << dtag
        << " : i32\n"
        << "        %ohm_" << dtag << " = spirv.IMul %oh_" << dtag << ", %wblks_" << dtag
        << " : i32\n"
        << "        %wb_" << dtag << " = spirv.ISub %rem_" << dtag << ", %ohm_" << dtag
        << " : i32\n"
        << "        %w0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c2 : i32, i32\n"
        << "        %nce0_" << dtag << " = spirv.IMul %n8_" << dtag << ", %che_" << dtag
        << " : i32\n"
        << "        %nce_" << dtag << " = spirv.IAdd %nce0_" << dtag << ", %ce0_" << dtag
        << " : i32\n"
        << "        %ohe_" << dtag << " = spirv.IMul %oh_" << dtag << ", %W : i32\n"
        << "        %gore_" << dtag << " = spirv.IAdd %nce_" << dtag << ", %ohe_" << dtag
        << " : i32\n";
    std::string gf[4];
    for (int j = 0; j < 4; ++j) {
      const std::string gp = dtag + "_g" + std::to_string(j);
      out << "        %gw_" << gp << " = spirv.IAdd %w0_" << dtag << ", %c" << j << " : i32\n"
          << "        %gok_" << gp << " = spirv.ULessThan %gw_" << gp << ", %W : i32\n"
          << "        %gsw_" << gp << " = spirv.Select %gok_" << gp << ", %gw_" << gp
          << ", %c0 : i1, i32\n"
          << "        %gei_" << gp << " = spirv.IAdd %gore_" << dtag << ", %gsw_" << gp << " : i32\n";
      if (is_f32) {
        emit_compact_p2_load_sc(out, gp, 0, "%b2_f32", "%b2_i16", "%gei_" + gp, "%grv_" + gp);
      } else {
        b204::emit_load_sc_16b_dyn(out, gp, "%b2_i16", "%gei_" + gp, "%grv_" + gp);
      }
      gf[j] = "%gf_" + gp;
      out << "        " << gf[j] << " = spirv.Select %gok_" << gp << ", %grv_" << gp
          << ", %z_f : i1, f32\n";
    }
    for (int kh = 0; kh < K; ++kh) {
      const std::string kp = dtag + "_k" + std::to_string(kh);
      const int dh = kh - R;
      if (dh < 0) {
        out << "        %dc_" << kp << " = spirv.Constant " << (-dh) << " : i32\n"
            << "        %hc_" << kp << " = spirv.ISub %oh_" << dtag << ", %dc_" << kp << " : i32\n";
      } else if (dh == 0) {
        out << "        %hc_" << kp << " = spirv.IAdd %oh_" << dtag << ", %c0 : i32\n";
      } else {
        out << "        %dc_" << kp << " = spirv.Constant " << dh << " : i32\n"
            << "        %hc_" << kp << " = spirv.IAdd %oh_" << dtag << ", %dc_" << kp << " : i32\n";
      }
      out << "        %hok_" << kp << " = spirv.ULessThan %hc_" << kp << ", %H : i32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %hok_" << kp << ", ^r_" << kp << ", ^re_" << kp
          << "\n"
          << "        ^r_" << kp << ":\n"
          << "          %he0_" << kp << " = spirv.IMul %hc_" << kp << ", %W : i32\n"
          << "          %re_" << kp << " = spirv.IAdd %nce_" << dtag << ", %he0_" << kp << " : i32\n";
      std::string win[10];
      for (int s = 0; s < nwin; ++s) {
        const int off = s - R;
        const std::string sp = kp + "_s" + std::to_string(s);
        if (off < 0) {
          out << "          %oc_" << sp << " = spirv.Constant " << (-off) << " : i32\n"
              << "          %wc_" << sp << " = spirv.ISub %w0_" << dtag << ", %oc_" << sp
              << " : i32\n";
        } else if (off == 0) {
          out << "          %wc_" << sp << " = spirv.IAdd %w0_" << dtag << ", %c0 : i32\n";
        } else {
          out << "          %oc_" << sp << " = spirv.Constant " << off << " : i32\n"
              << "          %wc_" << sp << " = spirv.IAdd %w0_" << dtag << ", %oc_" << sp
              << " : i32\n";
        }
        out << "          %wok_" << sp << " = spirv.ULessThan %wc_" << sp << ", %W : i32\n"
            << "          %sw_" << sp << " = spirv.Select %wok_" << sp << ", %wc_" << sp
            << ", %c0 : i1, i32\n"
            << "          %ei_" << sp << " = spirv.IAdd %re_" << kp << ", %sw_" << sp << " : i32\n";
        if (is_f32) {
          emit_compact_p2_load_sc(out, sp, 0, "%b1_f32", "%b1_i16", "%ei_" + sp, "%rv_" + sp);
        } else {
          b204::emit_load_sc_16b_dyn(out, sp, "%b1_i16", "%ei_" + sp, "%rv_" + sp);
        }
        win[s] = "%wv_" + sp;
        out << "          " << win[s] << " = spirv.Select %wok_" << sp << ", %rv_" << sp
            << ", %z_f : i1, f32\n";
      }
      for (int kw = 0; kw < K; ++kw) {
        const int wi = kh * K + kw;
        const std::string wt = kp + "_kw" + std::to_string(kw);
        out << "          %aa0_" << wt << " = spirv.Load \"Function\" %v_dw" << wi << " : f32\n";
        std::string cur = "%aa0_" + wt;
        for (int e = 0; e < 4; ++e) {
          const std::string nxt = "%aa_" + wt + "_" + std::to_string(e);
          out << "          " << nxt << " = spirv.GL.Fma " << gf[e] << ", " << win[e + kw] << ", "
              << cur << " : f32\n";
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

  auto emit_even16_acc = [&](const std::string& dtag) {
    const int nwin = 4 + 2 * R;
    const int dp_min = (R == 3) ? -2 : -1;
    const int dp_max = (R == 3) ? 3 : 2;
    out << "      %wp3_" << dtag << " = spirv.IAdd %W, %c3 : i32\n"
        << "      %wblks_" << dtag << " = spirv.ShiftRightLogical %wp3_" << dtag << ", %c2 : i32, i32\n"
        << "      %whalf_" << dtag << " = spirv.ShiftRightLogical %W, %c1 : i32, i32\n"
        << "      %hwh_" << dtag << " = spirv.IMul %H, %whalf_" << dtag << " : i32\n"
        << "      %hwv_" << dtag << " = spirv.IMul %H, %wblks_" << dtag << " : i32\n"
        << "      %trb_" << dtag << " = spirv.IMul %N, %hwv_" << dtag << " : i32\n"
        << "      %chp_" << dtag << " = spirv.IMul %C, %hwh_" << dtag << " : i32\n"
        << "      %cp0_" << dtag << " = spirv.IMul %wid, %hwh_" << dtag << " : i32\n"
        << "      spirv.Store \"Function\" %v_i, %tid : i32\n"
        << "      spirv.mlir.loop {\n"
        << "        spirv.Branch ^lh_" << dtag << "\n"
        << "      ^lh_" << dtag << ":\n"
        << "        %rb_" << dtag << " = spirv.Load \"Function\" %v_i : i32\n"
        << "        %rlt_" << dtag << " = spirv.ULessThan %rb_" << dtag << ", %trb_" << dtag << " : i32\n"
        << "        spirv.BranchConditional %rlt_" << dtag << ", ^lb_" << dtag << ", ^le_" << dtag << "\n"
        << "      ^lb_" << dtag << ":\n"
        << "        %n8_" << dtag << " = spirv.UDiv %rb_" << dtag << ", %hwv_" << dtag << " : i32\n"
        << "        %n8m_" << dtag << " = spirv.IMul %n8_" << dtag << ", %hwv_" << dtag << " : i32\n"
        << "        %rem_" << dtag << " = spirv.ISub %rb_" << dtag << ", %n8m_" << dtag << " : i32\n"
        << "        %oh_" << dtag << " = spirv.UDiv %rem_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "        %ohm_" << dtag << " = spirv.IMul %oh_" << dtag << ", %wblks_" << dtag << " : i32\n"
        << "        %wb_" << dtag << " = spirv.ISub %rem_" << dtag << ", %ohm_" << dtag << " : i32\n"
        << "        %p0_" << dtag << " = spirv.ShiftLeftLogical %wb_" << dtag << ", %c1 : i32, i32\n"
        << "        %ncp0_" << dtag << " = spirv.IMul %n8_" << dtag << ", %chp_" << dtag << " : i32\n"
        << "        %ncp_" << dtag << " = spirv.IAdd %ncp0_" << dtag << ", %cp0_" << dtag << " : i32\n"
        << "        %ohp_" << dtag << " = spirv.IMul %oh_" << dtag << ", %whalf_" << dtag << " : i32\n"
        << "        %grp_" << dtag << " = spirv.IAdd %ncp_" << dtag << ", %ohp_" << dtag << " : i32\n"
        << "        %gi0_" << dtag << " = spirv.IAdd %grp_" << dtag << ", %p0_" << dtag << " : i32\n"
        << "        %gp0_" << dtag << " = spirv.AccessChain %b2_i32[%c0, %gi0_" << dtag << "] : " << sbI32Arr
        << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "        %gw0_" << dtag << " = spirv.Load \"StorageBuffer\" %gp0_" << dtag << " : i32\n"
        << "        %p1_" << dtag << " = spirv.IAdd %p0_" << dtag << ", %c1 : i32\n"
        << "        %ok1_" << dtag << " = spirv.ULessThan %p1_" << dtag << ", %whalf_" << dtag << " : i32\n"
        << "        %ps1_" << dtag << " = spirv.Select %ok1_" << dtag << ", %p1_" << dtag << ", %p0_" << dtag << " : i1, i32\n"
        << "        %gi1_" << dtag << " = spirv.IAdd %grp_" << dtag << ", %ps1_" << dtag << " : i32\n"
        << "        %gp1_" << dtag << " = spirv.AccessChain %b2_i32[%c0, %gi1_" << dtag << "] : " << sbI32Arr
        << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "        %gwr1_" << dtag << " = spirv.Load \"StorageBuffer\" %gp1_" << dtag << " : i32\n"
        << "        %gw1_" << dtag << " = spirv.Select %ok1_" << dtag << ", %gwr1_" << dtag << ", %c0 : i1, i32\n";
    std::string gf[4];
    b204::emit_unpack_i32_pair_16b(out, dtag + "_g0", 0, "%gw0_" + dtag, gf[0], gf[1]);
    b204::emit_unpack_i32_pair_16b(out, dtag + "_g1", 0, "%gw1_" + dtag, gf[2], gf[3]);
    for (int kh = 0; kh < K; ++kh) {
      const std::string kp = dtag + "_k" + std::to_string(kh);
      const int dh = kh - R;
      if (dh < 0) {
        out << "        %dc_" << kp << " = spirv.Constant " << (-dh) << " : i32\n"
            << "        %hc_" << kp << " = spirv.ISub %oh_" << dtag << ", %dc_" << kp << " : i32\n";
      } else if (dh == 0) {
        out << "        %hc_" << kp << " = spirv.IAdd %oh_" << dtag << ", %c0 : i32\n";
      } else {
        out << "        %dc_" << kp << " = spirv.Constant " << dh << " : i32\n"
            << "        %hc_" << kp << " = spirv.IAdd %oh_" << dtag << ", %dc_" << kp << " : i32\n";
      }
      out << "        %hok_" << kp << " = spirv.ULessThan %hc_" << kp << ", %H : i32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %hok_" << kp << ", ^r_" << kp << ", ^re_" << kp << "\n"
          << "        ^r_" << kp << ":\n"
          << "          %hp0_" << kp << " = spirv.IMul %hc_" << kp << ", %whalf_" << dtag << " : i32\n"
          << "          %rp_" << kp << " = spirv.IAdd %ncp_" << dtag << ", %hp0_" << kp << " : i32\n";
      std::string win[10];
      for (int dp = dp_min; dp <= dp_max; ++dp) {
        const std::string sp = kp + "_p" + std::to_string(dp - dp_min);
        if (dp == 0) {
          out << "          %ei_" << sp << " = spirv.IAdd %rp_" << kp << ", %p0_" << dtag << " : i32\n"
              << "          %lp_" << sp << " = spirv.AccessChain %b1_i32[%c0, %ei_" << sp << "] : " << sbI32Arr
              << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
              << "          %wd_" << sp << " = spirv.Load \"StorageBuffer\" %lp_" << sp << " : i32\n";
        } else {
          if (dp < 0) {
            out << "          %pc_" << sp << " = spirv.ISub %p0_" << dtag << ", %c" << (-dp) << " : i32\n";
          } else {
            out << "          %pc_" << sp << " = spirv.IAdd %p0_" << dtag << ", %c" << dp << " : i32\n";
          }
          out << "          %pok_" << sp << " = spirv.ULessThan %pc_" << sp << ", %whalf_" << dtag << " : i32\n"
              << "          %ps_" << sp << " = spirv.Select %pok_" << sp << ", %pc_" << sp << ", %p0_" << dtag << " : i1, i32\n"
              << "          %ei_" << sp << " = spirv.IAdd %rp_" << kp << ", %ps_" << sp << " : i32\n"
              << "          %lp_" << sp << " = spirv.AccessChain %b1_i32[%c0, %ei_" << sp << "] : " << sbI32Arr
              << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
              << "          %rw_" << sp << " = spirv.Load \"StorageBuffer\" %lp_" << sp << " : i32\n"
              << "          %wd_" << sp << " = spirv.Select %pok_" << sp << ", %rw_" << sp << ", %c0 : i1, i32\n";
        }
        std::string f0, f1;
        b204::emit_unpack_i32_pair_16b(out, sp, 0, "%wd_" + sp, f0, f1);
        const int s0 = 2 * dp + R;
        const int s1 = 2 * dp + 1 + R;
        if (s0 >= 0 && s0 < nwin) win[s0] = f0;
        if (s1 >= 0 && s1 < nwin) win[s1] = f1;
      }
      for (int kw = 0; kw < K; ++kw) {
        const int wi = kh * K + kw;
        const std::string wt = kp + "_kw" + std::to_string(kw);
        out << "          %aa0_" << wt << " = spirv.Load \"Function\" %v_dw" << wi << " : f32\n";
        std::string cur = "%aa0_" + wt;
        for (int e = 0; e < 4; ++e) {
          const std::string nxt = "%aa_" + wt + "_" + std::to_string(e);
          out << "          " << nxt << " = spirv.GL.Fma " << gf[e] << ", " << win[e + kw] << ", "
              << cur << " : f32\n";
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
      << "          spirv.BranchConditional %w_al4, ^f32_v4, ^f32_arb\n"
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
      << "          spirv.BranchConditional %w_al8, ^b16_v8, ^b16_n8\n"
      << "        ^b16_v8:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^bf_v8, ^f16_v8\n"
      << "          ^bf_v8:\n";
  emit_vec_acc("bf", 1, 1);
  out << "            spirv.Branch ^b16_v8d\n"
      << "          ^f16_v8:\n";
  emit_vec_acc("f16", 2, 1);
  out << "            spirv.Branch ^b16_v8d\n"
      << "          ^b16_v8d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b16_wd\n"
      << "        ^b16_n8:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %w_al4, ^b16_v4, ^b16_arb\n"
      << "          ^b16_v4:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^bf_v4, ^f16_v4\n"
      << "            ^bf_v4:\n";
  emit_vec_acc("bf4", 1, 2);
  out << "              spirv.Branch ^b16_v4d\n"
      << "            ^f16_v4:\n";
  emit_vec_acc("f164", 2, 2);
  out << "              spirv.Branch ^b16_v4d\n"
      << "            ^b16_v4d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b16_n8d\n"
      << "          ^b16_arb:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %w_al2, ^b16_v2, ^b16_odd\n"
      << "            ^b16_v2:\n";
  emit_even16_acc("b16e");
  out << "              spirv.Branch ^b16_arbd\n"
      << "            ^b16_odd:\n";
  emit_arb_acc("b16a", false);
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
      << "        spirv.Branch ^dt_d\n"
      << "      ^dt_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n";

  // Single deduplicated Wave32 ShuffleXor + 4-warp LDS reduction + store epilogue!
  out << "      %dwb = spirv.IMul %wid, %c_kk : i32\n";
  for (int t = 0; t < KK; ++t) {
    const std::string tt = "r" + std::to_string(t);
    out << "      %r0_" << tt << " = spirv.Load \"Function\" %v_dw" << t << " : f32\n"
        << "      %x16_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %r0_" << tt
        << ", %c16 : f32, i32\n"
        << "      %a16_" << tt << " = spirv.FAdd %r0_" << tt << ", %x16_" << tt << " : f32\n"
        << "      %x8_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %a16_" << tt
        << ", %c8 : f32, i32\n"
        << "      %a8_" << tt << " = spirv.FAdd %a16_" << tt << ", %x8_" << tt << " : f32\n"
        << "      %x4_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %a8_" << tt
        << ", %c4 : f32, i32\n"
        << "      %a4_" << tt << " = spirv.FAdd %a8_" << tt << ", %x4_" << tt << " : f32\n"
        << "      %x2_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %a4_" << tt
        << ", %c2 : f32, i32\n"
        << "      %a2_" << tt << " = spirv.FAdd %a4_" << tt << ", %x2_" << tt << " : f32\n"
        << "      %x1_" << tt << " = spirv.GroupNonUniformShuffleXor <Subgroup> %a2_" << tt
        << ", %c1 : f32, i32\n"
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
      << "@arg1_f32, @arg1_i16, @arg1_i32, @arg1_v2i, @arg1_v4f, @arg1_v4i, "
      << "@arg2_f32, @arg2_i16, @arg2_i32, @arg2_v2i, @arg2_v4f, @arg2_v4i, "
      << "@arg3, @arg4, @arg5\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
