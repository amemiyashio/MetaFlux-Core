// Batch 209 specialized SPIR-V 1.6 emitters (included inside lowering.cpp):
//   1. build_b209_scan_lds_spirv_mlir:
//      `metaflux_general_scan_lds`
//      (8 params = 2 SSBO + 6 PushConstant = 24 B, 64 B double-banked LDS,
//       0 atomics, 0 Float64, 0 spills, 16 SG/SIMD):
//        - Retires monolithic general-index modes 7 (cumsum/cumprod) & 19 (logcumsumexp),
//          plus the 9-subphase i32/i32->i64 workaround & 3-subphase exclusive scan workaround!
//        - Dtypes (flags bits[2:0]): 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64.
//        - Ops (flags bits[4:3]): 0=cumsum, 1=cumprod, 2=logcumsumexp (dt in {0,1,2}).
//        - Flags: bit5(0x20)=is_exclusive, bit6(0x40)=dst_is_i64 (widening i32->i64),
//          bit7(0x80)=inner1_lds_fast (1 WG/row, grid_x = outer, requires inner == 1).
//        - Path A (bit7==1, inner==1): 128-thread workgroup-parallel Wave32+Wave64 safe scan:
//            * N <= 128: 1 elem/thread direct load -> subgroup Shuffle scan -> 1 barrier -> store.
//            * N > 128: 512 elems/chunk (4 elems/thread), direct 16B v4f/v4i & 8B v2i coalesced
//              loads/stores (aligned full chunks) + guarded scalar fallback (tail/unaligned),
//              ONLY 1 barrier per 512-elem chunk via double-banked 64 B LDS (ZERO LDS transpose!).
//              100% in-place safe (dst == src) for inclusive & exclusive across arbitrary N!
//        - Path B (bit7==0, arbitrary inner>=1): hoisted-dtype coalesced 1-thread/fiber outer scan
//          (grid_x = ceil(outer*inner / 128)), 100% in-place safe.
//   2. build_b209_cummax_lds_spirv_mlir:
//      `metaflux_general_cummax_lds`
//      (9 params = 3 SSBO + 6 PushConstant = 24 B, 96 B double-banked LDS,
//       0 atomics, 0 Float64, 0 spills, 16 SG/SIMD):
//        - Retires monolithic general-index mode 14 (cummax / cummin) across f32/bf16/f16/i32/i64!
//        - Exact PyTorch associative (val, idx) prefix scan: LAST index wins on ties (>= / <=),
//          NaN propagates over finite values & LAST NaN updates its index (matches PyTorch CPU!),
//          writes i64 indices via 16B v4i / 8B v2i stores.
//        - Path A (bit7==1, inner==1, grid_x = outer): 128-thread Wave32+Wave64 + 96 B double-
//          banked LDS (1 barrier per 512-elem chunk, 16B/8B direct vector loads & stores,
//          100% in-place safe for dst_vals == src).
//        - Path B (bit7==0, arbitrary inner>=1): hoisted-dtype coalesced outer scan.
//   3 & 4. build_b209_pad3d_spirv_mlir:
//      `metaflux_general_pad3d_{fwd,bwd}`
//      (10 params = 2 SSBO + 8 PushConstant = 32 B, 0 B LDS, 0 atomics, 0 Float64,
//       0 spills, 16 SG/SIMD):
//        - Retires monolithic general-pool2d modes 37/38 (Pad3d replicate & reflect) AND adds
//          constant 3D padding, removing the <1024 dim cap (arbitrary 1<=D,H,W,oD,oH,oW<=65535,
//          signed pF/pT/pL), f32/bf16/f16, zero-conversion raw 16b fwd & bwd interior bypass,
//          compact boundary loop, and bit7=0x80 vec4 (oW%4==0 fwd / iW%4==0 bwd) 16B v4f / 8B v2i!
//   5 & 6. build_b209_max_unpool_spirv_mlir:
//      `metaflux_general_max_unpool_{fwd,bwd}`
//      (7 params = 3 SSBO + 4 PushConstant = 16 B, 0 B LDS, 0 atomics, 0 Float64,
//       0 spills, 16 SG/SIMD):
//        - Retires monolithic general-pool2d modes 21/22 for ALL 1D, 2D, and 3D MaxUnpool!
//        - Unified raw 16b (bf16/f16) & 32b (f32), 8B v2i / 16B v4i index loads, and
//          bit7=0x80 vec4 fast path (iPlane%4==0, 1 UDiv per 4 elems, branchless %all_ok 4-load /
//          4-store VMEM clause for 4x MLP, 16B v4f / 8B v2i).

namespace b209 {

inline constexpr const char* kSbI16 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
inline constexpr const char* kSbF32 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
inline constexpr const char* kSbI32Arr =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
inline constexpr const char* kSbV2I32 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
inline constexpr const char* kSbV4I32 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
inline constexpr const char* kSbV4F32 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
inline constexpr const char* kSbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
inline constexpr const char* kWg8 = "!spirv.ptr<!spirv.array<8 x i32>, Workgroup>";
inline constexpr const char* kPWgI32 = "!spirv.ptr<i32, Workgroup>";

inline void emit_load_f32(std::ostringstream& out, const std::string& tag, int dt_mode,
                          const char* bf32, const char* bi16, const std::string& idx_ssa,
                          const std::string& out_f) {
  if (dt_mode == 0) {
    out << "            %lp_" << tag << " = spirv.AccessChain " << bf32 << "[%c0, " << idx_ssa
        << "] : " << kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            " << out_f << " = spirv.Load \"StorageBuffer\" %lp_" << tag << " : f32\n";
  } else if (dt_mode == 1) {
    out << "            %lp_" << tag << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %r16_" << tag << " = spirv.Load \"StorageBuffer\" %lp_" << tag
        << " : i16\n"
        << "            %u32_" << tag << " = spirv.UConvert %r16_" << tag << " : i16 to i32\n"
        << "            %sh_" << tag << " = spirv.ShiftLeftLogical %u32_" << tag
        << ", %c16 : i32, i32\n"
        << "            " << out_f << " = spirv.Bitcast %sh_" << tag << " : i32 to f32\n";
  } else {
    out << "            %lp_" << tag << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %r16_" << tag << " = spirv.Load \"StorageBuffer\" %lp_" << tag
        << " : i16\n"
        << "            %hf_" << tag << " = spirv.Bitcast %r16_" << tag << " : i16 to f16\n"
        << "            " << out_f << " = spirv.FConvert %hf_" << tag << " : f16 to f32\n";
  }
}

inline void emit_f32_to_i16(std::ostringstream& out, const std::string& tag, int dt_mode,
                            const std::string& val_f, const std::string& out_i16) {
  if (dt_mode == 1) {
    out << "            %bn_" << tag << " = spirv.FUnordNotEqual " << val_f << ", " << val_f
        << " : f32\n"
        << "            %bi_" << tag << " = spirv.Bitcast " << val_f << " : f32 to i32\n"
        << "            %bs_" << tag << " = spirv.ShiftRightLogical %bi_" << tag
        << ", %c16 : i32, i32\n"
        << "            %bl_" << tag << " = spirv.BitwiseAnd %bs_" << tag << ", %c1 : i32\n"
        << "            %ba_" << tag << " = spirv.IAdd %bl_" << tag << ", %c_7fff : i32\n"
        << "            %bm_" << tag << " = spirv.IAdd %bi_" << tag << ", %ba_" << tag
        << " : i32\n"
        << "            %br_" << tag << " = spirv.ShiftRightLogical %bm_" << tag
        << ", %c16 : i32, i32\n"
        << "            %b16_" << tag << " = spirv.UConvert %br_" << tag << " : i32 to i16\n"
        << "            " << out_i16 << " = spirv.Select %bn_" << tag
        << ", %c_bfnan, %b16_" << tag << " : i1, i16\n";
  } else {
    out << "            %fh_" << tag << " = spirv.FConvert " << val_f << " : f32 to f16\n"
        << "            " << out_i16 << " = spirv.Bitcast %fh_" << tag << " : f16 to i16\n";
  }
}

inline void emit_store_f32(std::ostringstream& out, const std::string& tag, int dt_mode,
                           const char* bf32, const char* bi16, const std::string& idx_ssa,
                           const std::string& val_f) {
  if (dt_mode == 0) {
    out << "            %sp_" << tag << " = spirv.AccessChain " << bf32 << "[%c0, " << idx_ssa
        << "] : " << kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << tag << ", " << val_f << " : f32\n";
  } else {
    emit_f32_to_i16(out, tag, dt_mode, val_f, "%s16_" + tag);
    out << "            %sp_" << tag << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << tag << ", %s16_" << tag
        << " : i16\n";
  }
}

inline void emit_pack2_16(std::ostringstream& out, const std::string& tag, int dt_mode,
                          const std::string& f0, const std::string& f1,
                          const std::string& out_i32) {
  if (dt_mode == 1) {
    emit_f32_to_i16(out, tag + "a", 1, f0, "%p0_" + tag);
    emit_f32_to_i16(out, tag + "b", 1, f1, "%p1_" + tag);
    out << "            %u0_" << tag << " = spirv.UConvert %p0_" << tag << " : i16 to i32\n"
        << "            %u1_" << tag << " = spirv.UConvert %p1_" << tag << " : i16 to i32\n"
        << "            %h1_" << tag << " = spirv.ShiftLeftLogical %u1_" << tag
        << ", %c16 : i32, i32\n"
        << "            " << out_i32 << " = spirv.BitwiseOr %u0_" << tag << ", %h1_" << tag
        << " : i32\n";
  } else {
    out << "            %v2f_" << tag << " = spirv.CompositeConstruct " << f0 << ", " << f1
        << " : (f32, f32) -> vector<2xf32>\n"
        << "            %v2h_" << tag << " = spirv.FConvert %v2f_" << tag
        << " : vector<2xf32> to vector<2xf16>\n"
        << "            " << out_i32 << " = spirv.Bitcast %v2h_" << tag
        << " : vector<2xf16> to i32\n";
  }
}

inline void emit_rt_pack2_16(std::ostringstream& out, const std::string& tag,
                             const std::string& f0, const std::string& f1,
                             const std::string& out_i32) {
  emit_pack2_16(out, tag + "_b", 1, f0, f1, "%pkb_" + tag);
  emit_pack2_16(out, tag + "_h", 2, f0, f1, "%pkh_" + tag);
  out << "            " << out_i32 << " = spirv.Select %dt_bf, %pkb_" << tag << ", %pkh_" << tag
      << " : i1, i32\n";
}

inline void emit_rt_unpack_v2i_4f(std::ostringstream& out, const std::string& tag,
                                  const std::string& v2i_ssa, const std::string& out0,
                                  const std::string& out1, const std::string& out2,
                                  const std::string& out3) {
  out << "            %uw01_" << tag << " = spirv.CompositeExtract " << v2i_ssa
      << "[0 : i32] : vector<2xi32>\n"
      << "            %uw23_" << tag << " = spirv.CompositeExtract " << v2i_ssa
      << "[1 : i32] : vector<2xi32>\n"
      << "            %ubl0_" << tag << " = spirv.ShiftLeftLogical %uw01_" << tag
      << ", %c16 : i32, i32\n"
      << "            %ubh0_" << tag << " = spirv.ShiftRightLogical %uw01_" << tag
      << ", %c16 : i32, i32\n"
      << "            %ubh1_" << tag << " = spirv.ShiftLeftLogical %ubh0_" << tag
      << ", %c16 : i32, i32\n"
      << "            %ubl2_" << tag << " = spirv.ShiftLeftLogical %uw23_" << tag
      << ", %c16 : i32, i32\n"
      << "            %ubh2_" << tag << " = spirv.ShiftRightLogical %uw23_" << tag
      << ", %c16 : i32, i32\n"
      << "            %ubh3_" << tag << " = spirv.ShiftLeftLogical %ubh2_" << tag
      << ", %c16 : i32, i32\n"
      << "            %ubf0_" << tag << " = spirv.Bitcast %ubl0_" << tag << " : i32 to f32\n"
      << "            %ubf1_" << tag << " = spirv.Bitcast %ubh1_" << tag << " : i32 to f32\n"
      << "            %ubf2_" << tag << " = spirv.Bitcast %ubl2_" << tag << " : i32 to f32\n"
      << "            %ubf3_" << tag << " = spirv.Bitcast %ubh3_" << tag << " : i32 to f32\n"
      << "            %uh2a_" << tag << " = spirv.Bitcast %uw01_" << tag
      << " : i32 to vector<2xf16>\n"
      << "            %uf2a_" << tag << " = spirv.FConvert %uh2a_" << tag
      << " : vector<2xf16> to vector<2xf32>\n"
      << "            %uh2b_" << tag << " = spirv.Bitcast %uw23_" << tag
      << " : i32 to vector<2xf16>\n"
      << "            %uf2b_" << tag << " = spirv.FConvert %uh2b_" << tag
      << " : vector<2xf16> to vector<2xf32>\n"
      << "            %ufh0_" << tag << " = spirv.CompositeExtract %uf2a_" << tag
      << "[0 : i32] : vector<2xf32>\n"
      << "            %ufh1_" << tag << " = spirv.CompositeExtract %uf2a_" << tag
      << "[1 : i32] : vector<2xf32>\n"
      << "            %ufh2_" << tag << " = spirv.CompositeExtract %uf2b_" << tag
      << "[0 : i32] : vector<2xf32>\n"
      << "            %ufh3_" << tag << " = spirv.CompositeExtract %uf2b_" << tag
      << "[1 : i32] : vector<2xf32>\n"
      << "            " << out0 << " = spirv.Select %dt_bf, %ubf0_" << tag << ", %ufh0_" << tag
      << " : i1, f32\n"
      << "            " << out1 << " = spirv.Select %dt_bf, %ubf1_" << tag << ", %ufh1_" << tag
      << " : i1, f32\n"
      << "            " << out2 << " = spirv.Select %dt_bf, %ubf2_" << tag << ", %ufh2_" << tag
      << " : i1, f32\n"
      << "            " << out3 << " = spirv.Select %dt_bf, %ubf3_" << tag << ", %ufh3_" << tag
      << " : i1, f32\n";
}

inline void emit_logaddexp(std::ostringstream& out, const std::string& tag,
                           const std::string& a, const std::string& b,
                           const std::string& out_f) {
  out << "            %an_" << tag << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
      << "            %bn_" << tag << " = spirv.FUnordNotEqual " << b << ", " << b << " : f32\n"
      << "            %nn_" << tag << " = spirv.LogicalOr %an_" << tag << ", %bn_" << tag
      << " : i1\n"
      << "            %hi_" << tag << " = spirv.GL.FMax " << a << ", " << b << " : f32\n"
      << "            %lo_" << tag << " = spirv.GL.FMin " << a << ", " << b << " : f32\n"
      << "            %hni_" << tag << " = spirv.FOrdEqual %hi_" << tag << ", %neg_inf : f32\n"
      << "            %hpi_" << tag << " = spirv.FOrdEqual %hi_" << tag << ", %pos_inf : f32\n"
      << "            %lni_" << tag << " = spirv.FOrdEqual %lo_" << tag << ", %neg_inf : f32\n"
      << "            %df_" << tag << " = spirv.FSub %lo_" << tag << ", %hi_" << tag << " : f32\n"
      << "            %ex_" << tag << " = spirv.GL.Exp %df_" << tag << " : f32\n"
      << "            %p1_" << tag << " = spirv.FAdd %one_f, %ex_" << tag << " : f32\n"
      << "            %lg_" << tag << " = spirv.GL.Log %p1_" << tag << " : f32\n"
      << "            %fn_" << tag << " = spirv.FAdd %hi_" << tag << ", %lg_" << tag << " : f32\n"
      << "            %r0_" << tag << " = spirv.Select %lni_" << tag << ", %hi_" << tag
      << ", %fn_" << tag << " : i1, f32\n"
      << "            %r1_" << tag << " = spirv.Select %hpi_" << tag << ", %pos_inf, %r0_" << tag
      << " : i1, f32\n"
      << "            %r2_" << tag << " = spirv.Select %hni_" << tag << ", %neg_inf, %r1_" << tag
      << " : i1, f32\n"
      << "            %nv_" << tag << " = spirv.FAdd " << a << ", " << b << " : f32\n"
      << "            " << out_f << " = spirv.Select %nn_" << tag << ", %nv_" << tag << ", %r2_"
      << tag << " : i1, f32\n";
}

inline void emit_i64_add(std::ostringstream& out, const std::string& tag,
                         const std::string& al, const std::string& ah,
                         const std::string& bl, const std::string& bh,
                         const std::string& ol, const std::string& oh) {
  out << "            " << ol << " = spirv.IAdd " << al << ", " << bl << " : i32\n"
      << "            %cy_" << tag << " = spirv.ULessThan " << ol << ", " << al << " : i32\n"
      << "            %ci_" << tag << " = spirv.Select %cy_" << tag << ", %c1, %c0 : i1, i32\n"
      << "            %h0_" << tag << " = spirv.IAdd " << ah << ", " << bh << " : i32\n"
      << "            " << oh << " = spirv.IAdd %h0_" << tag << ", %ci_" << tag << " : i32\n";
}

inline void emit_i64_mul(std::ostringstream& out, const std::string& tag,
                         const std::string& al, const std::string& ah,
                         const std::string& bl, const std::string& bh,
                         const std::string& ol, const std::string& oh) {
  out << "            %pm_" << tag << " = spirv.UMulExtended " << al << ", " << bl
      << " : !spirv.struct<(i32, i32)>\n"
      << "            " << ol << " = spirv.CompositeExtract %pm_" << tag
      << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
      << "            %mh0_" << tag << " = spirv.CompositeExtract %pm_" << tag
      << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
      << "            %mc1_" << tag << " = spirv.IMul " << al << ", " << bh << " : i32\n"
      << "            %mc2_" << tag << " = spirv.IMul " << ah << ", " << bl << " : i32\n"
      << "            %mh1_" << tag << " = spirv.IAdd %mh0_" << tag << ", %mc1_" << tag
      << " : i32\n"
      << "            " << oh << " = spirv.IAdd %mh1_" << tag << ", %mc2_" << tag << " : i32\n";
}

// Associative combine for cummax / cummin: left=(va_l, va_h, ia), right=(vb_l, vb_h, ib)
// with sentinel i < 0 meaning empty/padding.
// mode: 0 = float (va_l/vb_l are f32), 1 = i32 (va_l/vb_l are i32), 2 = i64 (lo/hi i32 pairs).
inline void emit_cummax_combine(std::ostringstream& out, const std::string& tag, int val_kind,
                                const std::string& al, const std::string& ah,
                                const std::string& ai, const std::string& bl,
                                const std::string& bh, const std::string& bi,
                                const std::string& ol, const std::string& oh,
                                const std::string& oi) {
  out << "            %ai_neg_" << tag << " = spirv.SLessThan " << ai << ", %c0 : i32\n"
      << "            %bi_ok_" << tag << " = spirv.SGreaterThanEqual " << bi << ", %c0 : i32\n";
  if (val_kind == 0) {
    // PyTorch cummax/cummin rule: b wins iff b is NaN (even if a is also NaN, so later NaN
    // updates the index!) OR ordered b >= a (cummax) / b <= a (cummin, both false if a is NaN).
    out << "            %bn_" << tag << " = spirv.FUnordNotEqual " << bl << ", " << bl
        << " : f32\n"
        << "            %ge_" << tag << " = spirv.FOrdGreaterThanEqual " << bl << ", " << al
        << " : f32\n"
        << "            %le_" << tag << " = spirv.FOrdLessThanEqual " << bl << ", " << al
        << " : f32\n"
        << "            %cmp_" << tag << " = spirv.Select %is_min, %le_" << tag << ", %ge_" << tag
        << " : i1, i1\n"
        << "            %raw_" << tag << " = spirv.LogicalOr %bn_" << tag << ", %cmp_" << tag
        << " : i1\n"
        << "            %or_" << tag << " = spirv.LogicalOr %ai_neg_" << tag << ", %raw_" << tag
        << " : i1\n"
        << "            %tb_" << tag << " = spirv.LogicalAnd %bi_ok_" << tag << ", %or_" << tag
        << " : i1\n"
        << "            " << ol << " = spirv.Select %tb_" << tag << ", " << bl << ", " << al
        << " : i1, f32\n"
        << "            " << oi << " = spirv.Select %tb_" << tag << ", " << bi << ", " << ai
        << " : i1, i32\n";
  } else if (val_kind == 1) {
    out << "            %ge_" << tag << " = spirv.SGreaterThanEqual " << bl << ", " << al
        << " : i32\n"
        << "            %le_" << tag << " = spirv.SLessThanEqual " << bl << ", " << al << " : i32\n"
        << "            %raw_" << tag << " = spirv.Select %is_min, %le_" << tag << ", %ge_" << tag
        << " : i1, i1\n"
        << "            %or_" << tag << " = spirv.LogicalOr %ai_neg_" << tag << ", %raw_" << tag
        << " : i1\n"
        << "            %tb_" << tag << " = spirv.LogicalAnd %bi_ok_" << tag << ", %or_" << tag
        << " : i1\n"
        << "            " << ol << " = spirv.Select %tb_" << tag << ", " << bl << ", " << al
        << " : i1, i32\n"
        << "            " << oi << " = spirv.Select %tb_" << tag << ", " << bi << ", " << ai
        << " : i1, i32\n";
  } else {
    out << "            %heq_" << tag << " = spirv.IEqual " << bh << ", " << ah << " : i32\n"
        << "            %hgt_" << tag << " = spirv.SGreaterThan " << bh << ", " << ah << " : i32\n"
        << "            %lge_" << tag << " = spirv.UGreaterThanEqual " << bl << ", " << al
        << " : i32\n"
        << "            %ge0_" << tag << " = spirv.LogicalAnd %heq_" << tag << ", %lge_" << tag
        << " : i1\n"
        << "            %ge_" << tag << " = spirv.LogicalOr %hgt_" << tag << ", %ge0_" << tag
        << " : i1\n"
        << "            %hlt_" << tag << " = spirv.SLessThan " << bh << ", " << ah << " : i32\n"
        << "            %lle_" << tag << " = spirv.ULessThanEqual " << bl << ", " << al
        << " : i32\n"
        << "            %le0_" << tag << " = spirv.LogicalAnd %heq_" << tag << ", %lle_" << tag
        << " : i1\n"
        << "            %le_" << tag << " = spirv.LogicalOr %hlt_" << tag << ", %le0_" << tag
        << " : i1\n"
        << "            %raw_" << tag << " = spirv.Select %is_min, %le_" << tag << ", %ge_" << tag
        << " : i1, i1\n"
        << "            %or_" << tag << " = spirv.LogicalOr %ai_neg_" << tag << ", %raw_" << tag
        << " : i1\n"
        << "            %tb_" << tag << " = spirv.LogicalAnd %bi_ok_" << tag << ", %or_" << tag
        << " : i1\n"
        << "            " << ol << " = spirv.Select %tb_" << tag << ", " << bl << ", " << al
        << " : i1, i32\n"
        << "            " << oh << " = spirv.Select %tb_" << tag << ", " << bh << ", " << ah
        << " : i1, i32\n"
        << "            " << oi << " = spirv.Select %tb_" << tag << ", " << bi << ", " << ai
        << " : i1, i32\n";
  }
}

}  // namespace b209

// =============================================================================
// Kernel 1: metaflux_general_scan_lds
//   8 params = 2 SSBO + 6 PushConstant = 24 B, 64 B double-banked LDS, LocalSize = 128
//   arg0 (W): dst, arg1 (R): src
//   arg2..7 (PC): total_rows, flags, N, inner, src_outer_stride, dst_outer_stride
// =============================================================================
std::string build_b209_scan_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shWLo : " << b209::kWg8 << "\n"
      << "  spirv.GlobalVariable @shWHi : " << b209::kWg8 << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b209::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b209::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b209::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b209::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b209::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b209::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) : " << b209::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) : " << b209::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) : " << b209::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) : " << b209::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << b209::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) : " << b209::kSbV4I32 << "\n";
  for (std::size_t i = 2U; i < 8U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b209::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_ch = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_it = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_cl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_chh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_f0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_f1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_e0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_e1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_e2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_e3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_il0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_il1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_il2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_il3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_l0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_h0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_pinf_b = spirv.Constant 2139095040 : i32\n"
      << "    %c_ninf_b = spirv.Constant -8388608 : i32\n"
      << "    %pos_inf = spirv.Bitcast %c_pinf_b : i32 to f32\n"
      << "    %neg_inf = spirv.Bitcast %c_ninf_b : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sg_sz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is_sg64 = spirv.IEqual %sg_sz, %c64 : i32\n"
      << "    %sg_last = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_last : i32\n"
      << "    %sg_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %sg_raw = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
      << "    %sg_id = spirv.GroupNonUniformShuffle <Subgroup> %sg_raw, %c0 : i32, i32\n"
      << "    %lane_gt0 = spirv.UGreaterThan %lane, %c0 : i32\n"
      << "    %lane_m1_raw = spirv.ISub %lane, %c1 : i32\n"
      << "    %lane_m1 = spirv.Select %lane_gt0, %lane_m1_raw, %c0 : i1, i32\n"
      << "    %is_sg_last = spirv.IEqual %lane, %sg_last : i32\n"
      << "    %sg_eq0 = spirv.IEqual %sg_id, %c0 : i32\n"
      << "    %sg_eq1 = spirv.IEqual %sg_id, %c1 : i32\n"
      << "    %sg_eq2 = spirv.IEqual %sg_id, %c2 : i32\n"
      << "    %widx2_off = spirv.Select %is_sg64, %c0, %c2 : i1, i32\n"
      << "    %widx3_off = spirv.Select %is_sg64, %c0, %c3 : i1, i32\n"
      << "    %tid_eq0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %tid_gt0 = spirv.INotEqual %tid, %c0 : i32\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %sh_wlo = spirv.mlir.addressof @shWLo : " << b209::kWg8 << "\n"
      << "    %sh_whi = spirv.mlir.addressof @shWHi : " << b209::kWg8 << "\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b209::kSbF32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b209::kSbV4F32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b209::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b209::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b209::kSbV2I32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b209::kSbV4I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b209::kSbF32 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b209::kSbV4F32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b209::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b209::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b209::kSbV2I32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b209::kSbV4I32 << "\n";
  const char* const sn[6] = {"total_rows", "flags", "N", "inner", "src_os_in", "dst_os_in"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (2U + si) << " : " << b209::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b209::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_sh, %c3 : i32\n"
      << "    %ex_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %ex_b = spirv.BitwiseAnd %ex_sh, %c1 : i32\n"
      << "    %is_excl = spirv.INotEqual %ex_b, %c0 : i32\n"
      << "    %d64_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %d64_b = spirv.BitwiseAnd %d64_sh, %c1 : i32\n"
      << "    %dst_is_i64 = spirv.INotEqual %d64_b, %c0 : i32\n"
      << "    %f1_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %f1_b = spirv.BitwiseAnd %f1_sh, %c1 : i32\n"
      << "    %inner1_fast = spirv.INotEqual %f1_b, %c0 : i32\n"
      << "    %is_flt = spirv.ULessThan %dt, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_i32 = spirv.IEqual %dt, %c3 : i32\n"
      << "    %dt_i64 = spirv.IEqual %dt, %c4 : i32\n"
      << "    %use_i64_acc = spirv.LogicalOr %dt_i64, %dst_is_i64 : i1\n"
      << "    %is_mul = spirv.IEqual %op, %c1 : i32\n"
      << "    %is_lce = spirv.IEqual %op, %c2 : i32\n"
      << "    %in_z = spirv.IEqual %inner, %c0 : i32\n"
      << "    %in_s = spirv.Select %in_z, %c1, %inner : i1, i32\n"
      << "    %os_def = spirv.IMul %N, %in_s : i32\n"
      << "    %sos_nz = spirv.INotEqual %src_os_in, %c0 : i32\n"
      << "    %dos_nz = spirv.INotEqual %dst_os_in, %c0 : i32\n"
      << "    %src_os = spirv.Select %sos_nz, %src_os_in, %os_def : i1, i32\n"
      << "    %dst_os = spirv.Select %dos_nz, %dst_os_in, %os_def : i1, i32\n"
      << "    %n_gt0 = spirv.UGreaterThan %N, %c0 : i32\n";

  auto emit_fop = [&](const std::string& tag, int op_kind, const std::string& a,
                      const std::string& b, const std::string& res) {
    if (op_kind == 0) {
      out << "            " << res << " = spirv.FAdd " << a << ", " << b << " : f32\n";
    } else if (op_kind == 1) {
      out << "            " << res << " = spirv.FMul " << a << ", " << b << " : f32\n";
    } else {
      b209::emit_logaddexp(out, tag, a, b, res);
    }
  };
  auto f_id_ssa = [](int op_kind) -> const char* {
    return (op_kind == 0) ? "%z_f" : ((op_kind == 1) ? "%one_f" : "%neg_inf");
  };

  auto emit_wave_scan_f = [&](const std::string& pfx, int op_kind, const std::string& in_v,
                              const std::string& out_inc, const std::string& out_prev) {
    std::string cur = in_v;
    const int steps[5] = {1, 2, 4, 8, 16};
    for (int st : steps) {
      const std::string sp = pfx + "_s" + std::to_string(st);
      out << "            %d_" << sp << " = spirv.Constant " << st << " : i32\n"
          << "            %sb_" << sp << " = spirv.ISub %lane, %d_" << sp << " : i32\n"
          << "            %ok_" << sp << " = spirv.UGreaterThanEqual %lane, %d_" << sp << " : i32\n"
          << "            %sl_" << sp << " = spirv.Select %ok_" << sp << ", %sb_" << sp
          << ", %c0 : i1, i32\n"
          << "            %pv_" << sp << " = spirv.GroupNonUniformShuffle <Subgroup> " << cur
          << ", %sl_" << sp << " : f32, i32\n";
      emit_fop(sp, op_kind, "%pv_" + sp, cur, "%cb_" + sp);
      out << "            %nx_" << sp << " = spirv.Select %ok_" << sp << ", %cb_" << sp << ", "
          << cur << " : i1, f32\n";
      cur = "%nx_" + sp;
    }
    out << "            spirv.Store \"Function\" %v_wf, " << cur << " : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_sg64, ^w64_" << pfx << ", ^w64d_" << pfx
        << "\n"
        << "            ^w64_" << pfx << ":\n"
        << "              %sb64_" << pfx << " = spirv.ISub %lane, %c32 : i32\n"
        << "              %ok64_" << pfx << " = spirv.UGreaterThanEqual %lane, %c32 : i32\n"
        << "              %sl64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %sb64_" << pfx
        << ", %c0 : i1, i32\n"
        << "              %pv64_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << cur
        << ", %sl64_" << pfx << " : f32, i32\n";
    emit_fop(pfx + "_64", op_kind, "%pv64_" + pfx, cur, "%cb64_" + pfx);
    out << "              %nx64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %cb64_" << pfx
        << ", " << cur << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_wf, %nx64_" << pfx << " : f32\n"
        << "              spirv.Branch ^w64d_" << pfx << "\n"
        << "            ^w64d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_inc << " = spirv.Load \"Function\" %v_wf : f32\n"
        << "            %pr0_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << out_inc
        << ", %lane_m1 : f32, i32\n"
        << "            " << out_prev << " = spirv.Select %lane_gt0, %pr0_" << pfx << ", "
        << f_id_ssa(op_kind) << " : i1, f32\n";
  };

  auto emit_wave_scan_i32 = [&](const std::string& pfx, const std::string& in_v,
                                const std::string& out_inc, const std::string& out_prev) {
    std::string cur = in_v;
    const int steps[5] = {1, 2, 4, 8, 16};
    for (int st : steps) {
      const std::string sp = pfx + "_s" + std::to_string(st);
      out << "            %d_" << sp << " = spirv.Constant " << st << " : i32\n"
          << "            %sb_" << sp << " = spirv.ISub %lane, %d_" << sp << " : i32\n"
          << "            %ok_" << sp << " = spirv.UGreaterThanEqual %lane, %d_" << sp << " : i32\n"
          << "            %sl_" << sp << " = spirv.Select %ok_" << sp << ", %sb_" << sp
          << ", %c0 : i1, i32\n"
          << "            %pv_" << sp << " = spirv.GroupNonUniformShuffle <Subgroup> " << cur
          << ", %sl_" << sp << " : i32, i32\n"
          << "            %ad_" << sp << " = spirv.IAdd %pv_" << sp << ", " << cur << " : i32\n"
          << "            %ml_" << sp << " = spirv.IMul %pv_" << sp << ", " << cur << " : i32\n"
          << "            %cb_" << sp << " = spirv.Select %is_mul, %ml_" << sp << ", %ad_" << sp
          << " : i1, i32\n"
          << "            %nx_" << sp << " = spirv.Select %ok_" << sp << ", %cb_" << sp << ", "
          << cur << " : i1, i32\n";
      cur = "%nx_" + sp;
    }
    out << "            spirv.Store \"Function\" %v_w0, " << cur << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_sg64, ^w64_" << pfx << ", ^w64d_" << pfx
        << "\n"
        << "            ^w64_" << pfx << ":\n"
        << "              %sb64_" << pfx << " = spirv.ISub %lane, %c32 : i32\n"
        << "              %ok64_" << pfx << " = spirv.UGreaterThanEqual %lane, %c32 : i32\n"
        << "              %sl64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %sb64_" << pfx
        << ", %c0 : i1, i32\n"
        << "              %pv64_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << cur
        << ", %sl64_" << pfx << " : i32, i32\n"
        << "              %ad64_" << pfx << " = spirv.IAdd %pv64_" << pfx << ", " << cur
        << " : i32\n"
        << "              %ml64_" << pfx << " = spirv.IMul %pv64_" << pfx << ", " << cur
        << " : i32\n"
        << "              %cb64_" << pfx << " = spirv.Select %is_mul, %ml64_" << pfx << ", %ad64_"
        << pfx << " : i1, i32\n"
        << "              %nx64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %cb64_" << pfx
        << ", " << cur << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_w0, %nx64_" << pfx << " : i32\n"
        << "              spirv.Branch ^w64d_" << pfx << "\n"
        << "            ^w64d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_inc << " = spirv.Load \"Function\" %v_w0 : i32\n"
        << "            %pr0_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << out_inc
        << ", %lane_m1 : i32, i32\n"
        << "            %id32_" << pfx << " = spirv.Select %is_mul, %c1, %c0 : i1, i32\n"
        << "            " << out_prev << " = spirv.Select %lane_gt0, %pr0_" << pfx << ", %id32_"
        << pfx << " : i1, i32\n";
  };

  auto emit_i64_op = [&](const std::string& tag, const std::string& al, const std::string& ah,
                         const std::string& bl, const std::string& bh, const std::string& ol,
                         const std::string& oh) {
    b209::emit_i64_add(out, tag + "a", al, ah, bl, bh, "%al_" + tag, "%ah_" + tag);
    b209::emit_i64_mul(out, tag + "m", al, ah, bl, bh, "%ml_" + tag, "%mh_" + tag);
    out << "            " << ol << " = spirv.Select %is_mul, %ml_" << tag << ", %al_" << tag
        << " : i1, i32\n"
        << "            " << oh << " = spirv.Select %is_mul, %mh_" << tag << ", %ah_" << tag
        << " : i1, i32\n";
  };

  auto emit_wave_scan_i64 = [&](const std::string& pfx, const std::string& in_l,
                                const std::string& in_h, const std::string& out_il,
                                const std::string& out_ih, const std::string& out_pl,
                                const std::string& out_ph) {
    std::string cl = in_l, ch = in_h;
    const int steps[5] = {1, 2, 4, 8, 16};
    for (int st : steps) {
      const std::string sp = pfx + "_s" + std::to_string(st);
      out << "            %d_" << sp << " = spirv.Constant " << st << " : i32\n"
          << "            %sb_" << sp << " = spirv.ISub %lane, %d_" << sp << " : i32\n"
          << "            %ok_" << sp << " = spirv.UGreaterThanEqual %lane, %d_" << sp << " : i32\n"
          << "            %sl_" << sp << " = spirv.Select %ok_" << sp << ", %sb_" << sp
          << ", %c0 : i1, i32\n"
          << "            %pvl_" << sp << " = spirv.GroupNonUniformShuffle <Subgroup> " << cl
          << ", %sl_" << sp << " : i32, i32\n"
          << "            %pvh_" << sp << " = spirv.GroupNonUniformShuffle <Subgroup> " << ch
          << ", %sl_" << sp << " : i32, i32\n";
      emit_i64_op(sp, "%pvl_" + sp, "%pvh_" + sp, cl, ch, "%cbl_" + sp, "%cbh_" + sp);
      out << "            %nxl_" << sp << " = spirv.Select %ok_" << sp << ", %cbl_" << sp << ", "
          << cl << " : i1, i32\n"
          << "            %nxh_" << sp << " = spirv.Select %ok_" << sp << ", %cbh_" << sp << ", "
          << ch << " : i1, i32\n";
      cl = "%nxl_" + sp;
      ch = "%nxh_" + sp;
    }
    out << "            spirv.Store \"Function\" %v_w0, " << cl << " : i32\n"
        << "            spirv.Store \"Function\" %v_w1, " << ch << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_sg64, ^w64_" << pfx << ", ^w64d_" << pfx
        << "\n"
        << "            ^w64_" << pfx << ":\n"
        << "              %sb64_" << pfx << " = spirv.ISub %lane, %c32 : i32\n"
        << "              %ok64_" << pfx << " = spirv.UGreaterThanEqual %lane, %c32 : i32\n"
        << "              %sl64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %sb64_" << pfx
        << ", %c0 : i1, i32\n"
        << "              %pvl64_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << cl
        << ", %sl64_" << pfx << " : i32, i32\n"
        << "              %pvh64_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << ch
        << ", %sl64_" << pfx << " : i32, i32\n";
    emit_i64_op(pfx + "_64", "%pvl64_" + pfx, "%pvh64_" + pfx, cl, ch, "%cbl64_" + pfx,
                "%cbh64_" + pfx);
    out << "              %nxl64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %cbl64_" << pfx
        << ", " << cl << " : i1, i32\n"
        << "              %nxh64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %cbh64_" << pfx
        << ", " << ch << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_w0, %nxl64_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_w1, %nxh64_" << pfx << " : i32\n"
        << "              spirv.Branch ^w64d_" << pfx << "\n"
        << "            ^w64d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_il << " = spirv.Load \"Function\" %v_w0 : i32\n"
        << "            " << out_ih << " = spirv.Load \"Function\" %v_w1 : i32\n"
        << "            %pl0_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << out_il
        << ", %lane_m1 : i32, i32\n"
        << "            %ph0_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << out_ih
        << ", %lane_m1 : i32, i32\n"
        << "            %id64l_" << pfx << " = spirv.Select %is_mul, %c1, %c0 : i1, i32\n"
        << "            " << out_pl << " = spirv.Select %lane_gt0, %pl0_" << pfx << ", %id64l_"
        << pfx << " : i1, i32\n"
        << "            " << out_ph << " = spirv.Select %lane_gt0, %ph0_" << pfx
        << ", %c0 : i1, i32\n";
  };

  auto emit_rt_load_f = [&](const std::string& tag, const std::string& idx_ssa,
                            const std::string& out_f) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^rlf32_" << tag << ", ^rlf16_" << tag
        << "\n"
        << "            ^rlf32_" << tag << ":\n";
    b209::emit_load_f32(out, tag + "0", 0, "%b1_f32", "%b1_i16", idx_ssa, "%v0_" + tag);
    out << "              spirv.Store \"Function\" %v_f0, %v0_" << tag << " : f32\n"
        << "              spirv.Branch ^rlfd_" << tag << "\n"
        << "            ^rlf16_" << tag << ":\n"
        << "              %p16_" << tag << " = spirv.AccessChain %b1_i16[%c0, " << idx_ssa
        << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %r16_" << tag << " = spirv.Load \"StorageBuffer\" %p16_" << tag
        << " : i16\n"
        << "              %u32_" << tag << " = spirv.UConvert %r16_" << tag << " : i16 to i32\n"
        << "              %bsh_" << tag << " = spirv.ShiftLeftLogical %u32_" << tag
        << ", %c16 : i32, i32\n"
        << "              %bfv_" << tag << " = spirv.Bitcast %bsh_" << tag << " : i32 to f32\n"
        << "              %h16_" << tag << " = spirv.Bitcast %r16_" << tag << " : i16 to f16\n"
        << "              %f16v_" << tag << " = spirv.FConvert %h16_" << tag << " : f16 to f32\n"
        << "              %v16_" << tag << " = spirv.Select %dt_bf, %bfv_" << tag << ", %f16v_"
        << tag << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_f0, %v16_" << tag << " : f32\n"
        << "              spirv.Branch ^rlfd_" << tag << "\n"
        << "            ^rlfd_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_f << " = spirv.Load \"Function\" %v_f0 : f32\n";
  };

  auto emit_rt_store_f = [&](const std::string& tag, const std::string& idx_ssa,
                             const std::string& val_f) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^rsf32_" << tag << ", ^rsf16_" << tag
        << "\n"
        << "            ^rsf32_" << tag << ":\n";
    b209::emit_store_f32(out, tag + "0", 0, "%b0_f32", "%b0_i16", idx_ssa, val_f);
    out << "              spirv.Branch ^rsfd_" << tag << "\n"
        << "            ^rsf16_" << tag << ":\n";
    b209::emit_f32_to_i16(out, tag + "b", 1, val_f, "%bf16_" + tag);
    b209::emit_f32_to_i16(out, tag + "h", 2, val_f, "%f16_" + tag);
    out << "              %o16_" << tag << " = spirv.Select %dt_bf, %bf16_" << tag << ", %f16_"
        << tag << " : i1, i16\n"
        << "              %dp16_" << tag << " = spirv.AccessChain %b0_i16[%c0, " << idx_ssa
        << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %dp16_" << tag << ", %o16_" << tag
        << " : i16\n"
        << "              spirv.Branch ^rsfd_" << tag << "\n"
        << "            ^rsfd_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Emit complete 128-thread WG-parallel scan for float op_kind (0=add, 1=mul, 2=logaddexp)
  // Uses ONLY 1 barrier per 512-elem chunk (double-banked 64 B LDS) + 16B v4f / 8B v2i!
  auto emit_lds_scan_float = [&](const std::string& pfx, int op_kind) {
    const char* id = f_id_ssa(op_kind);
    out << "          %le128_" << pfx << " = spirv.ULessThanEqual %N, %c128 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %le128_" << pfx << ", ^s128_" << pfx << ", ^s512_"
        << pfx << "\n"
        // ---- Subpath A1: N <= 128 (1 elem/thread, 1 WG barrier, in-place safe!) ----
        << "          ^s128_" << pfx << ":\n"
        << "            %ok_" << pfx << " = spirv.ULessThan %tid, %N : i32\n"
        << "            spirv.Store \"Function\" %v_f1, " << id << " : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << pfx << ", ^ld128_" << pfx
        << ", ^ld128d_" << pfx << "\n"
        << "            ^ld128_" << pfx << ":\n"
        << "              %sp128_" << pfx << " = spirv.IAdd %w_sbase, %tid : i32\n";
    emit_rt_load_f(pfx + "128", "%sp128_" + pfx, "%lv128_" + pfx);
    out << "              spirv.Store \"Function\" %v_f1, %lv128_" << pfx << " : f32\n"
        << "              spirv.Branch ^ld128d_" << pfx << "\n"
        << "            ^ld128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %v128_" << pfx << " = spirv.Load \"Function\" %v_f1 : f32\n";
    emit_wave_scan_f(pfx + "128", op_kind, "%v128_" + pfx, "%wi128_" + pfx, "%wp128_" + pfx);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_sg_last, ^sw128_" << pfx << ", ^sw128d_"
        << pfx << "\n"
        << "            ^sw128_" << pfx << ":\n"
        << "              %wb128_" << pfx << " = spirv.Bitcast %wi128_" << pfx << " : f32 to i32\n"
        << "              %swp128_" << pfx << " = spirv.AccessChain %sh_wlo[%sg_id] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %swp128_" << pfx << ", %wb128_" << pfx
        << " : i32\n"
        << "              spirv.Branch ^sw128d_" << pfx << "\n"
        << "            ^sw128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    const char* ridx128[3] = {"%c0", "%c1", "%widx2_off"};
    for (int w = 0; w < 3; ++w) {
      out << "            %wp" << w << "_" << pfx << " = spirv.AccessChain %sh_wlo[" << ridx128[w]
          << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "            %wi" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wp" << w << "_"
          << pfx << " : i32\n"
          << "            %wf" << w << "_" << pfx << " = spirv.Bitcast %wi" << w << "_" << pfx
          << " : i32 to f32\n";
    }
    emit_fop(pfx + "128_01", op_kind, "%wf0_" + pfx, "%wf1_" + pfx, "%w01_" + pfx);
    emit_fop(pfx + "128_02", op_kind, "%w01_" + pfx, "%wf2_" + pfx, "%w02_" + pfx);
    out << "            %pf23_" << pfx << " = spirv.Select %sg_eq2, %w01_" << pfx << ", %w02_"
        << pfx << " : i1, f32\n"
        << "            %pf13_" << pfx << " = spirv.Select %sg_eq1, %wf0_" << pfx << ", %pf23_"
        << pfx << " : i1, f32\n";
    emit_fop(pfx + "128_ci", op_kind, "%pf13_" + pfx, "%wi128_" + pfx, "%inc128_" + pfx);
    emit_fop(pfx + "128_ce", op_kind, "%pf13_" + pfx, "%wp128_" + pfx, "%exc128_" + pfx);
    out << "            %fi128_" << pfx << " = spirv.Select %sg_eq0, %wi128_" << pfx << ", %inc128_"
        << pfx << " : i1, f32\n"
        << "            %fe128_0_" << pfx << " = spirv.Select %lane_gt0, %exc128_" << pfx
        << ", %pf13_" << pfx << " : i1, f32\n"
        << "            %fe128_" << pfx << " = spirv.Select %sg_eq0, %wp128_" << pfx
        << ", %fe128_0_" << pfx << " : i1, f32\n"
        << "            %fo128_" << pfx << " = spirv.Select %is_excl, %fe128_" << pfx << ", %fi128_"
        << pfx << " : i1, f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << pfx << ", ^st128_" << pfx
        << ", ^st128d_" << pfx << "\n"
        << "            ^st128_" << pfx << ":\n"
        << "              %dp128_" << pfx << " = spirv.IAdd %w_dbase, %tid : i32\n";
    emit_rt_store_f(pfx + "128", "%dp128_" + pfx, "%fo128_" + pfx);
    out << "              spirv.Branch ^st128d_" << pfx << "\n"
        << "            ^st128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^sd_" << pfx << "\n"
        // ---- Subpath A2: N > 128 (512 elems/chunk, 1 barrier/chunk, 16B v4f / 8B v2i!) ----
        << "          ^s512_" << pfx << ":\n"
        << "            spirv.Store \"Function\" %v_ch, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_it, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_cf, " << id << " : f32\n"
        << "            %t4_" << pfx << " = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^chh_" << pfx << "\n"
        << "            ^chh_" << pfx << ":\n"
        << "              %ch_" << pfx << " = spirv.Load \"Function\" %v_ch : i32\n"
        << "              %chlt_" << pfx << " = spirv.ULessThan %ch_" << pfx << ", %N : i32\n"
        << "              spirv.BranchConditional %chlt_" << pfx << ", ^chb_" << pfx << ", ^che_"
        << pfx << "\n"
        << "            ^chb_" << pfx << ":\n"
        << "              %it_" << pfx << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %itb_" << pfx << " = spirv.BitwiseAnd %it_" << pfx << ", %c1 : i32\n"
        << "              %bnk_" << pfx << " = spirv.ShiftLeftLogical %itb_" << pfx << ", %c2 : i32, i32\n"
        << "              %ch0_" << pfx << " = spirv.IEqual %ch_" << pfx << ", %c0 : i32\n"
        << "              %chend_" << pfx << " = spirv.IAdd %ch_" << pfx << ", %c512 : i32\n"
        << "              %fch_" << pfx << " = spirv.ULessThanEqual %chend_" << pfx << ", %N : i32\n"
        << "              %fld_" << pfx << " = spirv.LogicalAnd %fch_" << pfx << ", %w_sal4 : i1\n"
        << "              %fst_" << pfx << " = spirv.LogicalAnd %fch_" << pfx << ", %w_dal4 : i1\n"
        << "              %g0_" << pfx << " = spirv.IAdd %ch_" << pfx << ", %t4_" << pfx << " : i32\n"
        // 1. Direct 4-elem/thread coalesced vector load (or guarded scalar for tail/unaligned)
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fld_" << pfx << ", ^fldv_" << pfx << ", ^flds_"
        << pfx << "\n"
        << "              ^fldv_" << pfx << ":\n"
        << "                %sel_" << pfx << " = spirv.IAdd %w_sbase, %g0_" << pfx << " : i32\n"
        << "                %svi_" << pfx << " = spirv.ShiftRightLogical %sel_" << pfx
        << ", %c2 : i32, i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_f32, ^lv32_" << pfx << ", ^lv16_" << pfx
        << "\n"
        << "                ^lv32_" << pfx << ":\n"
        << "                  %svp_" << pfx << " = spirv.AccessChain %b1_v4f[%c0, %svi_" << pfx
        << "] : " << b209::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                  %svv_" << pfx << " = spirv.Load \"StorageBuffer\" %svp_" << pfx
        << " : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "                  %vx" << k << "_" << pfx << " = spirv.CompositeExtract %svv_" << pfx
          << "[" << k << " : i32] : vector<4xf32>\n"
          << "                  spirv.Store \"Function\" %v_e" << k << ", %vx" << k << "_" << pfx
          << " : f32\n";
    }
    out << "                  spirv.Branch ^lvd_" << pfx << "\n"
        << "                ^lv16_" << pfx << ":\n"
        << "                  %shp_" << pfx << " = spirv.AccessChain %b1_v2i[%c0, %svi_" << pfx
        << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  %shv_" << pfx << " = spirv.Load \"StorageBuffer\" %shp_" << pfx
        << " : vector<2xi32>\n";
    b209::emit_rt_unpack_v2i_4f(out, pfx + "_lv", "%shv_" + pfx, "%vh0_" + pfx, "%vh1_" + pfx,
                                "%vh2_" + pfx, "%vh3_" + pfx);
    for (int k = 0; k < 4; ++k) {
      out << "                  spirv.Store \"Function\" %v_e" << k << ", %vh" << k << "_" << pfx
          << " : f32\n";
    }
    out << "                  spirv.Branch ^lvd_" << pfx << "\n"
        << "                ^lvd_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fldd_" << pfx << "\n"
        << "              ^flds_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_sl" + std::to_string(k);
      out << "                %gi_" << kt << " = spirv.IAdd %g0_" << pfx << ", %c" << k << " : i32\n"
          << "                %ok_" << kt << " = spirv.ULessThan %gi_" << kt << ", %N : i32\n"
          << "                spirv.Store \"Function\" %v_e" << k << ", " << id << " : f32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << kt << ", ^g_" << kt << ", ^d_" << kt
          << "\n"
          << "                ^g_" << kt << ":\n"
          << "                  %sp_" << kt << " = spirv.IAdd %w_sbase, %gi_" << kt << " : i32\n";
      emit_rt_load_f(kt, "%sp_" + kt, "%lv_" + kt);
      out << "                  spirv.Store \"Function\" %v_e" << k << ", %lv_" << kt << " : f32\n"
          << "                  spirv.Branch ^d_" << kt << "\n"
          << "                ^d_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^fldd_" << pfx << "\n"
        << "              ^fldd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    for (int k = 0; k < 4; ++k) {
      out << "              %e" << k << "_" << pfx << " = spirv.Load \"Function\" %v_e" << k
          << " : f32\n";
    }
    // 2. Local 4-elem scan + Wave scan + SINGLE WG barrier via double-banked shW[8]!
    emit_fop(pfx + "_ls1", op_kind, "%e0_" + pfx, "%e1_" + pfx, "%s1_" + pfx);
    emit_fop(pfx + "_ls2", op_kind, "%s1_" + pfx, "%e2_" + pfx, "%s2_" + pfx);
    emit_fop(pfx + "_ls3", op_kind, "%s2_" + pfx, "%e3_" + pfx, "%s3_" + pfx);
    emit_wave_scan_f(pfx + "512", op_kind, "%s3_" + pfx, "%wi_" + pfx, "%wp_" + pfx);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_sg_last, ^sw512_" << pfx << ", ^sw512d_"
        << pfx << "\n"
        << "              ^sw512_" << pfx << ":\n"
        << "                %wb_" << pfx << " = spirv.Bitcast %wi_" << pfx << " : f32 to i32\n"
        << "                %swi_" << pfx << " = spirv.IAdd %bnk_" << pfx << ", %sg_id : i32\n"
        << "                %swp_" << pfx << " = spirv.AccessChain %sh_wlo[%swi_" << pfx << "] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "                spirv.Store \"Workgroup\" %swp_" << pfx << ", %wb_" << pfx << " : i32\n"
        << "                spirv.Branch ^sw512d_" << pfx << "\n"
        << "              ^sw512d_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    const char* roff5[4] = {"%c0", "%c1", "%widx2_off", "%widx3_off"};
    for (int w = 0; w < 4; ++w) {
      out << "              %wr5_" << w << "_" << pfx << " = spirv.IAdd %bnk_" << pfx << ", "
          << roff5[w] << " : i32\n"
          << "              %wp5_" << w << "_" << pfx << " = spirv.AccessChain %sh_wlo[%wr5_" << w
          << "_" << pfx << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "              %wi5_" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wp5_" << w
          << "_" << pfx << " : i32\n"
          << "              %wf5_" << w << "_" << pfx << " = spirv.Bitcast %wi5_" << w << "_" << pfx
          << " : i32 to f32\n";
    }
    emit_fop(pfx + "5_01", op_kind, "%wf5_0_" + pfx, "%wf5_1_" + pfx, "%w5_01_" + pfx);
    emit_fop(pfx + "5_02", op_kind, "%w5_01_" + pfx, "%wf5_2_" + pfx, "%w5_02_" + pfx);
    emit_fop(pfx + "5_03", op_kind, "%w5_02_" + pfx, "%wf5_3_" + pfx, "%w5_03_" + pfx);
    out << "              %ctot_" << pfx << " = spirv.Select %is_sg64, %w5_01_" << pfx
        << ", %w5_03_" << pfx << " : i1, f32\n"
        << "              %pf5_23_" << pfx << " = spirv.Select %sg_eq2, %w5_01_" << pfx
        << ", %w5_02_" << pfx << " : i1, f32\n"
        << "              %wprf_" << pfx << " = spirv.Select %sg_eq1, %wf5_0_" << pfx
        << ", %pf5_23_" << pfx << " : i1, f32\n";
    emit_fop(pfx + "5_psg", op_kind, "%wprf_" + pfx, "%wp_" + pfx, "%psg_m_" + pfx);
    out << "              %psg_nz_" << pfx << " = spirv.Select %sg_eq0, %wp_" << pfx << ", %psg_m_"
        << pfx << " : i1, f32\n"
        << "              %psg_" << pfx << " = spirv.Select %lane_gt0, %psg_nz_" << pfx
        << ", %wprf_" << pfx << " : i1, f32\n"
        << "              %car_" << pfx << " = spirv.Load \"Function\" %v_cf : f32\n";
    emit_fop(pfx + "5_cp", op_kind, "%car_" + pfx, "%psg_" + pfx, "%c_psg_" + pfx);
    out << "              %tp_gt0_" << pfx << " = spirv.Select %tid_gt0, %c_psg_" << pfx
        << ", %car_" << pfx << " : i1, f32\n"
        << "              %tp_c0_" << pfx << " = spirv.Select %tid_gt0, %psg_" << pfx << ", " << id
        << " : i1, f32\n"
        << "              %tprf_" << pfx << " = spirv.Select %ch0_" << pfx << ", %tp_c0_" << pfx
        << ", %tp_gt0_" << pfx << " : i1, f32\n"
        << "              %no_tp_" << pfx << " = spirv.LogicalAnd %ch0_" << pfx
        << ", %tid_eq0 : i1\n";
    const std::string s_arr[4] = {"%e0_" + pfx, "%s1_" + pfx, "%s2_" + pfx, "%s3_" + pfx};
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_ap" + std::to_string(k);
      emit_fop(kt, op_kind, "%tprf_" + pfx, s_arr[k], "%in0_" + kt);
      out << "              %inc_" << k << "_" << pfx << " = spirv.Select %no_tp_" << pfx << ", "
          << s_arr[k] << ", %in0_" << kt << " : i1, f32\n";
    }
    const std::string exc_arr[4] = {"%tprf_" + pfx, "%inc_0_" + pfx, "%inc_1_" + pfx,
                                    "%inc_2_" + pfx};
    for (int k = 0; k < 4; ++k) {
      out << "              %out_" << k << "_" << pfx << " = spirv.Select %is_excl, " << exc_arr[k]
          << ", %inc_" << k << "_" << pfx << " : i1, f32\n";
    }
    // 3. Direct 4-elem/thread coalesced vector store (or guarded scalar for tail/unaligned)
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fst_" << pfx << ", ^fstv_" << pfx << ", ^fsts_"
        << pfx << "\n"
        << "              ^fstv_" << pfx << ":\n"
        << "                %del_" << pfx << " = spirv.IAdd %w_dbase, %g0_" << pfx << " : i32\n"
        << "                %dvi_" << pfx << " = spirv.ShiftRightLogical %del_" << pfx
        << ", %c2 : i32, i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_f32, ^sv32_" << pfx << ", ^sv16_" << pfx
        << "\n"
        << "                ^sv32_" << pfx << ":\n"
        << "                  %dv4_" << pfx << " = spirv.CompositeConstruct %out_0_" << pfx
        << ", %out_1_" << pfx << ", %out_2_" << pfx << ", %out_3_" << pfx
        << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                  %dvp_" << pfx << " = spirv.AccessChain %b0_v4f[%c0, %dvi_" << pfx
        << "] : " << b209::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %dvp_" << pfx << ", %dv4_" << pfx
        << " : vector<4xf32>\n"
        << "                  spirv.Branch ^svd_" << pfx << "\n"
        << "                ^sv16_" << pfx << ":\n";
    b209::emit_rt_pack2_16(out, pfx + "_p01", "%out_0_" + pfx, "%out_1_" + pfx, "%pk01_" + pfx);
    b209::emit_rt_pack2_16(out, pfx + "_p23", "%out_2_" + pfx, "%out_3_" + pfx, "%pk23_" + pfx);
    out << "                  %dv2_" << pfx << " = spirv.CompositeConstruct %pk01_" << pfx
        << ", %pk23_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
        << "                  %dhp_" << pfx << " = spirv.AccessChain %b0_v2i[%c0, %dvi_" << pfx
        << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %dhp_" << pfx << ", %dv2_" << pfx
        << " : vector<2xi32>\n"
        << "                  spirv.Branch ^svd_" << pfx << "\n"
        << "                ^svd_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fstd_" << pfx << "\n"
        << "              ^fsts_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_ss" + std::to_string(k);
      out << "                %gi_" << kt << " = spirv.IAdd %g0_" << pfx << ", %c" << k << " : i32\n"
          << "                %ok_" << kt << " = spirv.ULessThan %gi_" << kt << ", %N : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << kt << ", ^g_" << kt << ", ^d_" << kt
          << "\n"
          << "                ^g_" << kt << ":\n"
          << "                  %dp_" << kt << " = spirv.IAdd %w_dbase, %gi_" << kt << " : i32\n";
      emit_rt_store_f(kt, "%dp_" + kt, "%out_" + std::to_string(k) + "_" + pfx);
      out << "                  spirv.Branch ^d_" << kt << "\n"
          << "                ^d_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^fstd_" << pfx << "\n"
        << "              ^fstd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    emit_fop(pfx + "5_nc", op_kind, "%car_" + pfx, "%ctot_" + pfx, "%ncar0_" + pfx);
    out << "              %ncar_" << pfx << " = spirv.Select %ch0_" << pfx << ", %ctot_" << pfx
        << ", %ncar0_" << pfx << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_cf, %ncar_" << pfx << " : f32\n"
        << "              spirv.Branch ^chc_" << pfx << "\n"
        << "            ^chc_" << pfx << ":\n"
        << "              %itn_" << pfx << " = spirv.IAdd %it_" << pfx << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %itn_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_ch, %chend_" << pfx << " : i32\n"
        << "              spirv.Branch ^chh_" << pfx << "\n"
        << "            ^che_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^sd_" << pfx << "\n"
        << "          ^sd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Emit 128-thread WG-parallel scan for i32 (1 barrier/chunk, 16B v4i loads/stores!)
  auto emit_lds_scan_i32 = [&](const std::string& pfx) {
    auto emit_i32_op = [&](const std::string& t, const std::string& a, const std::string& b,
                           const std::string& r) {
      out << "            %ia_" << t << " = spirv.IAdd " << a << ", " << b << " : i32\n"
          << "            %im_" << t << " = spirv.IMul " << a << ", " << b << " : i32\n"
          << "            " << r << " = spirv.Select %is_mul, %im_" << t << ", %ia_" << t
          << " : i1, i32\n";
    };
    out << "          %id32_" << pfx << " = spirv.Select %is_mul, %c1, %c0 : i1, i32\n"
        << "          %le128_" << pfx << " = spirv.ULessThanEqual %N, %c128 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %le128_" << pfx << ", ^s128_" << pfx << ", ^s512_"
        << pfx << "\n"
        << "          ^s128_" << pfx << ":\n"
        << "            %ok_" << pfx << " = spirv.ULessThan %tid, %N : i32\n"
        << "            spirv.Store \"Function\" %v_l0, %id32_" << pfx << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << pfx << ", ^ld128_" << pfx
        << ", ^ld128d_" << pfx << "\n"
        << "            ^ld128_" << pfx << ":\n"
        << "              %sp128_" << pfx << " = spirv.IAdd %w_sbase, %tid : i32\n"
        << "              %lp128_" << pfx << " = spirv.AccessChain %b1_i32[%c0, %sp128_" << pfx
        << "] : " << b209::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %lv128_" << pfx << " = spirv.Load \"StorageBuffer\" %lp128_" << pfx
        << " : i32\n"
        << "              spirv.Store \"Function\" %v_l0, %lv128_" << pfx << " : i32\n"
        << "              spirv.Branch ^ld128d_" << pfx << "\n"
        << "            ^ld128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %v128_" << pfx << " = spirv.Load \"Function\" %v_l0 : i32\n";
    emit_wave_scan_i32(pfx + "128", "%v128_" + pfx, "%wi128_" + pfx, "%wp128_" + pfx);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_sg_last, ^sw128_" << pfx << ", ^sw128d_"
        << pfx << "\n"
        << "            ^sw128_" << pfx << ":\n"
        << "              %swp128_" << pfx << " = spirv.AccessChain %sh_wlo[%sg_id] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %swp128_" << pfx << ", %wi128_" << pfx
        << " : i32\n"
        << "              spirv.Branch ^sw128d_" << pfx << "\n"
        << "            ^sw128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    const char* ridx128[3] = {"%c0", "%c1", "%widx2_off"};
    for (int w = 0; w < 3; ++w) {
      out << "            %wp" << w << "_" << pfx << " = spirv.AccessChain %sh_wlo[" << ridx128[w]
          << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "            %wi" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wp" << w << "_"
          << pfx << " : i32\n";
    }
    emit_i32_op(pfx + "128_01", "%wi0_" + pfx, "%wi1_" + pfx, "%w01_" + pfx);
    emit_i32_op(pfx + "128_02", "%w01_" + pfx, "%wi2_" + pfx, "%w02_" + pfx);
    out << "            %pf23_" << pfx << " = spirv.Select %sg_eq2, %w01_" << pfx << ", %w02_"
        << pfx << " : i1, i32\n"
        << "            %pf13_" << pfx << " = spirv.Select %sg_eq1, %wi0_" << pfx << ", %pf23_"
        << pfx << " : i1, i32\n";
    emit_i32_op(pfx + "128_ci", "%pf13_" + pfx, "%wi128_" + pfx, "%inc128_" + pfx);
    emit_i32_op(pfx + "128_ce", "%pf13_" + pfx, "%wp128_" + pfx, "%exc128_" + pfx);
    out << "            %fi128_" << pfx << " = spirv.Select %sg_eq0, %wi128_" << pfx << ", %inc128_"
        << pfx << " : i1, i32\n"
        << "            %fe128_0_" << pfx << " = spirv.Select %lane_gt0, %exc128_" << pfx
        << ", %pf13_" << pfx << " : i1, i32\n"
        << "            %fe128_" << pfx << " = spirv.Select %sg_eq0, %wp128_" << pfx
        << ", %fe128_0_" << pfx << " : i1, i32\n"
        << "            %fo128_" << pfx << " = spirv.Select %is_excl, %fe128_" << pfx << ", %fi128_"
        << pfx << " : i1, i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << pfx << ", ^st128_" << pfx
        << ", ^st128d_" << pfx << "\n"
        << "            ^st128_" << pfx << ":\n"
        << "              %dp128_" << pfx << " = spirv.IAdd %w_dbase, %tid : i32\n"
        << "              %stp128_" << pfx << " = spirv.AccessChain %b0_i32[%c0, %dp128_" << pfx
        << "] : " << b209::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %stp128_" << pfx << ", %fo128_" << pfx
        << " : i32\n"
        << "              spirv.Branch ^st128d_" << pfx << "\n"
        << "            ^st128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^sd_" << pfx << "\n"
        << "          ^s512_" << pfx << ":\n"
        << "            spirv.Store \"Function\" %v_ch, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_it, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_cl, %id32_" << pfx << " : i32\n"
        << "            %t4_" << pfx << " = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^chh_" << pfx << "\n"
        << "            ^chh_" << pfx << ":\n"
        << "              %ch_" << pfx << " = spirv.Load \"Function\" %v_ch : i32\n"
        << "              %chlt_" << pfx << " = spirv.ULessThan %ch_" << pfx << ", %N : i32\n"
        << "              spirv.BranchConditional %chlt_" << pfx << ", ^chb_" << pfx << ", ^che_"
        << pfx << "\n"
        << "            ^chb_" << pfx << ":\n"
        << "              %it_" << pfx << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %itb_" << pfx << " = spirv.BitwiseAnd %it_" << pfx << ", %c1 : i32\n"
        << "              %bnk_" << pfx << " = spirv.ShiftLeftLogical %itb_" << pfx << ", %c2 : i32, i32\n"
        << "              %ch0_" << pfx << " = spirv.IEqual %ch_" << pfx << ", %c0 : i32\n"
        << "              %chend_" << pfx << " = spirv.IAdd %ch_" << pfx << ", %c512 : i32\n"
        << "              %fch_" << pfx << " = spirv.ULessThanEqual %chend_" << pfx << ", %N : i32\n"
        << "              %fld_" << pfx << " = spirv.LogicalAnd %fch_" << pfx << ", %w_sal4 : i1\n"
        << "              %fst_" << pfx << " = spirv.LogicalAnd %fch_" << pfx << ", %w_dal4 : i1\n"
        << "              %g0_" << pfx << " = spirv.IAdd %ch_" << pfx << ", %t4_" << pfx << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fld_" << pfx << ", ^fldv_" << pfx << ", ^flds_"
        << pfx << "\n"
        << "              ^fldv_" << pfx << ":\n"
        << "                %sel_" << pfx << " = spirv.IAdd %w_sbase, %g0_" << pfx << " : i32\n"
        << "                %svi_" << pfx << " = spirv.ShiftRightLogical %sel_" << pfx
        << ", %c2 : i32, i32\n"
        << "                %svp_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %svi_" << pfx
        << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %svv_" << pfx << " = spirv.Load \"StorageBuffer\" %svp_" << pfx
        << " : vector<4xi32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "                %vx" << k << "_" << pfx << " = spirv.CompositeExtract %svv_" << pfx
          << "[" << k << " : i32] : vector<4xi32>\n"
          << "                spirv.Store \"Function\" %v_il" << k << ", %vx" << k << "_" << pfx
          << " : i32\n";
    }
    out << "                spirv.Branch ^fldd_" << pfx << "\n"
        << "              ^flds_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_sl" + std::to_string(k);
      out << "                %gi_" << kt << " = spirv.IAdd %g0_" << pfx << ", %c" << k << " : i32\n"
          << "                %ok_" << kt << " = spirv.ULessThan %gi_" << kt << ", %N : i32\n"
          << "                spirv.Store \"Function\" %v_il" << k << ", %id32_" << pfx << " : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << kt << ", ^g_" << kt << ", ^d_" << kt
          << "\n"
          << "                ^g_" << kt << ":\n"
          << "                  %sp_" << kt << " = spirv.IAdd %w_sbase, %gi_" << kt << " : i32\n"
          << "                  %ap_" << kt << " = spirv.AccessChain %b1_i32[%c0, %sp_" << kt
          << "] : " << b209::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                  %lv_" << kt << " = spirv.Load \"StorageBuffer\" %ap_" << kt
          << " : i32\n"
          << "                  spirv.Store \"Function\" %v_il" << k << ", %lv_" << kt << " : i32\n"
          << "                  spirv.Branch ^d_" << kt << "\n"
          << "                ^d_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^fldd_" << pfx << "\n"
        << "              ^fldd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    for (int k = 0; k < 4; ++k) {
      out << "              %e" << k << "_" << pfx << " = spirv.Load \"Function\" %v_il" << k
          << " : i32\n";
    }
    emit_i32_op(pfx + "_ls1", "%e0_" + pfx, "%e1_" + pfx, "%s1_" + pfx);
    emit_i32_op(pfx + "_ls2", "%s1_" + pfx, "%e2_" + pfx, "%s2_" + pfx);
    emit_i32_op(pfx + "_ls3", "%s2_" + pfx, "%e3_" + pfx, "%s3_" + pfx);
    emit_wave_scan_i32(pfx + "512", "%s3_" + pfx, "%wi_" + pfx, "%wp_" + pfx);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_sg_last, ^sw512_" << pfx << ", ^sw512d_"
        << pfx << "\n"
        << "              ^sw512_" << pfx << ":\n"
        << "                %swi_" << pfx << " = spirv.IAdd %bnk_" << pfx << ", %sg_id : i32\n"
        << "                %swp_" << pfx << " = spirv.AccessChain %sh_wlo[%swi_" << pfx << "] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "                spirv.Store \"Workgroup\" %swp_" << pfx << ", %wi_" << pfx << " : i32\n"
        << "                spirv.Branch ^sw512d_" << pfx << "\n"
        << "              ^sw512d_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    const char* roff5[4] = {"%c0", "%c1", "%widx2_off", "%widx3_off"};
    for (int w = 0; w < 4; ++w) {
      out << "              %wr5_" << w << "_" << pfx << " = spirv.IAdd %bnk_" << pfx << ", "
          << roff5[w] << " : i32\n"
          << "              %wp5_" << w << "_" << pfx << " = spirv.AccessChain %sh_wlo[%wr5_" << w
          << "_" << pfx << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "              %wi5_" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wp5_" << w
          << "_" << pfx << " : i32\n";
    }
    emit_i32_op(pfx + "5_01", "%wi5_0_" + pfx, "%wi5_1_" + pfx, "%w5_01_" + pfx);
    emit_i32_op(pfx + "5_02", "%w5_01_" + pfx, "%wi5_2_" + pfx, "%w5_02_" + pfx);
    emit_i32_op(pfx + "5_03", "%w5_02_" + pfx, "%wi5_3_" + pfx, "%w5_03_" + pfx);
    out << "              %ctot_" << pfx << " = spirv.Select %is_sg64, %w5_01_" << pfx
        << ", %w5_03_" << pfx << " : i1, i32\n"
        << "              %pf5_23_" << pfx << " = spirv.Select %sg_eq2, %w5_01_" << pfx
        << ", %w5_02_" << pfx << " : i1, i32\n"
        << "              %wprf_" << pfx << " = spirv.Select %sg_eq1, %wi5_0_" << pfx
        << ", %pf5_23_" << pfx << " : i1, i32\n";
    emit_i32_op(pfx + "5_psg", "%wprf_" + pfx, "%wp_" + pfx, "%psg_m_" + pfx);
    out << "              %psg_nz_" << pfx << " = spirv.Select %sg_eq0, %wp_" << pfx << ", %psg_m_"
        << pfx << " : i1, i32\n"
        << "              %psg_" << pfx << " = spirv.Select %lane_gt0, %psg_nz_" << pfx
        << ", %wprf_" << pfx << " : i1, i32\n"
        << "              %car_" << pfx << " = spirv.Load \"Function\" %v_cl : i32\n";
    emit_i32_op(pfx + "5_cp", "%car_" + pfx, "%psg_" + pfx, "%c_psg_" + pfx);
    out << "              %tp_gt0_" << pfx << " = spirv.Select %tid_gt0, %c_psg_" << pfx
        << ", %car_" << pfx << " : i1, i32\n"
        << "              %tp_c0_" << pfx << " = spirv.Select %tid_gt0, %psg_" << pfx
        << ", %id32_" << pfx << " : i1, i32\n"
        << "              %tprf_" << pfx << " = spirv.Select %ch0_" << pfx << ", %tp_c0_" << pfx
        << ", %tp_gt0_" << pfx << " : i1, i32\n";
    const std::string s_arr[4] = {"%e0_" + pfx, "%s1_" + pfx, "%s2_" + pfx, "%s3_" + pfx};
    for (int k = 0; k < 4; ++k) {
      emit_i32_op(pfx + "_ap" + std::to_string(k), "%tprf_" + pfx, s_arr[k],
                  "%inc_" + std::to_string(k) + "_" + pfx);
    }
    const std::string exc_arr[4] = {"%tprf_" + pfx, "%inc_0_" + pfx, "%inc_1_" + pfx,
                                    "%inc_2_" + pfx};
    for (int k = 0; k < 4; ++k) {
      out << "              %out_" << k << "_" << pfx << " = spirv.Select %is_excl, " << exc_arr[k]
          << ", %inc_" << k << "_" << pfx << " : i1, i32\n";
    }
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fst_" << pfx << ", ^fstv_" << pfx << ", ^fsts_"
        << pfx << "\n"
        << "              ^fstv_" << pfx << ":\n"
        << "                %del_" << pfx << " = spirv.IAdd %w_dbase, %g0_" << pfx << " : i32\n"
        << "                %dvi_" << pfx << " = spirv.ShiftRightLogical %del_" << pfx
        << ", %c2 : i32, i32\n"
        << "                %dv4_" << pfx << " = spirv.CompositeConstruct %out_0_" << pfx
        << ", %out_1_" << pfx << ", %out_2_" << pfx << ", %out_3_" << pfx
        << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %dvp_" << pfx << " = spirv.AccessChain %b0_v4i[%c0, %dvi_" << pfx
        << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %dvp_" << pfx << ", %dv4_" << pfx
        << " : vector<4xi32>\n"
        << "                spirv.Branch ^fstd_" << pfx << "\n"
        << "              ^fsts_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_ss" + std::to_string(k);
      out << "                %gi_" << kt << " = spirv.IAdd %g0_" << pfx << ", %c" << k << " : i32\n"
          << "                %ok_" << kt << " = spirv.ULessThan %gi_" << kt << ", %N : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << kt << ", ^g_" << kt << ", ^d_" << kt
          << "\n"
          << "                ^g_" << kt << ":\n"
          << "                  %dp_" << kt << " = spirv.IAdd %w_dbase, %gi_" << kt << " : i32\n"
          << "                  %ap_" << kt << " = spirv.AccessChain %b0_i32[%c0, %dp_" << kt
          << "] : " << b209::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %ap_" << kt << ", %out_" << k << "_"
          << pfx << " : i32\n"
          << "                  spirv.Branch ^d_" << kt << "\n"
          << "                ^d_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^fstd_" << pfx << "\n"
        << "              ^fstd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    emit_i32_op(pfx + "5_nc", "%car_" + pfx, "%ctot_" + pfx, "%ncar_" + pfx);
    out << "              spirv.Store \"Function\" %v_cl, %ncar_" << pfx << " : i32\n"
        << "              spirv.Branch ^chc_" << pfx << "\n"
        << "            ^chc_" << pfx << ":\n"
        << "              %itn_" << pfx << " = spirv.IAdd %it_" << pfx << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %itn_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_ch, %chend_" << pfx << " : i32\n"
        << "              spirv.Branch ^chh_" << pfx << "\n"
        << "            ^che_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^sd_" << pfx << "\n"
        << "          ^sd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Emit 128-thread WG-parallel scan for i64 AND widening i32 -> i64 (1 barrier/chunk, 2x16B v4i!)
  auto emit_lds_scan_i64 = [&](const std::string& pfx) {
    auto emit_ld_i64_src = [&](const std::string& kt, const std::string& sp_ssa) {
      out << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %dt_i32, ^l32_" << kt << ", ^l64_" << kt
          << "\n"
          << "                ^l32_" << kt << ":\n"
          << "                  %a32_" << kt << " = spirv.AccessChain %b1_i32[%c0, " << sp_ssa
          << "] : " << b209::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                  %v32_" << kt << " = spirv.Load \"StorageBuffer\" %a32_" << kt
          << " : i32\n"
          << "                  %h32_" << kt << " = spirv.ShiftRightArithmetic %v32_" << kt
          << ", %c31 : i32, i32\n"
          << "                  spirv.Store \"Function\" %v_l0, %v32_" << kt << " : i32\n"
          << "                  spirv.Store \"Function\" %v_h0, %h32_" << kt << " : i32\n"
          << "                  spirv.Branch ^ldd_" << kt << "\n"
          << "                ^l64_" << kt << ":\n"
          << "                  %a64_" << kt << " = spirv.AccessChain %b1_v2i[%c0, " << sp_ssa
          << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  %v64_" << kt << " = spirv.Load \"StorageBuffer\" %a64_" << kt
          << " : vector<2xi32>\n"
          << "                  %vl64_" << kt << " = spirv.CompositeExtract %v64_" << kt
          << "[0 : i32] : vector<2xi32>\n"
          << "                  %vh64_" << kt << " = spirv.CompositeExtract %v64_" << kt
          << "[1 : i32] : vector<2xi32>\n"
          << "                  spirv.Store \"Function\" %v_l0, %vl64_" << kt << " : i32\n"
          << "                  spirv.Store \"Function\" %v_h0, %vh64_" << kt << " : i32\n"
          << "                  spirv.Branch ^ldd_" << kt << "\n"
          << "                ^ldd_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    };
    out << "          %id64l_" << pfx << " = spirv.Select %is_mul, %c1, %c0 : i1, i32\n"
        << "          %le128_" << pfx << " = spirv.ULessThanEqual %N, %c128 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %le128_" << pfx << ", ^s128_" << pfx << ", ^s512_"
        << pfx << "\n"
        << "          ^s128_" << pfx << ":\n"
        << "            %ok_" << pfx << " = spirv.ULessThan %tid, %N : i32\n"
        << "            spirv.Store \"Function\" %v_l0, %id64l_" << pfx << " : i32\n"
        << "            spirv.Store \"Function\" %v_h0, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << pfx << ", ^ld128_" << pfx
        << ", ^ld128d_" << pfx << "\n"
        << "            ^ld128_" << pfx << ":\n"
        << "              %sp128_" << pfx << " = spirv.IAdd %w_sbase, %tid : i32\n";
    emit_ld_i64_src(pfx + "128", "%sp128_" + pfx);
    out << "              spirv.Branch ^ld128d_" << pfx << "\n"
        << "            ^ld128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %vl128_" << pfx << " = spirv.Load \"Function\" %v_l0 : i32\n"
        << "            %vh128_" << pfx << " = spirv.Load \"Function\" %v_h0 : i32\n";
    emit_wave_scan_i64(pfx + "128", "%vl128_" + pfx, "%vh128_" + pfx, "%wil128_" + pfx,
                       "%wih128_" + pfx, "%wpl128_" + pfx, "%wph128_" + pfx);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_sg_last, ^sw128_" << pfx << ", ^sw128d_"
        << pfx << "\n"
        << "            ^sw128_" << pfx << ":\n"
        << "              %swpl128_" << pfx << " = spirv.AccessChain %sh_wlo[%sg_id] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "              %swph128_" << pfx << " = spirv.AccessChain %sh_whi[%sg_id] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %swpl128_" << pfx << ", %wil128_" << pfx
        << " : i32\n"
        << "              spirv.Store \"Workgroup\" %swph128_" << pfx << ", %wih128_" << pfx
        << " : i32\n"
        << "              spirv.Branch ^sw128d_" << pfx << "\n"
        << "            ^sw128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    const char* ridx128[3] = {"%c0", "%c1", "%widx2_off"};
    for (int w = 0; w < 3; ++w) {
      out << "            %wpl" << w << "_" << pfx << " = spirv.AccessChain %sh_wlo[" << ridx128[w]
          << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "            %wph" << w << "_" << pfx << " = spirv.AccessChain %sh_whi[" << ridx128[w]
          << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "            %wil" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wpl" << w << "_"
          << pfx << " : i32\n"
          << "            %wih" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wph" << w << "_"
          << pfx << " : i32\n";
    }
    emit_i64_op(pfx + "128_01", "%wil0_" + pfx, "%wih0_" + pfx, "%wil1_" + pfx, "%wih1_" + pfx,
                "%w01l_" + pfx, "%w01h_" + pfx);
    emit_i64_op(pfx + "128_02", "%w01l_" + pfx, "%w01h_" + pfx, "%wil2_" + pfx, "%wih2_" + pfx,
                "%w02l_" + pfx, "%w02h_" + pfx);
    out << "            %pf23l_" << pfx << " = spirv.Select %sg_eq2, %w01l_" << pfx << ", %w02l_"
        << pfx << " : i1, i32\n"
        << "            %pf23h_" << pfx << " = spirv.Select %sg_eq2, %w01h_" << pfx << ", %w02h_"
        << pfx << " : i1, i32\n"
        << "            %pf13l_" << pfx << " = spirv.Select %sg_eq1, %wil0_" << pfx << ", %pf23l_"
        << pfx << " : i1, i32\n"
        << "            %pf13h_" << pfx << " = spirv.Select %sg_eq1, %wih0_" << pfx << ", %pf23h_"
        << pfx << " : i1, i32\n";
    emit_i64_op(pfx + "128_ci", "%pf13l_" + pfx, "%pf13h_" + pfx, "%wil128_" + pfx,
                "%wih128_" + pfx, "%incl128_" + pfx, "%inch128_" + pfx);
    emit_i64_op(pfx + "128_ce", "%pf13l_" + pfx, "%pf13h_" + pfx, "%wpl128_" + pfx,
                "%wph128_" + pfx, "%excl128_" + pfx, "%exch128_" + pfx);
    out << "            %fil128_" << pfx << " = spirv.Select %sg_eq0, %wil128_" << pfx
        << ", %incl128_" << pfx << " : i1, i32\n"
        << "            %fih128_" << pfx << " = spirv.Select %sg_eq0, %wih128_" << pfx
        << ", %inch128_" << pfx << " : i1, i32\n"
        << "            %fel128_0_" << pfx << " = spirv.Select %lane_gt0, %excl128_" << pfx
        << ", %pf13l_" << pfx << " : i1, i32\n"
        << "            %feh128_0_" << pfx << " = spirv.Select %lane_gt0, %exch128_" << pfx
        << ", %pf13h_" << pfx << " : i1, i32\n"
        << "            %fel128_" << pfx << " = spirv.Select %sg_eq0, %wpl128_" << pfx
        << ", %fel128_0_" << pfx << " : i1, i32\n"
        << "            %feh128_" << pfx << " = spirv.Select %sg_eq0, %wph128_" << pfx
        << ", %feh128_0_" << pfx << " : i1, i32\n"
        << "            %fol128_" << pfx << " = spirv.Select %is_excl, %fel128_" << pfx
        << ", %fil128_" << pfx << " : i1, i32\n"
        << "            %foh128_" << pfx << " = spirv.Select %is_excl, %feh128_" << pfx
        << ", %fih128_" << pfx << " : i1, i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << pfx << ", ^st128_" << pfx
        << ", ^st128d_" << pfx << "\n"
        << "            ^st128_" << pfx << ":\n"
        << "              %dp128_" << pfx << " = spirv.IAdd %w_dbase, %tid : i32\n"
        << "              %v2_" << pfx << " = spirv.CompositeConstruct %fol128_" << pfx
        << ", %foh128_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
        << "              %stp128_" << pfx << " = spirv.AccessChain %b0_v2i[%c0, %dp128_" << pfx
        << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %stp128_" << pfx << ", %v2_" << pfx
        << " : vector<2xi32>\n"
        << "              spirv.Branch ^st128d_" << pfx << "\n"
        << "            ^st128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^sd_" << pfx << "\n"
        << "          ^s512_" << pfx << ":\n"
        << "            spirv.Store \"Function\" %v_ch, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_it, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_cl, %id64l_" << pfx << " : i32\n"
        << "            spirv.Store \"Function\" %v_chh, %c0 : i32\n"
        << "            %t4_" << pfx << " = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^chh_" << pfx << "\n"
        << "            ^chh_" << pfx << ":\n"
        << "              %ch_" << pfx << " = spirv.Load \"Function\" %v_ch : i32\n"
        << "              %chlt_" << pfx << " = spirv.ULessThan %ch_" << pfx << ", %N : i32\n"
        << "              spirv.BranchConditional %chlt_" << pfx << ", ^chb_" << pfx << ", ^che_"
        << pfx << "\n"
        << "            ^chb_" << pfx << ":\n"
        << "              %it_" << pfx << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %itb_" << pfx << " = spirv.BitwiseAnd %it_" << pfx << ", %c1 : i32\n"
        << "              %bnk_" << pfx << " = spirv.ShiftLeftLogical %itb_" << pfx << ", %c2 : i32, i32\n"
        << "              %ch0_" << pfx << " = spirv.IEqual %ch_" << pfx << ", %c0 : i32\n"
        << "              %chend_" << pfx << " = spirv.IAdd %ch_" << pfx << ", %c512 : i32\n"
        << "              %fch_" << pfx << " = spirv.ULessThanEqual %chend_" << pfx << ", %N : i32\n"
        << "              %fld_" << pfx << " = spirv.LogicalAnd %fch_" << pfx << ", %w_sal4 : i1\n"
        << "              %fst_" << pfx << " = spirv.LogicalAnd %fch_" << pfx << ", %w_dal4 : i1\n"
        << "              %g0_" << pfx << " = spirv.IAdd %ch_" << pfx << ", %t4_" << pfx << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fld_" << pfx << ", ^fldv_" << pfx << ", ^flds_"
        << pfx << "\n"
        << "              ^fldv_" << pfx << ":\n"
        << "                %sel_" << pfx << " = spirv.IAdd %w_sbase, %g0_" << pfx << " : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_i32, ^lv32_" << pfx << ", ^lv64_" << pfx
        << "\n"
        << "                ^lv32_" << pfx << ":\n"
        << "                  %svi32_" << pfx << " = spirv.ShiftRightLogical %sel_" << pfx
        << ", %c2 : i32, i32\n"
        << "                  %svp32_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %svi32_" << pfx
        << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %svv32_" << pfx << " = spirv.Load \"StorageBuffer\" %svp32_" << pfx
        << " : vector<4xi32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "                  %vx32_" << k << "_" << pfx << " = spirv.CompositeExtract %svv32_"
          << pfx << "[" << k << " : i32] : vector<4xi32>\n"
          << "                  %vh32_" << k << "_" << pfx
          << " = spirv.ShiftRightArithmetic %vx32_" << k << "_" << pfx << ", %c31 : i32, i32\n"
          << "                  spirv.Store \"Function\" %v_il" << k << ", %vx32_" << k << "_" << pfx
          << " : i32\n"
          << "                  spirv.Store \"Function\" %v_ih" << k << ", %vh32_" << k << "_" << pfx
          << " : i32\n";
    }
    out << "                  spirv.Branch ^lvd_" << pfx << "\n"
        << "                ^lv64_" << pfx << ":\n"
        << "                  %svia_" << pfx << " = spirv.ShiftRightLogical %sel_" << pfx
        << ", %c1 : i32, i32\n"
        << "                  %svib_" << pfx << " = spirv.IAdd %svia_" << pfx << ", %c1 : i32\n"
        << "                  %svpa_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %svia_" << pfx
        << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %svpb_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %svib_" << pfx
        << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %svva_" << pfx << " = spirv.Load \"StorageBuffer\" %svpa_" << pfx
        << " : vector<4xi32>\n"
        << "                  %svvb_" << pfx << " = spirv.Load \"StorageBuffer\" %svpb_" << pfx
        << " : vector<4xi32>\n"
        << "                  %l0a_" << pfx << " = spirv.CompositeExtract %svva_" << pfx << "[0 : i32] : vector<4xi32>\n"
        << "                  %h0a_" << pfx << " = spirv.CompositeExtract %svva_" << pfx << "[1 : i32] : vector<4xi32>\n"
        << "                  %l1a_" << pfx << " = spirv.CompositeExtract %svva_" << pfx << "[2 : i32] : vector<4xi32>\n"
        << "                  %h1a_" << pfx << " = spirv.CompositeExtract %svva_" << pfx << "[3 : i32] : vector<4xi32>\n"
        << "                  %l2a_" << pfx << " = spirv.CompositeExtract %svvb_" << pfx << "[0 : i32] : vector<4xi32>\n"
        << "                  %h2a_" << pfx << " = spirv.CompositeExtract %svvb_" << pfx << "[1 : i32] : vector<4xi32>\n"
        << "                  %l3a_" << pfx << " = spirv.CompositeExtract %svvb_" << pfx << "[2 : i32] : vector<4xi32>\n"
        << "                  %h3a_" << pfx << " = spirv.CompositeExtract %svvb_" << pfx << "[3 : i32] : vector<4xi32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "                  spirv.Store \"Function\" %v_il" << k << ", %l" << k << "a_" << pfx
          << " : i32\n"
          << "                  spirv.Store \"Function\" %v_ih" << k << ", %h" << k << "a_" << pfx
          << " : i32\n";
    }
    out << "                  spirv.Branch ^lvd_" << pfx << "\n"
        << "                ^lvd_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fldd_" << pfx << "\n"
        << "              ^flds_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_sl" + std::to_string(k);
      out << "                %gi_" << kt << " = spirv.IAdd %g0_" << pfx << ", %c" << k << " : i32\n"
          << "                %ok_" << kt << " = spirv.ULessThan %gi_" << kt << ", %N : i32\n"
          << "                spirv.Store \"Function\" %v_l0, %id64l_" << pfx << " : i32\n"
          << "                spirv.Store \"Function\" %v_h0, %c0 : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << kt << ", ^g_" << kt << ", ^d_" << kt
          << "\n"
          << "                ^g_" << kt << ":\n"
          << "                  %sp_" << kt << " = spirv.IAdd %w_sbase, %gi_" << kt << " : i32\n";
      emit_ld_i64_src(kt, "%sp_" + kt);
      out << "                  spirv.Branch ^d_" << kt << "\n"
          << "                ^d_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %sl_" << kt << " = spirv.Load \"Function\" %v_l0 : i32\n"
          << "                %sh_" << kt << " = spirv.Load \"Function\" %v_h0 : i32\n"
          << "                spirv.Store \"Function\" %v_il" << k << ", %sl_" << kt << " : i32\n"
          << "                spirv.Store \"Function\" %v_ih" << k << ", %sh_" << kt << " : i32\n";
    }
    out << "                spirv.Branch ^fldd_" << pfx << "\n"
        << "              ^fldd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    for (int k = 0; k < 4; ++k) {
      out << "              %el" << k << "_" << pfx << " = spirv.Load \"Function\" %v_il" << k
          << " : i32\n"
          << "              %eh" << k << "_" << pfx << " = spirv.Load \"Function\" %v_ih" << k
          << " : i32\n";
    }
    emit_i64_op(pfx + "_ls1", "%el0_" + pfx, "%eh0_" + pfx, "%el1_" + pfx, "%eh1_" + pfx,
                "%sl1_" + pfx, "%sh1_" + pfx);
    emit_i64_op(pfx + "_ls2", "%sl1_" + pfx, "%sh1_" + pfx, "%el2_" + pfx, "%eh2_" + pfx,
                "%sl2_" + pfx, "%sh2_" + pfx);
    emit_i64_op(pfx + "_ls3", "%sl2_" + pfx, "%sh2_" + pfx, "%el3_" + pfx, "%eh3_" + pfx,
                "%sl3_" + pfx, "%sh3_" + pfx);
    emit_wave_scan_i64(pfx + "512", "%sl3_" + pfx, "%sh3_" + pfx, "%wil_" + pfx, "%wih_" + pfx,
                       "%wpl_" + pfx, "%wph_" + pfx);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_sg_last, ^sw512_" << pfx << ", ^sw512d_"
        << pfx << "\n"
        << "              ^sw512_" << pfx << ":\n"
        << "                %swi_" << pfx << " = spirv.IAdd %bnk_" << pfx << ", %sg_id : i32\n"
        << "                %swpl_" << pfx << " = spirv.AccessChain %sh_wlo[%swi_" << pfx << "] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "                %swph_" << pfx << " = spirv.AccessChain %sh_whi[%swi_" << pfx << "] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "                spirv.Store \"Workgroup\" %swpl_" << pfx << ", %wil_" << pfx << " : i32\n"
        << "                spirv.Store \"Workgroup\" %swph_" << pfx << ", %wih_" << pfx << " : i32\n"
        << "                spirv.Branch ^sw512d_" << pfx << "\n"
        << "              ^sw512d_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    const char* roff5[4] = {"%c0", "%c1", "%widx2_off", "%widx3_off"};
    for (int w = 0; w < 4; ++w) {
      out << "              %wr5_" << w << "_" << pfx << " = spirv.IAdd %bnk_" << pfx << ", "
          << roff5[w] << " : i32\n"
          << "              %wpl5_" << w << "_" << pfx << " = spirv.AccessChain %sh_wlo[%wr5_" << w
          << "_" << pfx << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "              %wph5_" << w << "_" << pfx << " = spirv.AccessChain %sh_whi[%wr5_" << w
          << "_" << pfx << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "              %wil5_" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wpl5_" << w
          << "_" << pfx << " : i32\n"
          << "              %wih5_" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wph5_" << w
          << "_" << pfx << " : i32\n";
    }
    emit_i64_op(pfx + "5_01", "%wil5_0_" + pfx, "%wih5_0_" + pfx, "%wil5_1_" + pfx,
                "%wih5_1_" + pfx, "%w5_01l_" + pfx, "%w5_01h_" + pfx);
    emit_i64_op(pfx + "5_02", "%w5_01l_" + pfx, "%w5_01h_" + pfx, "%wil5_2_" + pfx,
                "%wih5_2_" + pfx, "%w5_02l_" + pfx, "%w5_02h_" + pfx);
    emit_i64_op(pfx + "5_03", "%w5_02l_" + pfx, "%w5_02h_" + pfx, "%wil5_3_" + pfx,
                "%wih5_3_" + pfx, "%w5_03l_" + pfx, "%w5_03h_" + pfx);
    out << "              %ctotl_" << pfx << " = spirv.Select %is_sg64, %w5_01l_" << pfx
        << ", %w5_03l_" << pfx << " : i1, i32\n"
        << "              %ctoth_" << pfx << " = spirv.Select %is_sg64, %w5_01h_" << pfx
        << ", %w5_03h_" << pfx << " : i1, i32\n"
        << "              %pf5_23l_" << pfx << " = spirv.Select %sg_eq2, %w5_01l_" << pfx
        << ", %w5_02l_" << pfx << " : i1, i32\n"
        << "              %pf5_23h_" << pfx << " = spirv.Select %sg_eq2, %w5_01h_" << pfx
        << ", %w5_02h_" << pfx << " : i1, i32\n"
        << "              %wprfl_" << pfx << " = spirv.Select %sg_eq1, %wil5_0_" << pfx
        << ", %pf5_23l_" << pfx << " : i1, i32\n"
        << "              %wprfh_" << pfx << " = spirv.Select %sg_eq1, %wih5_0_" << pfx
        << ", %pf5_23h_" << pfx << " : i1, i32\n";
    emit_i64_op(pfx + "5_psg", "%wprfl_" + pfx, "%wprfh_" + pfx, "%wpl_" + pfx, "%wph_" + pfx,
                "%psgml_" + pfx, "%psgmh_" + pfx);
    out << "              %psgnl_" << pfx << " = spirv.Select %sg_eq0, %wpl_" << pfx << ", %psgml_"
        << pfx << " : i1, i32\n"
        << "              %psgnh_" << pfx << " = spirv.Select %sg_eq0, %wph_" << pfx << ", %psgmh_"
        << pfx << " : i1, i32\n"
        << "              %psgl_" << pfx << " = spirv.Select %lane_gt0, %psgnl_" << pfx
        << ", %wprfl_" << pfx << " : i1, i32\n"
        << "              %psgh_" << pfx << " = spirv.Select %lane_gt0, %psgnh_" << pfx
        << ", %wprfh_" << pfx << " : i1, i32\n"
        << "              %carl_" << pfx << " = spirv.Load \"Function\" %v_cl : i32\n"
        << "              %carh_" << pfx << " = spirv.Load \"Function\" %v_chh : i32\n";
    emit_i64_op(pfx + "5_cp", "%carl_" + pfx, "%carh_" + pfx, "%psgl_" + pfx, "%psgh_" + pfx,
                "%cpsgl_" + pfx, "%cpsgh_" + pfx);
    out << "              %tpgtl_" << pfx << " = spirv.Select %tid_gt0, %cpsgl_" << pfx
        << ", %carl_" << pfx << " : i1, i32\n"
        << "              %tpgth_" << pfx << " = spirv.Select %tid_gt0, %cpsgh_" << pfx
        << ", %carh_" << pfx << " : i1, i32\n"
        << "              %tpc0l_" << pfx << " = spirv.Select %tid_gt0, %psgl_" << pfx
        << ", %id64l_" << pfx << " : i1, i32\n"
        << "              %tpc0h_" << pfx << " = spirv.Select %tid_gt0, %psgh_" << pfx
        << ", %c0 : i1, i32\n"
        << "              %tprfl_" << pfx << " = spirv.Select %ch0_" << pfx << ", %tpc0l_" << pfx
        << ", %tpgtl_" << pfx << " : i1, i32\n"
        << "              %tprfh_" << pfx << " = spirv.Select %ch0_" << pfx << ", %tpc0h_" << pfx
        << ", %tpgth_" << pfx << " : i1, i32\n";
    const std::string sl_arr[4] = {"%el0_" + pfx, "%sl1_" + pfx, "%sl2_" + pfx, "%sl3_" + pfx};
    const std::string sh_arr[4] = {"%eh0_" + pfx, "%sh1_" + pfx, "%sh2_" + pfx, "%sh3_" + pfx};
    for (int k = 0; k < 4; ++k) {
      emit_i64_op(pfx + "_ap" + std::to_string(k), "%tprfl_" + pfx, "%tprfh_" + pfx, sl_arr[k],
                  sh_arr[k], "%incl_" + std::to_string(k) + "_" + pfx,
                  "%inch_" + std::to_string(k) + "_" + pfx);
    }
    const std::string exl_arr[4] = {"%tprfl_" + pfx, "%incl_0_" + pfx, "%incl_1_" + pfx,
                                    "%incl_2_" + pfx};
    const std::string exh_arr[4] = {"%tprfh_" + pfx, "%inch_0_" + pfx, "%inch_1_" + pfx,
                                    "%inch_2_" + pfx};
    for (int k = 0; k < 4; ++k) {
      out << "              %ol_" << k << "_" << pfx << " = spirv.Select %is_excl, " << exl_arr[k]
          << ", %incl_" << k << "_" << pfx << " : i1, i32\n"
          << "              %oh_" << k << "_" << pfx << " = spirv.Select %is_excl, " << exh_arr[k]
          << ", %inch_" << k << "_" << pfx << " : i1, i32\n";
    }
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fst_" << pfx << ", ^fstv_" << pfx << ", ^fsts_"
        << pfx << "\n"
        << "              ^fstv_" << pfx << ":\n"
        << "                %del_" << pfx << " = spirv.IAdd %w_dbase, %g0_" << pfx << " : i32\n"
        << "                %dvia_" << pfx << " = spirv.ShiftRightLogical %del_" << pfx
        << ", %c1 : i32, i32\n"
        << "                %dvib_" << pfx << " = spirv.IAdd %dvia_" << pfx << ", %c1 : i32\n"
        << "                %dv4a_" << pfx << " = spirv.CompositeConstruct %ol_0_" << pfx
        << ", %oh_0_" << pfx << ", %ol_1_" << pfx << ", %oh_1_" << pfx
        << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %dv4b_" << pfx << " = spirv.CompositeConstruct %ol_2_" << pfx
        << ", %oh_2_" << pfx << ", %ol_3_" << pfx << ", %oh_3_" << pfx
        << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %dvpa_" << pfx << " = spirv.AccessChain %b0_v4i[%c0, %dvia_" << pfx
        << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %dvpb_" << pfx << " = spirv.AccessChain %b0_v4i[%c0, %dvib_" << pfx
        << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %dvpa_" << pfx << ", %dv4a_" << pfx
        << " : vector<4xi32>\n"
        << "                spirv.Store \"StorageBuffer\" %dvpb_" << pfx << ", %dv4b_" << pfx
        << " : vector<4xi32>\n"
        << "                spirv.Branch ^fstd_" << pfx << "\n"
        << "              ^fsts_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_ss" + std::to_string(k);
      out << "                %gi_" << kt << " = spirv.IAdd %g0_" << pfx << ", %c" << k << " : i32\n"
          << "                %ok_" << kt << " = spirv.ULessThan %gi_" << kt << ", %N : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << kt << ", ^g_" << kt << ", ^d_" << kt
          << "\n"
          << "                ^g_" << kt << ":\n"
          << "                  %dp_" << kt << " = spirv.IAdd %w_dbase, %gi_" << kt << " : i32\n"
          << "                  %sv2_" << kt << " = spirv.CompositeConstruct %ol_" << k << "_" << pfx
          << ", %oh_" << k << "_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
          << "                  %ap_" << kt << " = spirv.AccessChain %b0_v2i[%c0, %dp_" << kt
          << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %ap_" << kt << ", %sv2_" << kt
          << " : vector<2xi32>\n"
          << "                  spirv.Branch ^d_" << kt << "\n"
          << "                ^d_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^fstd_" << pfx << "\n"
        << "              ^fstd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    emit_i64_op(pfx + "5_nc", "%carl_" + pfx, "%carh_" + pfx, "%ctotl_" + pfx, "%ctoth_" + pfx,
                "%ncarl_" + pfx, "%ncarh_" + pfx);
    out << "              spirv.Store \"Function\" %v_cl, %ncarl_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_chh, %ncarh_" << pfx << " : i32\n"
        << "              spirv.Branch ^chc_" << pfx << "\n"
        << "            ^chc_" << pfx << ":\n"
        << "              %itn_" << pfx << " = spirv.IAdd %it_" << pfx << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %itn_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_ch, %chend_" << pfx << " : i32\n"
        << "              spirv.Branch ^chh_" << pfx << "\n"
        << "            ^che_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^sd_" << pfx << "\n"
        << "          ^sd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Top-level dispatch: Path A (bit7==1, 1 WG per row, inner==1) vs Path B (bit7==0, outer)
  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %inner1_fast, ^path_lds, ^path_outer\n"
      << "    ^path_lds:\n"
      << "      %w_ok0 = spirv.ULessThan %wid, %total_rows : i32\n"
      << "      %w_ok = spirv.LogicalAnd %w_ok0, %n_gt0 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %w_ok, ^w_go, ^w_end\n"
      << "      ^w_go:\n"
      << "        %w_sbase = spirv.IMul %wid, %src_os : i32\n"
      << "        %w_dbase = spirv.IMul %wid, %dst_os : i32\n"
      << "        %w_sm3 = spirv.BitwiseAnd %w_sbase, %c3 : i32\n"
      << "        %w_dm3 = spirv.BitwiseAnd %w_dbase, %c3 : i32\n"
      << "        %w_sal4 = spirv.IEqual %w_sm3, %c0 : i32\n"
      << "        %w_dal4 = spirv.IEqual %w_dm3, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_flt, ^lds_flt, ^lds_int\n"
      << "        ^lds_flt:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_lce, ^lds_lce, ^lds_am\n"
      << "          ^lds_lce:\n";
  emit_lds_scan_float("lce", 2);
  out << "            spirv.Branch ^lds_fd\n"
      << "          ^lds_am:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_mul, ^lds_mul, ^lds_add\n"
      << "            ^lds_add:\n";
  emit_lds_scan_float("add", 0);
  out << "              spirv.Branch ^lds_amd\n"
      << "            ^lds_mul:\n";
  emit_lds_scan_float("mul", 1);
  out << "              spirv.Branch ^lds_amd\n"
      << "            ^lds_amd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^lds_fd\n"
      << "          ^lds_fd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^lds_td\n"
      << "        ^lds_int:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %use_i64_acc, ^lds_i64, ^lds_i32\n"
      << "          ^lds_i64:\n";
  emit_lds_scan_i64("i64");
  out << "            spirv.Branch ^lds_id\n"
      << "          ^lds_i32:\n";
  emit_lds_scan_i32("i32");
  out << "            spirv.Branch ^lds_id\n"
      << "          ^lds_id:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^lds_td\n"
      << "        ^lds_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^w_end\n"
      << "      ^w_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // ---- Path B (bit7 == 0): Hoisted-dtype coalesced outer-dim scan ----
      << "    ^path_outer:\n"
      << "      %g_ok0 = spirv.ULessThan %gidx, %total_rows : i32\n"
      << "      %g_ok = spirv.LogicalAnd %g_ok0, %n_gt0 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %g_ok, ^o_go, ^o_end\n"
      << "      ^o_go:\n"
      << "        %o_in = spirv.UMod %gidx, %in_s : i32\n"
      << "        %o_out = spirv.UDiv %gidx, %in_s : i32\n"
      << "        %o_so0 = spirv.IMul %o_out, %src_os : i32\n"
      << "        %o_sb = spirv.IAdd %o_so0, %o_in : i32\n"
      << "        %o_do0 = spirv.IMul %o_out, %dst_os : i32\n"
      << "        %o_db = spirv.IAdd %o_do0, %o_in : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_flt, ^o_flt, ^o_int\n"
      << "        ^o_flt:\n"
      << "          %oid_am = spirv.Select %is_mul, %one_f, %z_f : i1, f32\n"
      << "          %oid_f = spirv.Select %is_lce, %neg_inf, %oid_am : i1, f32\n"
      << "          spirv.Store \"Function\" %v_cf, %oid_f : f32\n"
      << "          spirv.Store \"Function\" %v_j, %c0 : i32\n";
  auto emit_outer_flt = [&](const std::string& dt_tag, int dt_m) {
    out << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^oh_" << dt_tag << "\n"
        << "          ^oh_" << dt_tag << ":\n"
        << "            %oj_" << dt_tag << " = spirv.Load \"Function\" %v_j : i32\n"
        << "            %olt_" << dt_tag << " = spirv.ULessThan %oj_" << dt_tag << ", %N : i32\n"
        << "            spirv.BranchConditional %olt_" << dt_tag << ", ^ob_" << dt_tag << ", ^oe_"
        << dt_tag << "\n"
        << "          ^ob_" << dt_tag << ":\n"
        << "            %oji_" << dt_tag << " = spirv.IMul %oj_" << dt_tag << ", %in_s : i32\n"
        << "            %osp_" << dt_tag << " = spirv.IAdd %o_sb, %oji_" << dt_tag << " : i32\n"
        << "            %odp_" << dt_tag << " = spirv.IAdd %o_db, %oji_" << dt_tag << " : i32\n";
    b209::emit_load_f32(out, "of_" + dt_tag, dt_m, "%b1_f32", "%b1_i16", "%osp_" + dt_tag,
                        "%ox_" + dt_tag);
    out << "            %oa_" << dt_tag << " = spirv.Load \"Function\" %v_cf : f32\n"
        << "            %ofst_" << dt_tag << " = spirv.IEqual %oj_" << dt_tag << ", %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_lce, ^olce_" << dt_tag << ", ^oam_" << dt_tag
        << "\n"
        << "            ^olce_" << dt_tag << ":\n";
    b209::emit_logaddexp(out, "ol_" + dt_tag, "%oa_" + dt_tag, "%ox_" + dt_tag, "%olc_" + dt_tag);
    out << "              %oln_" << dt_tag << " = spirv.Select %ofst_" << dt_tag << ", %ox_"
        << dt_tag << ", %olc_" << dt_tag << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_f1, %oln_" << dt_tag << " : f32\n"
        << "              spirv.Branch ^oopd_" << dt_tag << "\n"
        << "            ^oam_" << dt_tag << ":\n"
        << "              %oad_" << dt_tag << " = spirv.FAdd %oa_" << dt_tag << ", %ox_" << dt_tag
        << " : f32\n"
        << "              %oml_" << dt_tag << " = spirv.FMul %oa_" << dt_tag << ", %ox_" << dt_tag
        << " : f32\n"
        << "              %oamv_" << dt_tag << " = spirv.Select %is_mul, %oml_" << dt_tag
        << ", %oad_" << dt_tag << " : i1, f32\n"
        << "              %oamn_" << dt_tag << " = spirv.Select %ofst_" << dt_tag << ", %ox_"
        << dt_tag << ", %oamv_" << dt_tag << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_f1, %oamn_" << dt_tag << " : f32\n"
        << "              spirv.Branch ^oopd_" << dt_tag << "\n"
        << "            ^oopd_" << dt_tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %onf_" << dt_tag << " = spirv.Load \"Function\" %v_f1 : f32\n"
        << "            %owf_" << dt_tag << " = spirv.Select %is_excl, %oa_" << dt_tag << ", %onf_"
        << dt_tag << " : i1, f32\n"
        << "            spirv.Store \"Function\" %v_cf, %onf_" << dt_tag << " : f32\n";
    b209::emit_store_f32(out, "os_" + dt_tag, dt_m, "%b0_f32", "%b0_i16", "%odp_" + dt_tag,
                         "%owf_" + dt_tag);
    out << "            spirv.Branch ^oc_" << dt_tag << "\n"
        << "          ^oc_" << dt_tag << ":\n"
        << "            %ojn_" << dt_tag << " = spirv.IAdd %oj_" << dt_tag << ", %c1 : i32\n"
        << "            spirv.Store \"Function\" %v_j, %ojn_" << dt_tag << " : i32\n"
        << "            spirv.Branch ^oh_" << dt_tag << "\n"
        << "          ^oe_" << dt_tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^of_f32, ^of_16\n"
      << "          ^of_f32:\n";
  emit_outer_flt("f32", 0);
  out << "            spirv.Branch ^of_d\n"
      << "          ^of_16:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^of_bf16, ^of_f16\n"
      << "            ^of_bf16:\n";
  emit_outer_flt("bf16", 1);
  out << "              spirv.Branch ^of_16d\n"
      << "            ^of_f16:\n";
  emit_outer_flt("f16", 2);
  out << "              spirv.Branch ^of_16d\n"
      << "            ^of_16d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^of_d\n"
      << "          ^of_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^o_td\n"
      << "        ^o_int:\n"
      << "          %oid_i = spirv.Select %is_mul, %c1, %c0 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_cl, %oid_i : i32\n"
      << "          spirv.Store \"Function\" %v_chh, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %use_i64_acc, ^oi_64, ^oi_32\n"
      << "          ^oi_32:\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^oi32_h\n"
      << "            ^oi32_h:\n"
      << "              %oi32_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %oi32_lt = spirv.ULessThan %oi32_j, %N : i32\n"
      << "              spirv.BranchConditional %oi32_lt, ^oi32_b, ^oi32_e\n"
      << "            ^oi32_b:\n"
      << "              %oi32_ji = spirv.IMul %oi32_j, %in_s : i32\n"
      << "              %oi32_sp = spirv.IAdd %o_sb, %oi32_ji : i32\n"
      << "              %oi32_dp = spirv.IAdd %o_db, %oi32_ji : i32\n"
      << "              %oi32_ap = spirv.AccessChain %b1_i32[%c0, %oi32_sp] : " << b209::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %oi32_x = spirv.Load \"StorageBuffer\" %oi32_ap : i32\n"
      << "              %oi32_o = spirv.Load \"Function\" %v_cl : i32\n"
      << "              %oi32_ad = spirv.IAdd %oi32_o, %oi32_x : i32\n"
      << "              %oi32_ml = spirv.IMul %oi32_o, %oi32_x : i32\n"
      << "              %oi32_n = spirv.Select %is_mul, %oi32_ml, %oi32_ad : i1, i32\n"
      << "              %oi32_w = spirv.Select %is_excl, %oi32_o, %oi32_n : i1, i32\n"
      << "              spirv.Store \"Function\" %v_cl, %oi32_n : i32\n"
      << "              %oi32_dap = spirv.AccessChain %b0_i32[%c0, %oi32_dp] : " << b209::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %oi32_dap, %oi32_w : i32\n"
      << "              spirv.Branch ^oi32_c\n"
      << "            ^oi32_c:\n"
      << "              %oi32_jn = spirv.IAdd %oi32_j, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %oi32_jn : i32\n"
      << "              spirv.Branch ^oi32_h\n"
      << "            ^oi32_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^oi_d\n"
      << "          ^oi_64:\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^oi64_h\n"
      << "            ^oi64_h:\n"
      << "              %oi64_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %oi64_lt = spirv.ULessThan %oi64_j, %N : i32\n"
      << "              spirv.BranchConditional %oi64_lt, ^oi64_b, ^oi64_e\n"
      << "            ^oi64_b:\n"
      << "              %oi64_ji = spirv.IMul %oi64_j, %in_s : i32\n"
      << "              %oi64_sp = spirv.IAdd %o_sb, %oi64_ji : i32\n"
      << "              %oi64_dp = spirv.IAdd %o_db, %oi64_ji : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_i32, ^oi64_l32, ^oi64_l64\n"
      << "              ^oi64_l32:\n"
      << "                %oi64_p32 = spirv.AccessChain %b1_i32[%c0, %oi64_sp] : " << b209::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %oi64_x32 = spirv.Load \"StorageBuffer\" %oi64_p32 : i32\n"
      << "                %oi64_h32 = spirv.ShiftRightArithmetic %oi64_x32, %c31 : i32, i32\n"
      << "                spirv.Store \"Function\" %v_l0, %oi64_x32 : i32\n"
      << "                spirv.Store \"Function\" %v_h0, %oi64_h32 : i32\n"
      << "                spirv.Branch ^oi64_ld\n"
      << "              ^oi64_l64:\n"
      << "                %oi64_p64 = spirv.AccessChain %b1_v2i[%c0, %oi64_sp] : " << b209::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %oi64_v64 = spirv.Load \"StorageBuffer\" %oi64_p64 : vector<2xi32>\n"
      << "                %oi64_xl = spirv.CompositeExtract %oi64_v64[0 : i32] : vector<2xi32>\n"
      << "                %oi64_xh = spirv.CompositeExtract %oi64_v64[1 : i32] : vector<2xi32>\n"
      << "                spirv.Store \"Function\" %v_l0, %oi64_xl : i32\n"
      << "                spirv.Store \"Function\" %v_h0, %oi64_xh : i32\n"
      << "                spirv.Branch ^oi64_ld\n"
      << "              ^oi64_ld:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %oi64_vl = spirv.Load \"Function\" %v_l0 : i32\n"
      << "              %oi64_vh = spirv.Load \"Function\" %v_h0 : i32\n"
      << "              %oi64_ol = spirv.Load \"Function\" %v_cl : i32\n"
      << "              %oi64_oh = spirv.Load \"Function\" %v_chh : i32\n";
  emit_i64_op("oi64", "%oi64_ol", "%oi64_oh", "%oi64_vl", "%oi64_vh", "%oi64_nl", "%oi64_nh");
  out << "              %oi64_wl = spirv.Select %is_excl, %oi64_ol, %oi64_nl : i1, i32\n"
      << "              %oi64_wh = spirv.Select %is_excl, %oi64_oh, %oi64_nh : i1, i32\n"
      << "              spirv.Store \"Function\" %v_cl, %oi64_nl : i32\n"
      << "              spirv.Store \"Function\" %v_chh, %oi64_nh : i32\n"
      << "              %oi64_wv = spirv.CompositeConstruct %oi64_wl, %oi64_wh : (i32, i32) -> vector<2xi32>\n"
      << "              %oi64_dp2 = spirv.AccessChain %b0_v2i[%c0, %oi64_dp] : " << b209::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %oi64_dp2, %oi64_wv : vector<2xi32>\n"
      << "              spirv.Branch ^oi64_c\n"
      << "            ^oi64_c:\n"
      << "              %oi64_jn = spirv.IAdd %oi64_j, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %oi64_jn : i32\n"
      << "              spirv.Branch ^oi64_h\n"
      << "            ^oi64_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^oi_d\n"
      << "          ^oi_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^o_td\n"
      << "        ^o_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^o_end\n"
      << "      ^o_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^all_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@__builtin_var_SubgroupSize__, @shWLo, @shWHi, "
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_i32, @arg0_v2i, @arg0_v4i, "
      << "@arg1_f32, @arg1_v4f, @arg1_i16, @arg1_i32, @arg1_v2i, @arg1_v4i, "
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel 2: metaflux_general_cummax_lds
//   9 params = 3 SSBO + 6 PushConstant = 24 B, 96 B double-banked LDS, LocalSize = 128
//   arg0 (W): dst_vals, arg1 (W): dst_indices (i64 v2i/v4i), arg2 (R): src
//   arg3..8 (PC): total_rows, flags, N, inner, src_outer_stride, dst_outer_stride
// =============================================================================
std::string build_b209_cummax_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shWLo : " << b209::kWg8 << "\n"
      << "  spirv.GlobalVariable @shWHi : " << b209::kWg8 << "\n"
      << "  spirv.GlobalVariable @shWIdx : " << b209::kWg8 << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b209::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b209::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b209::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b209::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b209::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b209::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << b209::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) : " << b209::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) : " << b209::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) : " << b209::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) : " << b209::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) : " << b209::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) : " << b209::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) : " << b209::kSbV4I32 << "\n";
  for (std::size_t i = 3U; i < 9U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b209::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_ch = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_it = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_cl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_chh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ci = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_f0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_f1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_e0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_e1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_e2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_e3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_il0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_il1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_il2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_il3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ix0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ix1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ix2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ix3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_l0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_h0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sg_sz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is_sg64 = spirv.IEqual %sg_sz, %c64 : i32\n"
      << "    %sg_last = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_last : i32\n"
      << "    %sg_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %sg_raw = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
      << "    %sg_id = spirv.GroupNonUniformShuffle <Subgroup> %sg_raw, %c0 : i32, i32\n"
      << "    %lane_gt0 = spirv.UGreaterThan %lane, %c0 : i32\n"
      << "    %lane_m1_raw = spirv.ISub %lane, %c1 : i32\n"
      << "    %lane_m1 = spirv.Select %lane_gt0, %lane_m1_raw, %c0 : i1, i32\n"
      << "    %is_sg_last = spirv.IEqual %lane, %sg_last : i32\n"
      << "    %sg_eq0 = spirv.IEqual %sg_id, %c0 : i32\n"
      << "    %sg_eq1 = spirv.IEqual %sg_id, %c1 : i32\n"
      << "    %sg_eq2 = spirv.IEqual %sg_id, %c2 : i32\n"
      << "    %widx2_off = spirv.Select %is_sg64, %c0, %c2 : i1, i32\n"
      << "    %widx3_off = spirv.Select %is_sg64, %c0, %c3 : i1, i32\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %sh_wlo = spirv.mlir.addressof @shWLo : " << b209::kWg8 << "\n"
      << "    %sh_whi = spirv.mlir.addressof @shWHi : " << b209::kWg8 << "\n"
      << "    %sh_widx = spirv.mlir.addressof @shWIdx : " << b209::kWg8 << "\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b209::kSbF32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b209::kSbV4F32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b209::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b209::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b209::kSbV2I32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b209::kSbV4I32 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b209::kSbV2I32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b209::kSbV4I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b209::kSbF32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b209::kSbV4F32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b209::kSbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << b209::kSbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b209::kSbV2I32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b209::kSbV4I32 << "\n";
  const char* const sn[6] = {"total_rows", "flags", "N", "inner", "src_os_in", "dst_os_in"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (3U + si) << " : " << b209::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b209::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "    %mn_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %mn_b = spirv.BitwiseAnd %mn_sh, %c1 : i32\n"
      << "    %is_min = spirv.INotEqual %mn_b, %c0 : i32\n"
      << "    %f1_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %f1_b = spirv.BitwiseAnd %f1_sh, %c1 : i32\n"
      << "    %inner1_fast = spirv.INotEqual %f1_b, %c0 : i32\n"
      << "    %is_flt = spirv.ULessThan %dt, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_i64 = spirv.IEqual %dt, %c4 : i32\n"
      << "    %in_z = spirv.IEqual %inner, %c0 : i32\n"
      << "    %in_s = spirv.Select %in_z, %c1, %inner : i1, i32\n"
      << "    %os_def = spirv.IMul %N, %in_s : i32\n"
      << "    %sos_nz = spirv.INotEqual %src_os_in, %c0 : i32\n"
      << "    %dos_nz = spirv.INotEqual %dst_os_in, %c0 : i32\n"
      << "    %src_os = spirv.Select %sos_nz, %src_os_in, %os_def : i1, i32\n"
      << "    %dst_os = spirv.Select %dos_nz, %dst_os_in, %os_def : i1, i32\n"
      << "    %n_gt0 = spirv.UGreaterThan %N, %c0 : i32\n";

  auto emit_rt_load_f = [&](const std::string& tag, const std::string& idx_ssa,
                            const std::string& out_f) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^rlf32_" << tag << ", ^rlf16_" << tag
        << "\n"
        << "            ^rlf32_" << tag << ":\n";
    b209::emit_load_f32(out, tag + "0", 0, "%b2_f32", "%b2_i16", idx_ssa, "%v0_" + tag);
    out << "              spirv.Store \"Function\" %v_f0, %v0_" << tag << " : f32\n"
        << "              spirv.Branch ^rlfd_" << tag << "\n"
        << "            ^rlf16_" << tag << ":\n"
        << "              %p16_" << tag << " = spirv.AccessChain %b2_i16[%c0, " << idx_ssa
        << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %r16_" << tag << " = spirv.Load \"StorageBuffer\" %p16_" << tag
        << " : i16\n"
        << "              %u32_" << tag << " = spirv.UConvert %r16_" << tag << " : i16 to i32\n"
        << "              %bsh_" << tag << " = spirv.ShiftLeftLogical %u32_" << tag
        << ", %c16 : i32, i32\n"
        << "              %bfv_" << tag << " = spirv.Bitcast %bsh_" << tag << " : i32 to f32\n"
        << "              %h16_" << tag << " = spirv.Bitcast %r16_" << tag << " : i16 to f16\n"
        << "              %f16v_" << tag << " = spirv.FConvert %h16_" << tag << " : f16 to f32\n"
        << "              %v16_" << tag << " = spirv.Select %dt_bf, %bfv_" << tag << ", %f16v_"
        << tag << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_f0, %v16_" << tag << " : f32\n"
        << "              spirv.Branch ^rlfd_" << tag << "\n"
        << "            ^rlfd_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_f << " = spirv.Load \"Function\" %v_f0 : f32\n";
  };
  auto emit_rt_store_f = [&](const std::string& tag, const std::string& idx_ssa,
                             const std::string& val_f) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^rsf32_" << tag << ", ^rsf16_" << tag
        << "\n"
        << "            ^rsf32_" << tag << ":\n";
    b209::emit_store_f32(out, tag + "0", 0, "%b0_f32", "%b0_i16", idx_ssa, val_f);
    out << "              spirv.Branch ^rsfd_" << tag << "\n"
        << "            ^rsf16_" << tag << ":\n";
    b209::emit_f32_to_i16(out, tag + "b", 1, val_f, "%bf16_" + tag);
    b209::emit_f32_to_i16(out, tag + "h", 2, val_f, "%f16_" + tag);
    out << "              %o16_" << tag << " = spirv.Select %dt_bf, %bf16_" << tag << ", %f16_"
        << tag << " : i1, i16\n"
        << "              %dp16_" << tag << " = spirv.AccessChain %b0_i16[%c0, " << idx_ssa
        << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %dp16_" << tag << ", %o16_" << tag
        << " : i16\n"
        << "              spirv.Branch ^rsfd_" << tag << "\n"
        << "            ^rsfd_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_wave_cm = [&](const std::string& pfx, int vk, const std::string& in_l,
                          const std::string& in_h, const std::string& in_i,
                          const std::string& out_il, const std::string& out_ih,
                          const std::string& out_ii, const std::string& out_pl,
                          const std::string& out_ph, const std::string& out_pi) {
    const char* ty = (vk == 0) ? "f32" : "i32";
    const char* zval = (vk == 0) ? "%z_f" : "%c0";
    std::string cl = in_l, ch = in_h, ci = in_i;
    const int steps[5] = {1, 2, 4, 8, 16};
    for (int st : steps) {
      const std::string sp = pfx + "_s" + std::to_string(st);
      out << "            %d_" << sp << " = spirv.Constant " << st << " : i32\n"
          << "            %sb_" << sp << " = spirv.ISub %lane, %d_" << sp << " : i32\n"
          << "            %ok_" << sp << " = spirv.UGreaterThanEqual %lane, %d_" << sp << " : i32\n"
          << "            %sl_" << sp << " = spirv.Select %ok_" << sp << ", %sb_" << sp
          << ", %c0 : i1, i32\n"
          << "            %pvl_" << sp << " = spirv.GroupNonUniformShuffle <Subgroup> " << cl
          << ", %sl_" << sp << " : " << ty << ", i32\n";
      if (vk == 2) {
        out << "            %pvh_" << sp << " = spirv.GroupNonUniformShuffle <Subgroup> " << ch
            << ", %sl_" << sp << " : i32, i32\n";
      }
      out << "            %pvi_" << sp << " = spirv.GroupNonUniformShuffle <Subgroup> " << ci
          << ", %sl_" << sp << " : i32, i32\n";
      b209::emit_cummax_combine(out, sp, vk, "%pvl_" + sp, vk == 2 ? "%pvh_" + sp : "",
                                "%pvi_" + sp, cl, ch, ci, "%cbl_" + sp,
                                vk == 2 ? "%cbh_" + sp : "", "%cbi_" + sp);
      out << "            %nxl_" << sp << " = spirv.Select %ok_" << sp << ", %cbl_" << sp << ", "
          << cl << " : i1, " << ty << "\n";
      if (vk == 2) {
        out << "            %nxh_" << sp << " = spirv.Select %ok_" << sp << ", %cbh_" << sp << ", "
            << ch << " : i1, i32\n";
        ch = "%nxh_" + sp;
      }
      out << "            %nxi_" << sp << " = spirv.Select %ok_" << sp << ", %cbi_" << sp << ", "
          << ci << " : i1, i32\n";
      cl = "%nxl_" + sp;
      ci = "%nxi_" + sp;
    }
    out << "            spirv.Store \"Function\" " << (vk == 0 ? "%v_wf" : "%v_wl") << ", " << cl
        << " : " << ty << "\n";
    if (vk == 2) {
      out << "            spirv.Store \"Function\" %v_wh, " << ch << " : i32\n";
    }
    out << "            spirv.Store \"Function\" %v_wi, " << ci << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_sg64, ^w64_" << pfx << ", ^w64d_" << pfx
        << "\n"
        << "            ^w64_" << pfx << ":\n"
        << "              %sb64_" << pfx << " = spirv.ISub %lane, %c32 : i32\n"
        << "              %ok64_" << pfx << " = spirv.UGreaterThanEqual %lane, %c32 : i32\n"
        << "              %sl64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %sb64_" << pfx
        << ", %c0 : i1, i32\n"
        << "              %pvl64_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << cl
        << ", %sl64_" << pfx << " : " << ty << ", i32\n";
    if (vk == 2) {
      out << "              %pvh64_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << ch
          << ", %sl64_" << pfx << " : i32, i32\n";
    }
    out << "              %pvi64_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << ci
        << ", %sl64_" << pfx << " : i32, i32\n";
    b209::emit_cummax_combine(out, pfx + "_64", vk, "%pvl64_" + pfx, vk == 2 ? "%pvh64_" + pfx : "",
                              "%pvi64_" + pfx, cl, ch, ci, "%cbl64_" + pfx,
                              vk == 2 ? "%cbh64_" + pfx : "", "%cbi64_" + pfx);
    out << "              %nxl64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %cbl64_" << pfx
        << ", " << cl << " : i1, " << ty << "\n"
        << "              spirv.Store \"Function\" " << (vk == 0 ? "%v_wf" : "%v_wl") << ", %nxl64_"
        << pfx << " : " << ty << "\n";
    if (vk == 2) {
      out << "              %nxh64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %cbh64_" << pfx
          << ", " << ch << " : i1, i32\n"
          << "              spirv.Store \"Function\" %v_wh, %nxh64_" << pfx << " : i32\n";
    }
    out << "              %nxi64_" << pfx << " = spirv.Select %ok64_" << pfx << ", %cbi64_" << pfx
        << ", " << ci << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_wi, %nxi64_" << pfx << " : i32\n"
        << "              spirv.Branch ^w64d_" << pfx << "\n"
        << "            ^w64d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_il << " = spirv.Load \"Function\" "
        << (vk == 0 ? "%v_wf" : "%v_wl") << " : " << ty << "\n";
    if (vk == 2) {
      out << "            " << out_ih << " = spirv.Load \"Function\" %v_wh : i32\n";
    }
    out << "            " << out_ii << " = spirv.Load \"Function\" %v_wi : i32\n"
        << "            %pl0_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << out_il
        << ", %lane_m1 : " << ty << ", i32\n"
        << "            " << out_pl << " = spirv.Select %lane_gt0, %pl0_" << pfx << ", " << zval
        << " : i1, " << ty << "\n";
    if (vk == 2) {
      out << "            %ph0_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << out_ih
          << ", %lane_m1 : i32, i32\n"
          << "            " << out_ph << " = spirv.Select %lane_gt0, %ph0_" << pfx
          << ", %c0 : i1, i32\n";
    }
    out << "            %pi0_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << out_ii
        << ", %lane_m1 : i32, i32\n"
        << "            " << out_pi << " = spirv.Select %lane_gt0, %pi0_" << pfx
        << ", %c_m1 : i1, i32\n";
  };

  // Emit complete 128-thread WG-parallel cummax/cummin for val_kind (0=flt, 1=i32, 2=i64)
  // Uses ONLY 1 barrier per 512-elem chunk (double-banked 96 B LDS) + 16B/8B direct vectors!
  auto emit_lds_cm = [&](const std::string& pfx, int vk) {
    const char* ty = (vk == 0) ? "f32" : "i32";
    const char* zval = (vk == 0) ? "%z_f" : "%c0";
    auto emit_ld_src = [&](const std::string& kt, const std::string& sp_ssa) {
      if (vk == 0) {
        emit_rt_load_f(kt, sp_ssa, "%lv_" + kt);
        out << "                spirv.Store \"Function\" %v_f1, %lv_" << kt << " : f32\n";
      } else if (vk == 1) {
        out << "                %ap_" << kt << " = spirv.AccessChain %b2_i32[%c0, " << sp_ssa
            << "] : " << b209::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "                %lv_" << kt << " = spirv.Load \"StorageBuffer\" %ap_" << kt
            << " : i32\n"
            << "                spirv.Store \"Function\" %v_l0, %lv_" << kt << " : i32\n";
      } else {
        out << "                %ap_" << kt << " = spirv.AccessChain %b2_v2i[%c0, " << sp_ssa
            << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                %lv_" << kt << " = spirv.Load \"StorageBuffer\" %ap_" << kt
            << " : vector<2xi32>\n"
            << "                %ll_" << kt << " = spirv.CompositeExtract %lv_" << kt
            << "[0 : i32] : vector<2xi32>\n"
            << "                %lh_" << kt << " = spirv.CompositeExtract %lv_" << kt
            << "[1 : i32] : vector<2xi32>\n"
            << "                spirv.Store \"Function\" %v_l0, %ll_" << kt << " : i32\n"
            << "                spirv.Store \"Function\" %v_h0, %lh_" << kt << " : i32\n";
      }
    };
    auto emit_st_dst = [&](const std::string& kt, const std::string& dp_ssa,
                           const std::string& vl, const std::string& vh, const std::string& vi) {
      if (vk == 0) {
        emit_rt_store_f(kt, dp_ssa, vl);
      } else if (vk == 1) {
        out << "                %da_" << kt << " = spirv.AccessChain %b0_i32[%c0, " << dp_ssa
            << "] : " << b209::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %da_" << kt << ", " << vl << " : i32\n";
      } else {
        out << "                %dv_" << kt << " = spirv.CompositeConstruct " << vl << ", " << vh
            << " : (i32, i32) -> vector<2xi32>\n"
            << "                %da_" << kt << " = spirv.AccessChain %b0_v2i[%c0, " << dp_ssa
            << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %da_" << kt << ", %dv_" << kt
            << " : vector<2xi32>\n";
      }
      out << "                %iv_" << kt << " = spirv.CompositeConstruct " << vi
          << ", %c0 : (i32, i32) -> vector<2xi32>\n"
          << "                %ia_" << kt << " = spirv.AccessChain %b1_v2i[%c0, " << dp_ssa
          << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %ia_" << kt << ", %iv_" << kt
          << " : vector<2xi32>\n";
    };

    out << "          %le128_" << pfx << " = spirv.ULessThanEqual %N, %c128 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %le128_" << pfx << ", ^s128_" << pfx << ", ^s512_"
        << pfx << "\n"
        // ---- Subpath A1: N <= 128 ----
        << "          ^s128_" << pfx << ":\n"
        << "            %ok_" << pfx << " = spirv.ULessThan %tid, %N : i32\n"
        << "            spirv.Store \"Function\" " << (vk == 0 ? "%v_f1" : "%v_l0") << ", " << zval
        << " : " << ty << "\n";
    if (vk == 2) {
      out << "            spirv.Store \"Function\" %v_h0, %c0 : i32\n";
    }
    out << "            spirv.Store \"Function\" %v_i0, %c_m1 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << pfx << ", ^ld128_" << pfx
        << ", ^ld128d_" << pfx << "\n"
        << "            ^ld128_" << pfx << ":\n"
        << "              %sp128_" << pfx << " = spirv.IAdd %w_sbase, %tid : i32\n";
    emit_ld_src(pfx + "128", "%sp128_" + pfx);
    out << "              spirv.Store \"Function\" %v_i0, %tid : i32\n"
        << "              spirv.Branch ^ld128d_" << pfx << "\n"
        << "            ^ld128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %vl128_" << pfx << " = spirv.Load \"Function\" "
        << (vk == 0 ? "%v_f1" : "%v_l0") << " : " << ty << "\n";
    if (vk == 2) {
      out << "            %vh128_" << pfx << " = spirv.Load \"Function\" %v_h0 : i32\n";
    }
    out << "            %vi128_" << pfx << " = spirv.Load \"Function\" %v_i0 : i32\n";
    emit_wave_cm(pfx + "128", vk, "%vl128_" + pfx, vk == 2 ? "%vh128_" + pfx : "",
                 "%vi128_" + pfx, "%wil128_" + pfx, vk == 2 ? "%wih128_" + pfx : "",
                 "%wii128_" + pfx, "%wpl128_" + pfx, vk == 2 ? "%wph128_" + pfx : "",
                 "%wpi128_" + pfx);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_sg_last, ^sw128_" << pfx << ", ^sw128d_"
        << pfx << "\n"
        << "            ^sw128_" << pfx << ":\n";
    if (vk == 0) {
      out << "              %wbl128_" << pfx << " = spirv.Bitcast %wil128_" << pfx
          << " : f32 to i32\n";
    }
    out << "              %swpl128_" << pfx << " = spirv.AccessChain %sh_wlo[%sg_id] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %swpl128_" << pfx << ", "
        << (vk == 0 ? "%wbl128_" + pfx : "%wil128_" + pfx) << " : i32\n";
    if (vk == 2) {
      out << "              %swph128_" << pfx << " = spirv.AccessChain %sh_whi[%sg_id] : "
          << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "              spirv.Store \"Workgroup\" %swph128_" << pfx << ", %wih128_" << pfx
          << " : i32\n";
    }
    out << "              %swpi128_" << pfx << " = spirv.AccessChain %sh_widx[%sg_id] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %swpi128_" << pfx << ", %wii128_" << pfx
        << " : i32\n"
        << "              spirv.Branch ^sw128d_" << pfx << "\n"
        << "            ^sw128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    const char* ridx128[3] = {"%c0", "%c1", "%widx2_off"};
    for (int w = 0; w < 3; ++w) {
      out << "            %wpl" << w << "_" << pfx << " = spirv.AccessChain %sh_wlo[" << ridx128[w]
          << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n";
      if (vk == 0) {
        out << "            %wrl" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wpl" << w
            << "_" << pfx << " : i32\n"
            << "            %wl" << w << "_" << pfx << " = spirv.Bitcast %wrl" << w << "_" << pfx
            << " : i32 to f32\n";
      } else {
        out << "            %wl" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wpl" << w << "_"
            << pfx << " : i32\n";
      }
      if (vk == 2) {
        out << "            %wph" << w << "_" << pfx << " = spirv.AccessChain %sh_whi[" << ridx128[w]
            << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
            << "            %wh" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wph" << w
            << "_" << pfx << " : i32\n";
      }
      out << "            %wpi" << w << "_" << pfx << " = spirv.AccessChain %sh_widx[" << ridx128[w]
          << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "            %wi" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wpi" << w << "_"
          << pfx << " : i32\n";
    }
    b209::emit_cummax_combine(out, pfx + "128_01", vk, "%wl0_" + pfx,
                              vk == 2 ? "%wh0_" + pfx : "", "%wi0_" + pfx, "%wl1_" + pfx,
                              vk == 2 ? "%wh1_" + pfx : "", "%wi1_" + pfx, "%w01l_" + pfx,
                              vk == 2 ? "%w01h_" + pfx : "", "%w01i_" + pfx);
    b209::emit_cummax_combine(out, pfx + "128_02", vk, "%w01l_" + pfx,
                              vk == 2 ? "%w01h_" + pfx : "", "%w01i_" + pfx, "%wl2_" + pfx,
                              vk == 2 ? "%wh2_" + pfx : "", "%wi2_" + pfx, "%w02l_" + pfx,
                              vk == 2 ? "%w02h_" + pfx : "", "%w02i_" + pfx);
    out << "            %pf23l_" << pfx << " = spirv.Select %sg_eq2, %w01l_" << pfx << ", %w02l_"
        << pfx << " : i1, " << ty << "\n"
        << "            %pf13l_" << pfx << " = spirv.Select %sg_eq1, %wl0_" << pfx << ", %pf23l_"
        << pfx << " : i1, " << ty << "\n"
        << "            %pf03l_" << pfx << " = spirv.Select %sg_eq0, " << zval << ", %pf13l_"
        << pfx << " : i1, " << ty << "\n";
    if (vk == 2) {
      out << "            %pf23h_" << pfx << " = spirv.Select %sg_eq2, %w01h_" << pfx << ", %w02h_"
          << pfx << " : i1, i32\n"
          << "            %pf13h_" << pfx << " = spirv.Select %sg_eq1, %wh0_" << pfx << ", %pf23h_"
          << pfx << " : i1, i32\n"
          << "            %pf03h_" << pfx << " = spirv.Select %sg_eq0, %c0, %pf13h_" << pfx
          << " : i1, i32\n";
    }
    out << "            %pf23i_" << pfx << " = spirv.Select %sg_eq2, %w01i_" << pfx << ", %w02i_"
        << pfx << " : i1, i32\n"
        << "            %pf13i_" << pfx << " = spirv.Select %sg_eq1, %wi0_" << pfx << ", %pf23i_"
        << pfx << " : i1, i32\n"
        << "            %pf03i_" << pfx << " = spirv.Select %sg_eq0, %c_m1, %pf13i_" << pfx
        << " : i1, i32\n";
    b209::emit_cummax_combine(out, pfx + "128_fn", vk, "%pf03l_" + pfx,
                              vk == 2 ? "%pf03h_" + pfx : "", "%pf03i_" + pfx, "%wil128_" + pfx,
                              vk == 2 ? "%wih128_" + pfx : "", "%wii128_" + pfx, "%fol128_" + pfx,
                              vk == 2 ? "%foh128_" + pfx : "", "%foi128_" + pfx);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << pfx << ", ^st128_" << pfx
        << ", ^st128d_" << pfx << "\n"
        << "            ^st128_" << pfx << ":\n"
        << "              %dp128_" << pfx << " = spirv.IAdd %w_dbase, %tid : i32\n";
    emit_st_dst(pfx + "128", "%dp128_" + pfx, "%fol128_" + pfx, vk == 2 ? "%foh128_" + pfx : "",
                "%foi128_" + pfx);
    out << "              spirv.Branch ^st128d_" << pfx << "\n"
        << "            ^st128d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^sd_" << pfx << "\n"
        // ---- Subpath A2: N > 128 (512 elems/chunk, 1 barrier/chunk, 16B/8B direct vectors!) ----
        << "          ^s512_" << pfx << ":\n"
        << "            spirv.Store \"Function\" %v_ch, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_it, %c0 : i32\n"
        << "            spirv.Store \"Function\" " << (vk == 0 ? "%v_cf" : "%v_cl") << ", " << zval
        << " : " << ty << "\n";
    if (vk == 2) {
      out << "            spirv.Store \"Function\" %v_chh, %c0 : i32\n";
    }
    out << "            spirv.Store \"Function\" %v_ci, %c_m1 : i32\n"
        << "            %t4_" << pfx << " = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^chh_" << pfx << "\n"
        << "            ^chh_" << pfx << ":\n"
        << "              %ch_" << pfx << " = spirv.Load \"Function\" %v_ch : i32\n"
        << "              %chlt_" << pfx << " = spirv.ULessThan %ch_" << pfx << ", %N : i32\n"
        << "              spirv.BranchConditional %chlt_" << pfx << ", ^chb_" << pfx << ", ^che_"
        << pfx << "\n"
        << "            ^chb_" << pfx << ":\n"
        << "              %it_" << pfx << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %itb_" << pfx << " = spirv.BitwiseAnd %it_" << pfx << ", %c1 : i32\n"
        << "              %bnk_" << pfx << " = spirv.ShiftLeftLogical %itb_" << pfx << ", %c2 : i32, i32\n"
        << "              %chend_" << pfx << " = spirv.IAdd %ch_" << pfx << ", %c512 : i32\n"
        << "              %fch_" << pfx << " = spirv.ULessThanEqual %chend_" << pfx << ", %N : i32\n"
        << "              %fld_" << pfx << " = spirv.LogicalAnd %fch_" << pfx << ", %w_sal4 : i1\n"
        << "              %fst_" << pfx << " = spirv.LogicalAnd %fch_" << pfx << ", %w_dal4 : i1\n"
        << "              %g0_" << pfx << " = spirv.IAdd %ch_" << pfx << ", %t4_" << pfx << " : i32\n"
        // 1. Direct 4-elem/thread vector load (or guarded scalar for tail/unaligned)
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fld_" << pfx << ", ^fldv_" << pfx << ", ^flds_"
        << pfx << "\n"
        << "              ^fldv_" << pfx << ":\n"
        << "                %sel_" << pfx << " = spirv.IAdd %w_sbase, %g0_" << pfx << " : i32\n";
    if (vk == 0) {
      out << "                %svi_" << pfx << " = spirv.ShiftRightLogical %sel_" << pfx
          << ", %c2 : i32, i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %dt_f32, ^lv32_" << pfx << ", ^lv16_" << pfx
          << "\n"
          << "                ^lv32_" << pfx << ":\n"
          << "                  %svp_" << pfx << " = spirv.AccessChain %b2_v4f[%c0, %svi_" << pfx
          << "] : " << b209::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                  %svv_" << pfx << " = spirv.Load \"StorageBuffer\" %svp_" << pfx
          << " : vector<4xf32>\n";
      for (int k = 0; k < 4; ++k) {
        out << "                  %vx" << k << "_" << pfx << " = spirv.CompositeExtract %svv_" << pfx
            << "[" << k << " : i32] : vector<4xf32>\n"
            << "                  spirv.Store \"Function\" %v_e" << k << ", %vx" << k << "_" << pfx
            << " : f32\n";
      }
      out << "                  spirv.Branch ^lvd_" << pfx << "\n"
          << "                ^lv16_" << pfx << ":\n"
          << "                  %shp_" << pfx << " = spirv.AccessChain %b2_v2i[%c0, %svi_" << pfx
          << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  %shv_" << pfx << " = spirv.Load \"StorageBuffer\" %shp_" << pfx
          << " : vector<2xi32>\n";
      b209::emit_rt_unpack_v2i_4f(out, pfx + "_lv", "%shv_" + pfx, "%vh0_" + pfx, "%vh1_" + pfx,
                                  "%vh2_" + pfx, "%vh3_" + pfx);
      for (int k = 0; k < 4; ++k) {
        out << "                  spirv.Store \"Function\" %v_e" << k << ", %vh" << k << "_" << pfx
            << " : f32\n";
      }
      out << "                  spirv.Branch ^lvd_" << pfx << "\n"
          << "                ^lvd_" << pfx << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    } else if (vk == 1) {
      out << "                %svi_" << pfx << " = spirv.ShiftRightLogical %sel_" << pfx
          << ", %c2 : i32, i32\n"
          << "                %svp_" << pfx << " = spirv.AccessChain %b2_v4i[%c0, %svi_" << pfx
          << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                %svv_" << pfx << " = spirv.Load \"StorageBuffer\" %svp_" << pfx
          << " : vector<4xi32>\n";
      for (int k = 0; k < 4; ++k) {
        out << "                %vx" << k << "_" << pfx << " = spirv.CompositeExtract %svv_" << pfx
            << "[" << k << " : i32] : vector<4xi32>\n"
            << "                spirv.Store \"Function\" %v_il" << k << ", %vx" << k << "_" << pfx
            << " : i32\n";
      }
    } else {
      out << "                %svia_" << pfx << " = spirv.ShiftRightLogical %sel_" << pfx
          << ", %c1 : i32, i32\n"
          << "                %svib_" << pfx << " = spirv.IAdd %svia_" << pfx << ", %c1 : i32\n"
          << "                %svpa_" << pfx << " = spirv.AccessChain %b2_v4i[%c0, %svia_" << pfx
          << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                %svpb_" << pfx << " = spirv.AccessChain %b2_v4i[%c0, %svib_" << pfx
          << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                %svva_" << pfx << " = spirv.Load \"StorageBuffer\" %svpa_" << pfx
          << " : vector<4xi32>\n"
          << "                %svvb_" << pfx << " = spirv.Load \"StorageBuffer\" %svpb_" << pfx
          << " : vector<4xi32>\n"
          << "                %l0a_" << pfx << " = spirv.CompositeExtract %svva_" << pfx << "[0 : i32] : vector<4xi32>\n"
          << "                %h0a_" << pfx << " = spirv.CompositeExtract %svva_" << pfx << "[1 : i32] : vector<4xi32>\n"
          << "                %l1a_" << pfx << " = spirv.CompositeExtract %svva_" << pfx << "[2 : i32] : vector<4xi32>\n"
          << "                %h1a_" << pfx << " = spirv.CompositeExtract %svva_" << pfx << "[3 : i32] : vector<4xi32>\n"
          << "                %l2a_" << pfx << " = spirv.CompositeExtract %svvb_" << pfx << "[0 : i32] : vector<4xi32>\n"
          << "                %h2a_" << pfx << " = spirv.CompositeExtract %svvb_" << pfx << "[1 : i32] : vector<4xi32>\n"
          << "                %l3a_" << pfx << " = spirv.CompositeExtract %svvb_" << pfx << "[2 : i32] : vector<4xi32>\n"
          << "                %h3a_" << pfx << " = spirv.CompositeExtract %svvb_" << pfx << "[3 : i32] : vector<4xi32>\n";
      for (int k = 0; k < 4; ++k) {
        out << "                spirv.Store \"Function\" %v_il" << k << ", %l" << k << "a_" << pfx
            << " : i32\n"
            << "                spirv.Store \"Function\" %v_ih" << k << ", %h" << k << "a_" << pfx
            << " : i32\n";
      }
    }
    for (int k = 0; k < 4; ++k) {
      out << "                %vgi" << k << "_" << pfx << " = spirv.IAdd %g0_" << pfx << ", %c" << k
          << " : i32\n"
          << "                spirv.Store \"Function\" %v_ix" << k << ", %vgi" << k << "_" << pfx
          << " : i32\n";
    }
    out << "                spirv.Branch ^fldd_" << pfx << "\n"
        << "              ^flds_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_sl" + std::to_string(k);
      out << "                %gi_" << kt << " = spirv.IAdd %g0_" << pfx << ", %c" << k << " : i32\n"
          << "                %ok_" << kt << " = spirv.ULessThan %gi_" << kt << ", %N : i32\n"
          << "                spirv.Store \"Function\" " << (vk == 0 ? "%v_f1" : "%v_l0") << ", "
          << zval << " : " << ty << "\n";
      if (vk == 2) {
        out << "                spirv.Store \"Function\" %v_h0, %c0 : i32\n";
      }
      out << "                spirv.Store \"Function\" %v_ix" << k << ", %c_m1 : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << kt << ", ^g_" << kt << ", ^d_" << kt
          << "\n"
          << "                ^g_" << kt << ":\n"
          << "                  %sp_" << kt << " = spirv.IAdd %w_sbase, %gi_" << kt << " : i32\n";
      emit_ld_src(kt, "%sp_" + kt);
      out << "                  spirv.Store \"Function\" %v_ix" << k << ", %gi_" << kt << " : i32\n"
          << "                  spirv.Branch ^d_" << kt << "\n"
          << "                ^d_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
      if (vk == 0) {
        out << "                %sf_" << kt << " = spirv.Load \"Function\" %v_f1 : f32\n"
            << "                spirv.Store \"Function\" %v_e" << k << ", %sf_" << kt << " : f32\n";
      } else {
        out << "                %sl_" << kt << " = spirv.Load \"Function\" %v_l0 : i32\n"
            << "                spirv.Store \"Function\" %v_il" << k << ", %sl_" << kt << " : i32\n";
        if (vk == 2) {
          out << "                %sh_" << kt << " = spirv.Load \"Function\" %v_h0 : i32\n"
              << "                spirv.Store \"Function\" %v_ih" << k << ", %sh_" << kt << " : i32\n";
        }
      }
    }
    out << "                spirv.Branch ^fldd_" << pfx << "\n"
        << "              ^fldd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    for (int k = 0; k < 4; ++k) {
      out << "              %el" << k << "_" << pfx << " = spirv.Load \"Function\" "
          << (vk == 0 ? "%v_e" : "%v_il") << k << " : " << ty << "\n";
      if (vk == 2) {
        out << "              %eh" << k << "_" << pfx << " = spirv.Load \"Function\" %v_ih" << k
            << " : i32\n";
      }
      out << "              %ei" << k << "_" << pfx << " = spirv.Load \"Function\" %v_ix" << k
          << " : i32\n";
    }
    // 2. Local 4-elem cummax combine + Wave scan + SINGLE WG barrier via double-banked shW[8]!
    b209::emit_cummax_combine(out, pfx + "_ls1", vk, "%el0_" + pfx, vk == 2 ? "%eh0_" + pfx : "",
                              "%ei0_" + pfx, "%el1_" + pfx, vk == 2 ? "%eh1_" + pfx : "",
                              "%ei1_" + pfx, "%sl1_" + pfx, vk == 2 ? "%sh1_" + pfx : "",
                              "%si1_" + pfx);
    b209::emit_cummax_combine(out, pfx + "_ls2", vk, "%sl1_" + pfx, vk == 2 ? "%sh1_" + pfx : "",
                              "%si1_" + pfx, "%el2_" + pfx, vk == 2 ? "%eh2_" + pfx : "",
                              "%ei2_" + pfx, "%sl2_" + pfx, vk == 2 ? "%sh2_" + pfx : "",
                              "%si2_" + pfx);
    b209::emit_cummax_combine(out, pfx + "_ls3", vk, "%sl2_" + pfx, vk == 2 ? "%sh2_" + pfx : "",
                              "%si2_" + pfx, "%el3_" + pfx, vk == 2 ? "%eh3_" + pfx : "",
                              "%ei3_" + pfx, "%sl3_" + pfx, vk == 2 ? "%sh3_" + pfx : "",
                              "%si3_" + pfx);
    emit_wave_cm(pfx + "512", vk, "%sl3_" + pfx, vk == 2 ? "%sh3_" + pfx : "", "%si3_" + pfx,
                 "%wil_" + pfx, vk == 2 ? "%wih_" + pfx : "", "%wii_" + pfx, "%wpl_" + pfx,
                 vk == 2 ? "%wph_" + pfx : "", "%wpi_" + pfx);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_sg_last, ^sw512_" << pfx << ", ^sw512d_"
        << pfx << "\n"
        << "              ^sw512_" << pfx << ":\n";
    if (vk == 0) {
      out << "                %wbl_" << pfx << " = spirv.Bitcast %wil_" << pfx << " : f32 to i32\n";
    }
    out << "                %swi_" << pfx << " = spirv.IAdd %bnk_" << pfx << ", %sg_id : i32\n"
        << "                %swpl_" << pfx << " = spirv.AccessChain %sh_wlo[%swi_" << pfx << "] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "                spirv.Store \"Workgroup\" %swpl_" << pfx << ", "
        << (vk == 0 ? "%wbl_" + pfx : "%wil_" + pfx) << " : i32\n";
    if (vk == 2) {
      out << "                %swph_" << pfx << " = spirv.AccessChain %sh_whi[%swi_" << pfx << "] : "
          << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "                spirv.Store \"Workgroup\" %swph_" << pfx << ", %wih_" << pfx
          << " : i32\n";
    }
    out << "                %swpi_" << pfx << " = spirv.AccessChain %sh_widx[%swi_" << pfx << "] : "
        << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
        << "                spirv.Store \"Workgroup\" %swpi_" << pfx << ", %wii_" << pfx
        << " : i32\n"
        << "                spirv.Branch ^sw512d_" << pfx << "\n"
        << "              ^sw512d_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    const char* roff5[4] = {"%c0", "%c1", "%widx2_off", "%widx3_off"};
    for (int w = 0; w < 4; ++w) {
      out << "              %wr5_" << w << "_" << pfx << " = spirv.IAdd %bnk_" << pfx << ", "
          << roff5[w] << " : i32\n"
          << "              %wpl5_" << w << "_" << pfx << " = spirv.AccessChain %sh_wlo[%wr5_" << w
          << "_" << pfx << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n";
      if (vk == 0) {
        out << "              %wrl5_" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wpl5_" << w
            << "_" << pfx << " : i32\n"
            << "              %wl5_" << w << "_" << pfx << " = spirv.Bitcast %wrl5_" << w << "_"
            << pfx << " : i32 to f32\n";
      } else {
        out << "              %wl5_" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wpl5_" << w
            << "_" << pfx << " : i32\n";
      }
      if (vk == 2) {
        out << "              %wph5_" << w << "_" << pfx << " = spirv.AccessChain %sh_whi[%wr5_" << w
            << "_" << pfx << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
            << "              %wh5_" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wph5_" << w
            << "_" << pfx << " : i32\n";
      }
      out << "              %wpi5_" << w << "_" << pfx << " = spirv.AccessChain %sh_widx[%wr5_" << w
          << "_" << pfx << "] : " << b209::kWg8 << ", i32 -> " << b209::kPWgI32 << "\n"
          << "              %wi5_" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %wpi5_" << w
          << "_" << pfx << " : i32\n";
    }
    b209::emit_cummax_combine(out, pfx + "5_01", vk, "%wl5_0_" + pfx,
                              vk == 2 ? "%wh5_0_" + pfx : "", "%wi5_0_" + pfx, "%wl5_1_" + pfx,
                              vk == 2 ? "%wh5_1_" + pfx : "", "%wi5_1_" + pfx, "%w5_01l_" + pfx,
                              vk == 2 ? "%w5_01h_" + pfx : "", "%w5_01i_" + pfx);
    b209::emit_cummax_combine(out, pfx + "5_02", vk, "%w5_01l_" + pfx,
                              vk == 2 ? "%w5_01h_" + pfx : "", "%w5_01i_" + pfx, "%wl5_2_" + pfx,
                              vk == 2 ? "%wh5_2_" + pfx : "", "%wi5_2_" + pfx, "%w5_02l_" + pfx,
                              vk == 2 ? "%w5_02h_" + pfx : "", "%w5_02i_" + pfx);
    b209::emit_cummax_combine(out, pfx + "5_03", vk, "%w5_02l_" + pfx,
                              vk == 2 ? "%w5_02h_" + pfx : "", "%w5_02i_" + pfx, "%wl5_3_" + pfx,
                              vk == 2 ? "%wh5_3_" + pfx : "", "%wi5_3_" + pfx, "%w5_03l_" + pfx,
                              vk == 2 ? "%w5_03h_" + pfx : "", "%w5_03i_" + pfx);
    out << "              %ctotl_" << pfx << " = spirv.Select %is_sg64, %w5_01l_" << pfx
        << ", %w5_03l_" << pfx << " : i1, " << ty << "\n"
        << "              %ctoti_" << pfx << " = spirv.Select %is_sg64, %w5_01i_" << pfx
        << ", %w5_03i_" << pfx << " : i1, i32\n"
        << "              %pf5_23l_" << pfx << " = spirv.Select %sg_eq2, %w5_01l_" << pfx
        << ", %w5_02l_" << pfx << " : i1, " << ty << "\n"
        << "              %pf5_13l_" << pfx << " = spirv.Select %sg_eq1, %wl5_0_" << pfx
        << ", %pf5_23l_" << pfx << " : i1, " << ty << "\n"
        << "              %wprfl_" << pfx << " = spirv.Select %sg_eq0, " << zval << ", %pf5_13l_"
        << pfx << " : i1, " << ty << "\n"
        << "              %pf5_23i_" << pfx << " = spirv.Select %sg_eq2, %w5_01i_" << pfx
        << ", %w5_02i_" << pfx << " : i1, i32\n"
        << "              %pf5_13i_" << pfx << " = spirv.Select %sg_eq1, %wi5_0_" << pfx
        << ", %pf5_23i_" << pfx << " : i1, i32\n"
        << "              %wprfi_" << pfx << " = spirv.Select %sg_eq0, %c_m1, %pf5_13i_" << pfx
        << " : i1, i32\n";
    if (vk == 2) {
      out << "              %ctoth_" << pfx << " = spirv.Select %is_sg64, %w5_01h_" << pfx
          << ", %w5_03h_" << pfx << " : i1, i32\n"
          << "              %pf5_23h_" << pfx << " = spirv.Select %sg_eq2, %w5_01h_" << pfx
          << ", %w5_02h_" << pfx << " : i1, i32\n"
          << "              %pf5_13h_" << pfx << " = spirv.Select %sg_eq1, %wh5_0_" << pfx
          << ", %pf5_23h_" << pfx << " : i1, i32\n"
          << "              %wprfh_" << pfx << " = spirv.Select %sg_eq0, %c0, %pf5_13h_" << pfx
          << " : i1, i32\n";
    }
    b209::emit_cummax_combine(out, pfx + "5_psg", vk, "%wprfl_" + pfx,
                              vk == 2 ? "%wprfh_" + pfx : "", "%wprfi_" + pfx, "%wpl_" + pfx,
                              vk == 2 ? "%wph_" + pfx : "", "%wpi_" + pfx, "%psgl_" + pfx,
                              vk == 2 ? "%psgh_" + pfx : "", "%psgi_" + pfx);
    out << "              %carl_" << pfx << " = spirv.Load \"Function\" "
        << (vk == 0 ? "%v_cf" : "%v_cl") << " : " << ty << "\n";
    if (vk == 2) {
      out << "              %carh_" << pfx << " = spirv.Load \"Function\" %v_chh : i32\n";
    }
    out << "              %cari_" << pfx << " = spirv.Load \"Function\" %v_ci : i32\n";
    b209::emit_cummax_combine(out, pfx + "5_tp", vk, "%carl_" + pfx,
                              vk == 2 ? "%carh_" + pfx : "", "%cari_" + pfx, "%psgl_" + pfx,
                              vk == 2 ? "%psgh_" + pfx : "", "%psgi_" + pfx, "%tprfl_" + pfx,
                              vk == 2 ? "%tprfh_" + pfx : "", "%tprfi_" + pfx);
    const std::string sl_arr[4] = {"%el0_" + pfx, "%sl1_" + pfx, "%sl2_" + pfx, "%sl3_" + pfx};
    const std::string sh_arr[4] = {"%eh0_" + pfx, "%sh1_" + pfx, "%sh2_" + pfx, "%sh3_" + pfx};
    const std::string si_arr[4] = {"%ei0_" + pfx, "%si1_" + pfx, "%si2_" + pfx, "%si3_" + pfx};
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_w" + std::to_string(k);
      b209::emit_cummax_combine(out, kt, vk, "%tprfl_" + pfx, vk == 2 ? "%tprfh_" + pfx : "",
                                "%tprfi_" + pfx, sl_arr[k], vk == 2 ? sh_arr[k] : "", si_arr[k],
                                "%ol_" + std::to_string(k) + "_" + pfx,
                                vk == 2 ? "%oh_" + std::to_string(k) + "_" + pfx : "",
                                "%oi_" + std::to_string(k) + "_" + pfx);
    }
    // 3. Direct 4-elem/thread vector store for values AND 2x16B v4i stores for i64 indices!
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fst_" << pfx << ", ^fstv_" << pfx << ", ^fsts_"
        << pfx << "\n"
        << "              ^fstv_" << pfx << ":\n"
        << "                %del_" << pfx << " = spirv.IAdd %w_dbase, %g0_" << pfx << " : i32\n";
    if (vk == 0) {
      out << "                %dvi_" << pfx << " = spirv.ShiftRightLogical %del_" << pfx
          << ", %c2 : i32, i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %dt_f32, ^sv32_" << pfx << ", ^sv16_" << pfx
          << "\n"
          << "                ^sv32_" << pfx << ":\n"
          << "                  %dv4_" << pfx << " = spirv.CompositeConstruct %ol_0_" << pfx
          << ", %ol_1_" << pfx << ", %ol_2_" << pfx << ", %ol_3_" << pfx
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "                  %dvp_" << pfx << " = spirv.AccessChain %b0_v4f[%c0, %dvi_" << pfx
          << "] : " << b209::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %dvp_" << pfx << ", %dv4_" << pfx
          << " : vector<4xf32>\n"
          << "                  spirv.Branch ^svd_" << pfx << "\n"
          << "                ^sv16_" << pfx << ":\n";
      b209::emit_rt_pack2_16(out, pfx + "_p01", "%ol_0_" + pfx, "%ol_1_" + pfx, "%pk01_" + pfx);
      b209::emit_rt_pack2_16(out, pfx + "_p23", "%ol_2_" + pfx, "%ol_3_" + pfx, "%pk23_" + pfx);
      out << "                  %dv2_" << pfx << " = spirv.CompositeConstruct %pk01_" << pfx
          << ", %pk23_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
          << "                  %dhp_" << pfx << " = spirv.AccessChain %b0_v2i[%c0, %dvi_" << pfx
          << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %dhp_" << pfx << ", %dv2_" << pfx
          << " : vector<2xi32>\n"
          << "                  spirv.Branch ^svd_" << pfx << "\n"
          << "                ^svd_" << pfx << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    } else if (vk == 1) {
      out << "                %dvi_" << pfx << " = spirv.ShiftRightLogical %del_" << pfx
          << ", %c2 : i32, i32\n"
          << "                %dv4_" << pfx << " = spirv.CompositeConstruct %ol_0_" << pfx
          << ", %ol_1_" << pfx << ", %ol_2_" << pfx << ", %ol_3_" << pfx
          << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "                %dvp_" << pfx << " = spirv.AccessChain %b0_v4i[%c0, %dvi_" << pfx
          << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %dvp_" << pfx << ", %dv4_" << pfx
          << " : vector<4xi32>\n";
    } else {
      out << "                %dva_" << pfx << " = spirv.ShiftRightLogical %del_" << pfx
          << ", %c1 : i32, i32\n"
          << "                %dvb_" << pfx << " = spirv.IAdd %dva_" << pfx << ", %c1 : i32\n"
          << "                %dv4a_" << pfx << " = spirv.CompositeConstruct %ol_0_" << pfx
          << ", %oh_0_" << pfx << ", %ol_1_" << pfx << ", %oh_1_" << pfx
          << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "                %dv4b_" << pfx << " = spirv.CompositeConstruct %ol_2_" << pfx
          << ", %oh_2_" << pfx << ", %ol_3_" << pfx << ", %oh_3_" << pfx
          << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "                %dvpa_" << pfx << " = spirv.AccessChain %b0_v4i[%c0, %dva_" << pfx
          << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                %dvpb_" << pfx << " = spirv.AccessChain %b0_v4i[%c0, %dvb_" << pfx
          << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %dvpa_" << pfx << ", %dv4a_" << pfx
          << " : vector<4xi32>\n"
          << "                spirv.Store \"StorageBuffer\" %dvpb_" << pfx << ", %dv4b_" << pfx
          << " : vector<4xi32>\n";
    }
    out << "                %idia_" << pfx << " = spirv.ShiftRightLogical %del_" << pfx
        << ", %c1 : i32, i32\n"
        << "                %idib_" << pfx << " = spirv.IAdd %idia_" << pfx << ", %c1 : i32\n"
        << "                %iv4a_" << pfx << " = spirv.CompositeConstruct %oi_0_" << pfx
        << ", %c0, %oi_1_" << pfx << ", %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %iv4b_" << pfx << " = spirv.CompositeConstruct %oi_2_" << pfx
        << ", %c0, %oi_3_" << pfx << ", %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %ivpa_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %idia_" << pfx
        << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %ivpb_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %idib_" << pfx
        << "] : " << b209::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %ivpa_" << pfx << ", %iv4a_" << pfx
        << " : vector<4xi32>\n"
        << "                spirv.Store \"StorageBuffer\" %ivpb_" << pfx << ", %iv4b_" << pfx
        << " : vector<4xi32>\n"
        << "                spirv.Branch ^fstd_" << pfx << "\n"
        << "              ^fsts_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = pfx + "_ss" + std::to_string(k);
      out << "                %gi_" << kt << " = spirv.IAdd %g0_" << pfx << ", %c" << k << " : i32\n"
          << "                %ok_" << kt << " = spirv.ULessThan %gi_" << kt << ", %N : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << kt << ", ^g_" << kt << ", ^d_" << kt
          << "\n"
          << "                ^g_" << kt << ":\n"
          << "                  %dp_" << kt << " = spirv.IAdd %w_dbase, %gi_" << kt << " : i32\n";
      emit_st_dst(kt, "%dp_" + kt, "%ol_" + std::to_string(k) + "_" + pfx,
                  vk == 2 ? "%oh_" + std::to_string(k) + "_" + pfx : "",
                  "%oi_" + std::to_string(k) + "_" + pfx);
      out << "                  spirv.Branch ^d_" << kt << "\n"
          << "                ^d_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^fstd_" << pfx << "\n"
        << "              ^fstd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    b209::emit_cummax_combine(out, pfx + "5_nc", vk, "%carl_" + pfx,
                              vk == 2 ? "%carh_" + pfx : "", "%cari_" + pfx, "%ctotl_" + pfx,
                              vk == 2 ? "%ctoth_" + pfx : "", "%ctoti_" + pfx, "%ncarl_" + pfx,
                              vk == 2 ? "%ncarh_" + pfx : "", "%ncari_" + pfx);
    out << "              spirv.Store \"Function\" " << (vk == 0 ? "%v_cf" : "%v_cl")
        << ", %ncarl_" << pfx << " : " << ty << "\n";
    if (vk == 2) {
      out << "              spirv.Store \"Function\" %v_chh, %ncarh_" << pfx << " : i32\n";
    }
    out << "              spirv.Store \"Function\" %v_ci, %ncari_" << pfx << " : i32\n"
        << "              spirv.Branch ^chc_" << pfx << "\n"
        << "            ^chc_" << pfx << ":\n"
        << "              %itn_" << pfx << " = spirv.IAdd %it_" << pfx << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %itn_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_ch, %chend_" << pfx << " : i32\n"
        << "              spirv.Branch ^chh_" << pfx << "\n"
        << "            ^che_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^sd_" << pfx << "\n"
        << "          ^sd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %inner1_fast, ^path_lds, ^path_outer\n"
      << "    ^path_lds:\n"
      << "      %w_ok0 = spirv.ULessThan %wid, %total_rows : i32\n"
      << "      %w_ok = spirv.LogicalAnd %w_ok0, %n_gt0 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %w_ok, ^w_go, ^w_end\n"
      << "      ^w_go:\n"
      << "        %w_sbase = spirv.IMul %wid, %src_os : i32\n"
      << "        %w_dbase = spirv.IMul %wid, %dst_os : i32\n"
      << "        %w_sm3 = spirv.BitwiseAnd %w_sbase, %c3 : i32\n"
      << "        %w_dm3 = spirv.BitwiseAnd %w_dbase, %c3 : i32\n"
      << "        %w_sal4 = spirv.IEqual %w_sm3, %c0 : i32\n"
      << "        %w_dal4 = spirv.IEqual %w_dm3, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_flt, ^lds_flt, ^lds_int\n"
      << "        ^lds_flt:\n";
  emit_lds_cm("flt", 0);
  out << "          spirv.Branch ^lds_td\n"
      << "        ^lds_int:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_i64, ^lds_i64, ^lds_i32\n"
      << "          ^lds_i64:\n";
  emit_lds_cm("i64", 2);
  out << "            spirv.Branch ^lds_id\n"
      << "          ^lds_i32:\n";
  emit_lds_cm("i32", 1);
  out << "            spirv.Branch ^lds_id\n"
      << "          ^lds_id:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^lds_td\n"
      << "        ^lds_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^w_end\n"
      << "      ^w_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // ---- Path B (bit7 == 0): Coalesced outer-dim cummax/cummin ----
      << "    ^path_outer:\n"
      << "      %g_ok0 = spirv.ULessThan %gidx, %total_rows : i32\n"
      << "      %g_ok = spirv.LogicalAnd %g_ok0, %n_gt0 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %g_ok, ^o_go, ^o_end\n"
      << "      ^o_go:\n"
      << "        %o_in = spirv.UMod %gidx, %in_s : i32\n"
      << "        %o_out = spirv.UDiv %gidx, %in_s : i32\n"
      << "        %o_so0 = spirv.IMul %o_out, %src_os : i32\n"
      << "        %o_sb = spirv.IAdd %o_so0, %o_in : i32\n"
      << "        %o_do0 = spirv.IMul %o_out, %dst_os : i32\n"
      << "        %o_db = spirv.IAdd %o_do0, %o_in : i32\n"
      << "        spirv.Store \"Function\" %v_cf, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_cl, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_chh, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_ci, %c_m1 : i32\n"
      << "        spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_flt, ^o_flt, ^o_int\n"
      << "        ^o_flt:\n";
  auto emit_outer_cm_flt = [&](const std::string& dt_tag, int dt_m) {
    out << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^oh_" << dt_tag << "\n"
        << "          ^oh_" << dt_tag << ":\n"
        << "            %oj_" << dt_tag << " = spirv.Load \"Function\" %v_j : i32\n"
        << "            %olt_" << dt_tag << " = spirv.ULessThan %oj_" << dt_tag << ", %N : i32\n"
        << "            spirv.BranchConditional %olt_" << dt_tag << ", ^ob_" << dt_tag << ", ^oe_"
        << dt_tag << "\n"
        << "          ^ob_" << dt_tag << ":\n"
        << "            %oji_" << dt_tag << " = spirv.IMul %oj_" << dt_tag << ", %in_s : i32\n"
        << "            %osp_" << dt_tag << " = spirv.IAdd %o_sb, %oji_" << dt_tag << " : i32\n"
        << "            %odp_" << dt_tag << " = spirv.IAdd %o_db, %oji_" << dt_tag << " : i32\n";
    b209::emit_load_f32(out, "ocf_" + dt_tag, dt_m, "%b2_f32", "%b2_i16", "%osp_" + dt_tag,
                        "%ox_" + dt_tag);
    out << "            %oa_" << dt_tag << " = spirv.Load \"Function\" %v_cf : f32\n"
        << "            %oi_" << dt_tag << " = spirv.Load \"Function\" %v_ci : i32\n";
    b209::emit_cummax_combine(out, "oc_" + dt_tag, 0, "%oa_" + dt_tag, "", "%oi_" + dt_tag,
                              "%ox_" + dt_tag, "", "%oj_" + dt_tag, "%onf_" + dt_tag, "",
                              "%oni_" + dt_tag);
    out << "            spirv.Store \"Function\" %v_cf, %onf_" << dt_tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_ci, %oni_" << dt_tag << " : i32\n";
    b209::emit_store_f32(out, "ocs_" + dt_tag, dt_m, "%b0_f32", "%b0_i16", "%odp_" + dt_tag,
                         "%onf_" + dt_tag);
    out << "            %oiv_" << dt_tag << " = spirv.CompositeConstruct %oni_" << dt_tag
        << ", %c0 : (i32, i32) -> vector<2xi32>\n"
        << "            %oip_" << dt_tag << " = spirv.AccessChain %b1_v2i[%c0, %odp_" << dt_tag
        << "] : " << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %oip_" << dt_tag << ", %oiv_" << dt_tag
        << " : vector<2xi32>\n"
        << "            spirv.Branch ^oc_" << dt_tag << "\n"
        << "          ^oc_" << dt_tag << ":\n"
        << "            %ojn_" << dt_tag << " = spirv.IAdd %oj_" << dt_tag << ", %c1 : i32\n"
        << "            spirv.Store \"Function\" %v_j, %ojn_" << dt_tag << " : i32\n"
        << "            spirv.Branch ^oh_" << dt_tag << "\n"
        << "          ^oe_" << dt_tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^of_f32, ^of_16\n"
      << "          ^of_f32:\n";
  emit_outer_cm_flt("f32", 0);
  out << "            spirv.Branch ^of_d\n"
      << "          ^of_16:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^of_bf16, ^of_f16\n"
      << "            ^of_bf16:\n";
  emit_outer_cm_flt("bf16", 1);
  out << "              spirv.Branch ^of_16d\n"
      << "            ^of_f16:\n";
  emit_outer_cm_flt("f16", 2);
  out << "              spirv.Branch ^of_16d\n"
      << "            ^of_16d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^of_d\n"
      << "          ^of_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^o_td\n"
      << "        ^o_int:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_i64, ^oi_64, ^oi_32\n"
      << "          ^oi_32:\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^oi32_h\n"
      << "            ^oi32_h:\n"
      << "              %oi32_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %oi32_lt = spirv.ULessThan %oi32_j, %N : i32\n"
      << "              spirv.BranchConditional %oi32_lt, ^oi32_b, ^oi32_e\n"
      << "            ^oi32_b:\n"
      << "              %oi32_ji = spirv.IMul %oi32_j, %in_s : i32\n"
      << "              %oi32_sp = spirv.IAdd %o_sb, %oi32_ji : i32\n"
      << "              %oi32_dp = spirv.IAdd %o_db, %oi32_ji : i32\n"
      << "              %oi32_ap = spirv.AccessChain %b2_i32[%c0, %oi32_sp] : " << b209::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %oi32_x = spirv.Load \"StorageBuffer\" %oi32_ap : i32\n"
      << "              %oi32_o = spirv.Load \"Function\" %v_cl : i32\n"
      << "              %oi32_i = spirv.Load \"Function\" %v_ci : i32\n";
  b209::emit_cummax_combine(out, "oi32", 1, "%oi32_o", "", "%oi32_i", "%oi32_x", "", "%oi32_j",
                            "%oi32_nl", "", "%oi32_ni");
  out << "              spirv.Store \"Function\" %v_cl, %oi32_nl : i32\n"
      << "              spirv.Store \"Function\" %v_ci, %oi32_ni : i32\n"
      << "              %oi32_dap = spirv.AccessChain %b0_i32[%c0, %oi32_dp] : " << b209::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %oi32_dap, %oi32_nl : i32\n"
      << "              %oi32_iv = spirv.CompositeConstruct %oi32_ni, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "              %oi32_ip = spirv.AccessChain %b1_v2i[%c0, %oi32_dp] : " << b209::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %oi32_ip, %oi32_iv : vector<2xi32>\n"
      << "              spirv.Branch ^oi32_c\n"
      << "            ^oi32_c:\n"
      << "              %oi32_jn = spirv.IAdd %oi32_j, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %oi32_jn : i32\n"
      << "              spirv.Branch ^oi32_h\n"
      << "            ^oi32_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^oi_d\n"
      << "          ^oi_64:\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^oi64_h\n"
      << "            ^oi64_h:\n"
      << "              %oi64_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %oi64_lt = spirv.ULessThan %oi64_j, %N : i32\n"
      << "              spirv.BranchConditional %oi64_lt, ^oi64_b, ^oi64_e\n"
      << "            ^oi64_b:\n"
      << "              %oi64_ji = spirv.IMul %oi64_j, %in_s : i32\n"
      << "              %oi64_sp = spirv.IAdd %o_sb, %oi64_ji : i32\n"
      << "              %oi64_dp = spirv.IAdd %o_db, %oi64_ji : i32\n"
      << "              %oi64_ap = spirv.AccessChain %b2_v2i[%c0, %oi64_sp] : " << b209::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %oi64_xv = spirv.Load \"StorageBuffer\" %oi64_ap : vector<2xi32>\n"
      << "              %oi64_xl = spirv.CompositeExtract %oi64_xv[0 : i32] : vector<2xi32>\n"
      << "              %oi64_xh = spirv.CompositeExtract %oi64_xv[1 : i32] : vector<2xi32>\n"
      << "              %oi64_ol = spirv.Load \"Function\" %v_cl : i32\n"
      << "              %oi64_oh = spirv.Load \"Function\" %v_chh : i32\n"
      << "              %oi64_oi = spirv.Load \"Function\" %v_ci : i32\n";
  b209::emit_cummax_combine(out, "oi64", 2, "%oi64_ol", "%oi64_oh", "%oi64_oi", "%oi64_xl",
                            "%oi64_xh", "%oi64_j", "%oi64_nl", "%oi64_nh", "%oi64_ni");
  out << "              spirv.Store \"Function\" %v_cl, %oi64_nl : i32\n"
      << "              spirv.Store \"Function\" %v_chh, %oi64_nh : i32\n"
      << "              spirv.Store \"Function\" %v_ci, %oi64_ni : i32\n"
      << "              %oi64_wv = spirv.CompositeConstruct %oi64_nl, %oi64_nh : (i32, i32) -> vector<2xi32>\n"
      << "              %oi64_dp2 = spirv.AccessChain %b0_v2i[%c0, %oi64_dp] : " << b209::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %oi64_dp2, %oi64_wv : vector<2xi32>\n"
      << "              %oi64_iv = spirv.CompositeConstruct %oi64_ni, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "              %oi64_ip = spirv.AccessChain %b1_v2i[%c0, %oi64_dp] : " << b209::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %oi64_ip, %oi64_iv : vector<2xi32>\n"
      << "              spirv.Branch ^oi64_c\n"
      << "            ^oi64_c:\n"
      << "              %oi64_jn = spirv.IAdd %oi64_j, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %oi64_jn : i32\n"
      << "              spirv.Branch ^oi64_h\n"
      << "            ^oi64_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^oi_d\n"
      << "          ^oi_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^o_td\n"
      << "        ^o_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^o_end\n"
      << "      ^o_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^all_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@__builtin_var_SubgroupSize__, @shWLo, @shWHi, @shWIdx, "
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_i32, @arg0_v2i, @arg0_v4i, "
      << "@arg1_v2i, @arg1_v4i, "
      << "@arg2_f32, @arg2_v4f, @arg2_i16, @arg2_i32, @arg2_v2i, @arg2_v4i, "
      << "@arg3, @arg4, @arg5, @arg6, @arg7, @arg8\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels 3 & 4: metaflux_general_pad3d_{fwd,bwd} (retires general-pool2d modes 37/38)
//   10 params = 2 SSBO + 8 PushConstant = 32 B, 0 B LDS, 0 atomics, 0 Float64
//   arg0 (W): dst (out in fwd, grad_in in bwd)
//   arg1 (R): src (in in fwd, grad_out in bwd)
//   arg2 (PC): total_items (scalar: NC*oDHW fwd / NC*iDHW bwd; vec4 bit7: /4)
//   arg3 (PC): flags (bits[1:0]=dt 0:f32 1:bf16 2:f16, bits[3:2]=pad_mode 0:rep 1:ref 2:const, bit7=vec4_fast)
//   arg4 (PC): pack_idh = (iD << 16) | iH
//   arg5 (PC): pack_odh = (oD << 16) | oH
//   arg6 (PC): pack_iwow = (iW << 16) | oW
//   arg7 (PC): pack_pft = (int16(pF) << 16) | uint16(int16(pT))
//   arg8 (PC): pL (signed i32)
//   arg9 (PC): const_bits (f32 bit pattern for pad_mode==2 constant)
// =============================================================================
std::string build_b209_pad3d_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b209::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b209::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b209::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b209::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b209::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b209::kSbI16 << "\n";
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b209::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  if (is_bwd) {
    out << "    %v_m = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n";
  } else {
    out << "    %v_r32 = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_r16 = spirv.Variable : !spirv.ptr<i16, Function>\n";
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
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
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b209::kSbF32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b209::kSbV4F32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b209::kSbI16 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b209::kSbV2I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b209::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b209::kSbI16 << "\n";
  const char* const sn[8] = {"total_items", "flags", "pack_idh", "pack_odh",
                             "pack_iwow",   "pack_pft", "pL",     "const_bits"};
  for (std::size_t si = 0U; si < 8U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (2U + si) << " : " << b209::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b209::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %g_ok = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %g_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %pm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %pm = spirv.BitwiseAnd %pm_sh, %c3 : i32\n"
      << "      %is_ref = spirv.IEqual %pm, %c1 : i32\n"
      << "      %is_const = spirv.IEqual %pm, %c2 : i32\n"
      << "      %v4_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %v4_b = spirv.BitwiseAnd %v4_sh, %c1 : i32\n"
      << "      %is_v4 = spirv.INotEqual %v4_b, %c0 : i32\n"
      << "      %iD = spirv.ShiftRightLogical %pack_idh, %c16 : i32, i32\n"
      << "      %iH = spirv.BitwiseAnd %pack_idh, %c_ffff : i32\n"
      << "      %oD = spirv.ShiftRightLogical %pack_odh, %c16 : i32, i32\n"
      << "      %oH = spirv.BitwiseAnd %pack_odh, %c_ffff : i32\n"
      << "      %iW = spirv.ShiftRightLogical %pack_iwow, %c16 : i32, i32\n"
      << "      %oW = spirv.BitwiseAnd %pack_iwow, %c_ffff : i32\n"
      << "      %pF = spirv.ShiftRightArithmetic %pack_pft, %c16 : i32, i32\n"
      << "      %pT0 = spirv.ShiftLeftLogical %pack_pft, %c16 : i32, i32\n"
      << "      %pT = spirv.ShiftRightArithmetic %pT0, %c16 : i32, i32\n"
      << "      %iHW = spirv.IMul %iH, %iW : i32\n"
      << "      %iDHW = spirv.IMul %iD, %iHW : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n"
      << "      %oDHW = spirv.IMul %oD, %oHW : i32\n"
      << "      %Dm1 = spirv.ISub %iD, %c1 : i32\n"
      << "      %Hm1 = spirv.ISub %iH, %c1 : i32\n"
      << "      %Wm1 = spirv.ISub %iW, %c1 : i32\n"
      << "      %tDm1 = spirv.ShiftLeftLogical %Dm1, %c1 : i32, i32\n"
      << "      %tHm1 = spirv.ShiftLeftLogical %Hm1, %c1 : i32, i32\n"
      << "      %tWm1 = spirv.ShiftLeftLogical %Wm1, %c1 : i32, i32\n"
      << "      %cval_f = spirv.Bitcast %const_bits : i32 to f32\n";

  if (!is_bwd) {
    b209::emit_f32_to_i16(out, "cv_bf", 1, "%cval_f", "%cv_bf16");
    b209::emit_f32_to_i16(out, "cv_f16", 2, "%cval_f", "%cv_h16");
    out << "      %cval_16 = spirv.Select %dt_bf, %cv_bf16, %cv_h16 : i1, i16\n";

    auto emit_map_axis = [&](const std::string& pfx, const std::string& r_ssa, const char* sz_ssa,
                             const char* m1_ssa, const char* tm1_ssa, const std::string& out_c,
                             const std::string& out_in) {
      out << "          %neg_" << pfx << " = spirv.SLessThan " << r_ssa << ", %c0 : i32\n"
          << "          %hi_" << pfx << " = spirv.SGreaterThanEqual " << r_ssa << ", " << sz_ssa
          << " : i32\n"
          << "          %oob_" << pfx << " = spirv.LogicalOr %neg_" << pfx << ", %hi_" << pfx
          << " : i1\n"
          << "          " << out_in << " = spirv.LogicalNot %oob_" << pfx << " : i1\n"
          << "          %rn_" << pfx << " = spirv.ISub %c0, " << r_ssa << " : i32\n"
          << "          %rh_" << pfx << " = spirv.ISub " << tm1_ssa << ", " << r_ssa << " : i32\n"
          << "          %r0_" << pfx << " = spirv.Select %hi_" << pfx << ", %rh_" << pfx << ", "
          << r_ssa << " : i1, i32\n"
          << "          %r1_" << pfx << " = spirv.Select %neg_" << pfx << ", %rn_" << pfx
          << ", %r0_" << pfx << " : i1, i32\n"
          << "          %pre_" << pfx << " = spirv.Select %is_ref, %r1_" << pfx << ", " << r_ssa
          << " : i1, i32\n"
          << "          %c0_" << pfx << " = spirv.SLessThan %pre_" << pfx << ", %c0 : i32\n"
          << "          %c1_" << pfx << " = spirv.Select %c0_" << pfx << ", %c0, %pre_" << pfx
          << " : i1, i32\n"
          << "          %c2_" << pfx << " = spirv.SGreaterThan %c1_" << pfx << ", " << m1_ssa
          << " : i32\n"
          << "          " << out_c << " = spirv.Select %c2_" << pfx << ", " << m1_ssa << ", %c1_"
          << pfx << " : i1, i32\n";
    };

    auto emit_fwd_elem = [&](const std::string& pfx, bool is_f32, const std::string& valid_ssa,
                             const std::string& el_ssa, const std::string& out_val) {
      out << "          %use_src_" << pfx << " = spirv.LogicalOr %not_const, " << valid_ssa
          << " : i1\n";
      if (is_f32) {
        out << "          spirv.Store \"Function\" %v_r32, %cval_f : f32\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %use_src_" << pfx << ", ^ld_" << pfx << ", ^d_"
            << pfx << "\n"
            << "          ^ld_" << pfx << ":\n"
            << "            %p_" << pfx << " = spirv.AccessChain %b1_f32[%c0, " << el_ssa
            << "] : " << b209::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
            << "            %v_" << pfx << " = spirv.Load \"StorageBuffer\" %p_" << pfx << " : f32\n"
            << "            spirv.Store \"Function\" %v_r32, %v_" << pfx << " : f32\n"
            << "            spirv.Branch ^d_" << pfx << "\n"
            << "          ^d_" << pfx << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          " << out_val << " = spirv.Load \"Function\" %v_r32 : f32\n";
      } else {
        out << "          spirv.Store \"Function\" %v_r16, %cval_16 : i16\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %use_src_" << pfx << ", ^ld_" << pfx << ", ^d_"
            << pfx << "\n"
            << "          ^ld_" << pfx << ":\n"
            << "            %p_" << pfx << " = spirv.AccessChain %b1_i16[%c0, " << el_ssa
            << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            %v_" << pfx << " = spirv.Load \"StorageBuffer\" %p_" << pfx << " : i16\n"
            << "            spirv.Store \"Function\" %v_r16, %v_" << pfx << " : i16\n"
            << "            spirv.Branch ^d_" << pfx << "\n"
            << "          ^d_" << pfx << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          " << out_val << " = spirv.Load \"Function\" %v_r16 : i16\n";
      }
    };

    out << "      %not_const = spirv.LogicalNot %is_const : i1\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %is_v4, ^fwd_v4, ^fwd_sc\n"
        << "      ^fwd_v4:\n"
        << "        %oW4 = spirv.ShiftRightLogical %oW, %c2 : i32, i32\n"
        << "        %v_ow4 = spirv.UMod %gidx, %oW4 : i32\n"
        << "        %v_t0 = spirv.UDiv %gidx, %oW4 : i32\n"
        << "        %v_oh = spirv.UMod %v_t0, %oH : i32\n"
        << "        %v_t1 = spirv.UDiv %v_t0, %oH : i32\n"
        << "        %v_od = spirv.UMod %v_t1, %oD : i32\n"
        << "        %v_nc = spirv.UDiv %v_t1, %oD : i32\n"
        << "        %v_ow0 = spirv.ShiftLeftLogical %v_ow4, %c2 : i32, i32\n"
        << "        %v_dr = spirv.ISub %v_od, %pF : i32\n"
        << "        %v_hr = spirv.ISub %v_oh, %pT : i32\n"
        << "        %v_wr0 = spirv.ISub %v_ow0, %pL : i32\n";
    emit_map_axis("vd", "%v_dr", "%iD", "%Dm1", "%tDm1", "%v_id", "%v_din");
    emit_map_axis("vh", "%v_hr", "%iH", "%Hm1", "%tHm1", "%v_ih", "%v_hin");
    out << "        %v_dhin = spirv.LogicalAnd %v_din, %v_hin : i1\n"
        << "        %v_ip = spirv.IMul %v_nc, %iDHW : i32\n"
        << "        %v_dp0 = spirv.IMul %v_id, %iHW : i32\n"
        << "        %v_hp0 = spirv.IMul %v_ih, %iW : i32\n"
        << "        %v_b0 = spirv.IAdd %v_ip, %v_dp0 : i32\n"
        << "        %v_rb = spirv.IAdd %v_b0, %v_hp0 : i32\n"
        << "        %v_wr3 = spirv.IAdd %v_wr0, %c3 : i32\n"
        << "        %v_in0 = spirv.SGreaterThanEqual %v_wr0, %c0 : i32\n"
        << "        %v_in3 = spirv.SLessThan %v_wr3, %iW : i32\n"
        << "        %v_win = spirv.LogicalAnd %v_in0, %v_in3 : i1\n"
        << "        %v_fast_in = spirv.LogicalAnd %v_dhin, %v_win : i1\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^fv4_f32, ^fv4_16\n"
        << "        ^fv4_f32:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %v_fast_in, ^fv4f_in, ^fv4f_gen\n"
        << "          ^fv4f_in:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            %f4iw" << k << " = spirv.IAdd %v_wr0, %c" << k << " : i32\n"
          << "            %f4el" << k << " = spirv.IAdd %v_rb, %f4iw" << k << " : i32\n"
          << "            %f4p" << k << " = spirv.AccessChain %b1_f32[%c0, %f4el" << k
          << "] : " << b209::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "            %f4v" << k << " = spirv.Load \"StorageBuffer\" %f4p" << k << " : f32\n";
    }
    out << "            %f4vec = spirv.CompositeConstruct %f4v0, %f4v1, %f4v2, %f4v3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            %f4dp = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << b209::kSbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %f4dp, %f4vec : vector<4xf32>\n"
        << "            spirv.Branch ^fv4f_d\n"
        << "          ^fv4f_gen:\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = "fg" + std::to_string(k);
      out << "            %wr_" << kt << " = spirv.IAdd %v_wr0, %c" << k << " : i32\n";
      emit_map_axis(kt, "%wr_" + kt, "%iW", "%Wm1", "%tWm1", "%iw_" + kt, "%win_" + kt);
      out << "            %ok_" << kt << " = spirv.LogicalAnd %v_dhin, %win_" << kt << " : i1\n"
          << "            %el_" << kt << " = spirv.IAdd %v_rb, %iw_" << kt << " : i32\n";
      emit_fwd_elem(kt, true, "%ok_" + kt, "%el_" + kt, "%gv_" + kt);
    }
    out << "            %fgvec = spirv.CompositeConstruct %gv_fg0, %gv_fg1, %gv_fg2, %gv_fg3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            %fgdp = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << b209::kSbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %fgdp, %fgvec : vector<4xf32>\n"
        << "            spirv.Branch ^fv4f_d\n"
        << "          ^fv4f_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^fv4_td\n"
        << "        ^fv4_16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %v_fast_in, ^fv4h_in, ^fv4h_gen\n"
        << "          ^fv4h_in:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            %h4iw" << k << " = spirv.IAdd %v_wr0, %c" << k << " : i32\n"
          << "            %h4el" << k << " = spirv.IAdd %v_rb, %h4iw" << k << " : i32\n"
          << "            %h4p" << k << " = spirv.AccessChain %b1_i16[%c0, %h4el" << k
          << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            %h4v" << k << " = spirv.Load \"StorageBuffer\" %h4p" << k << " : i16\n"
          << "            %h4u" << k << " = spirv.UConvert %h4v" << k << " : i16 to i32\n";
    }
    out << "            %h4s1 = spirv.ShiftLeftLogical %h4u1, %c16 : i32, i32\n"
        << "            %h4s3 = spirv.ShiftLeftLogical %h4u3, %c16 : i32, i32\n"
        << "            %h4p01 = spirv.BitwiseOr %h4u0, %h4s1 : i32\n"
        << "            %h4p23 = spirv.BitwiseOr %h4u2, %h4s3 : i32\n"
        << "            %h4vec = spirv.CompositeConstruct %h4p01, %h4p23 : (i32, i32) -> vector<2xi32>\n"
        << "            %h4dp = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b209::kSbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %h4dp, %h4vec : vector<2xi32>\n"
        << "            spirv.Branch ^fv4h_d\n"
        << "          ^fv4h_gen:\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = "hg" + std::to_string(k);
      out << "            %wr_" << kt << " = spirv.IAdd %v_wr0, %c" << k << " : i32\n";
      emit_map_axis(kt, "%wr_" + kt, "%iW", "%Wm1", "%tWm1", "%iw_" + kt, "%win_" + kt);
      out << "            %ok_" << kt << " = spirv.LogicalAnd %v_dhin, %win_" << kt << " : i1\n"
          << "            %el_" << kt << " = spirv.IAdd %v_rb, %iw_" << kt << " : i32\n";
      emit_fwd_elem(kt, false, "%ok_" + kt, "%el_" + kt, "%hv_" + kt);
      out << "            %hu_" << kt << " = spirv.UConvert %hv_" << kt << " : i16 to i32\n";
    }
    out << "            %hgs1 = spirv.ShiftLeftLogical %hu_hg1, %c16 : i32, i32\n"
        << "            %hgs3 = spirv.ShiftLeftLogical %hu_hg3, %c16 : i32, i32\n"
        << "            %hgp01 = spirv.BitwiseOr %hu_hg0, %hgs1 : i32\n"
        << "            %hgp23 = spirv.BitwiseOr %hu_hg2, %hgs3 : i32\n"
        << "            %hgvec = spirv.CompositeConstruct %hgp01, %hgp23 : (i32, i32) -> vector<2xi32>\n"
        << "            %hgdp = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b209::kSbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %hgdp, %hgvec : vector<2xi32>\n"
        << "            spirv.Branch ^fv4h_d\n"
        << "          ^fv4h_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^fv4_td\n"
        << "        ^fv4_td:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^fwd_d\n"
        << "      ^fwd_sc:\n"
        << "        %s_ow = spirv.UMod %gidx, %oW : i32\n"
        << "        %s_t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "        %s_oh = spirv.UMod %s_t0, %oH : i32\n"
        << "        %s_t1 = spirv.UDiv %s_t0, %oH : i32\n"
        << "        %s_od = spirv.UMod %s_t1, %oD : i32\n"
        << "        %s_nc = spirv.UDiv %s_t1, %oD : i32\n"
        << "        %s_dr = spirv.ISub %s_od, %pF : i32\n"
        << "        %s_hr = spirv.ISub %s_oh, %pT : i32\n"
        << "        %s_wr = spirv.ISub %s_ow, %pL : i32\n";
    emit_map_axis("sd", "%s_dr", "%iD", "%Dm1", "%tDm1", "%s_id", "%s_din");
    emit_map_axis("sh", "%s_hr", "%iH", "%Hm1", "%tHm1", "%s_ih", "%s_hin");
    emit_map_axis("sw", "%s_wr", "%iW", "%Wm1", "%tWm1", "%s_iw", "%s_win");
    out << "        %s_in0 = spirv.LogicalAnd %s_din, %s_hin : i1\n"
        << "        %s_in = spirv.LogicalAnd %s_in0, %s_win : i1\n"
        << "        %s_ip = spirv.IMul %s_nc, %iDHW : i32\n"
        << "        %s_dp0 = spirv.IMul %s_id, %iHW : i32\n"
        << "        %s_hp0 = spirv.IMul %s_ih, %iW : i32\n"
        << "        %s_b0 = spirv.IAdd %s_ip, %s_dp0 : i32\n"
        << "        %s_b1 = spirv.IAdd %s_b0, %s_hp0 : i32\n"
        << "        %s_el = spirv.IAdd %s_b1, %s_iw : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^fsc_f32, ^fsc_16\n"
        << "        ^fsc_f32:\n";
    emit_fwd_elem("sf", true, "%s_in", "%s_el", "%sfv");
    out << "          %sfdp = spirv.AccessChain %b0_f32[%c0, %gidx] : " << b209::kSbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "          spirv.Store \"StorageBuffer\" %sfdp, %sfv : f32\n"
        << "          spirv.Branch ^fsc_td\n"
        << "        ^fsc_16:\n";
    emit_fwd_elem("sh", false, "%s_in", "%s_el", "%shv");
    out << "          %shdp = spirv.AccessChain %b0_i16[%c0, %gidx] : " << b209::kSbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "          spirv.Store \"StorageBuffer\" %shdp, %shv : i16\n"
        << "          spirv.Branch ^fsc_td\n"
        << "        ^fsc_td:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^fwd_d\n"
        << "      ^fwd_d:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  } else {
    // =========================================================================
    // Pad3d Backward (0 atomics, ZERO-conversion raw 16b/32b interior bypass +
    // compact m=0..3 boundary loop cutting ISA from 51 KB to ~18 KB!)
    // =========================================================================
    out << "      %oDm1 = spirv.ISub %oD, %c1 : i32\n"
        << "      %oHm1 = spirv.ISub %oH, %c1 : i32\n"
        << "      %oWm1 = spirv.ISub %oW, %c1 : i32\n";

    auto emit_ref_cands = [&](const std::string& t, const std::string& ix, const char* p,
                              const char* iS, const char* m1, const char* tm1, const char* oS,
                              const std::string& o0) {
      out << "          %ip_" << t << " = spirv.IAdd " << iS << ", " << p << " : i32\n"
          << "          %o0a_" << t << " = spirv.SGreaterThanEqual " << o0 << ", %c0 : i32\n"
          << "          %o0b_" << t << " = spirv.SLessThan " << o0 << ", " << oS << " : i32\n"
          << "          %v0_" << t << " = spirv.LogicalAnd %o0a_" << t << ", %o0b_" << t
          << " : i1\n"
          << "          %o1_" << t << " = spirv.ISub " << p << ", " << ix << " : i32\n"
          << "          %gt0_" << t << " = spirv.SGreaterThan " << ix << ", %c0 : i32\n"
          << "          %ltp_" << t << " = spirv.SLessThan %o1_" << t << ", " << p << " : i32\n"
          << "          %o1a_" << t << " = spirv.SGreaterThanEqual %o1_" << t << ", %c0 : i32\n"
          << "          %o1b_" << t << " = spirv.SLessThan %o1_" << t << ", " << oS << " : i32\n"
          << "          %p0_" << t << " = spirv.LogicalAnd %gt0_" << t << ", %ltp_" << t
          << " : i1\n"
          << "          %p1_" << t << " = spirv.LogicalAnd %o1a_" << t << ", %o1b_" << t
          << " : i1\n"
          << "          %v1_" << t << " = spirv.LogicalAnd %p0_" << t << ", %p1_" << t << " : i1\n"
          << "          %o20_" << t << " = spirv.ISub " << tm1 << ", " << ix << " : i32\n"
          << "          %o2_" << t << " = spirv.IAdd %o20_" << t << ", " << p << " : i32\n"
          << "          %ltm_" << t << " = spirv.SLessThan " << ix << ", " << m1 << " : i32\n"
          << "          %gep_" << t << " = spirv.SGreaterThanEqual %o2_" << t << ", %ip_" << t
          << " : i32\n"
          << "          %o2a_" << t << " = spirv.SGreaterThanEqual %o2_" << t << ", %c0 : i32\n"
          << "          %o2b_" << t << " = spirv.SLessThan %o2_" << t << ", " << oS << " : i32\n"
          << "          %q0_" << t << " = spirv.LogicalAnd %ltm_" << t << ", %gep_" << t
          << " : i1\n"
          << "          %q1_" << t << " = spirv.LogicalAnd %o2a_" << t << ", %o2b_" << t
          << " : i1\n"
          << "          %v2_" << t << " = spirv.LogicalAnd %q0_" << t << ", %q1_" << t << " : i1\n";
    };

    auto emit_rep_rng = [&](const std::string& t, const std::string& ix, const char* m1,
                            const std::string& o0, const char* om1, const std::string& out_lo,
                            const std::string& out_hi) {
      out << "          %z_" << t << " = spirv.IEqual " << ix << ", %c0 : i32\n"
          << "          %m_" << t << " = spirv.IEqual " << ix << ", " << m1 << " : i32\n"
          << "          %lr_" << t << " = spirv.Select %z_" << t << ", %c0, " << o0 << " : i1, i32\n"
          << "          %hr_" << t << " = spirv.Select %m_" << t << ", " << om1 << ", " << o0
          << " : i1, i32\n"
          << "          %lc_" << t << " = spirv.SLessThan %lr_" << t << ", %c0 : i32\n"
          << "          " << out_lo << " = spirv.Select %lc_" << t << ", %c0, %lr_" << t
          << " : i1, i32\n"
          << "          %hc_" << t << " = spirv.SGreaterThan %hr_" << t << ", " << om1 << " : i32\n"
          << "          " << out_hi << " = spirv.Select %hc_" << t << ", " << om1 << ", %hr_" << t
          << " : i1, i32\n";
    };

    auto emit_bwd_one = [&](const std::string& tag, int dt_m, const std::string& op_ssa,
                            const std::string& id_ssa, const std::string& ih_ssa,
                            const std::string& iw_ssa, const std::string& od0_ssa,
                            const std::string& oh0_ssa, const std::string& ow0_ssa,
                            const std::string& out_f) {
      out << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %is_const, ^bc_" << tag << ", ^bnc_" << tag << "\n"
          << "          ^bc_" << tag << ":\n"
          << "            %cd0_" << tag << " = spirv.SGreaterThanEqual " << od0_ssa << ", %c0 : i32\n"
          << "            %cd1_" << tag << " = spirv.SLessThan " << od0_ssa << ", %oD : i32\n"
          << "            %ch0_" << tag << " = spirv.SGreaterThanEqual " << oh0_ssa << ", %c0 : i32\n"
          << "            %ch1_" << tag << " = spirv.SLessThan " << oh0_ssa << ", %oH : i32\n"
          << "            %cw0_" << tag << " = spirv.SGreaterThanEqual " << ow0_ssa << ", %c0 : i32\n"
          << "            %cw1_" << tag << " = spirv.SLessThan " << ow0_ssa << ", %oW : i32\n"
          << "            %cd_" << tag << " = spirv.LogicalAnd %cd0_" << tag << ", %cd1_" << tag
          << " : i1\n"
          << "            %ch_" << tag << " = spirv.LogicalAnd %ch0_" << tag << ", %ch1_" << tag
          << " : i1\n"
          << "            %cw_" << tag << " = spirv.LogicalAnd %cw0_" << tag << ", %cw1_" << tag
          << " : i1\n"
          << "            %cdh_" << tag << " = spirv.LogicalAnd %cd_" << tag << ", %ch_" << tag
          << " : i1\n"
          << "            %cin_" << tag << " = spirv.LogicalAnd %cdh_" << tag << ", %cw_" << tag
          << " : i1\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %cin_" << tag << ", ^bcl_" << tag << ", ^bcd_"
          << tag << "\n"
          << "            ^bcl_" << tag << ":\n"
          << "              %cdp_" << tag << " = spirv.IMul " << od0_ssa << ", %oHW : i32\n"
          << "              %chp_" << tag << " = spirv.IMul " << oh0_ssa << ", %oW : i32\n"
          << "              %cb0_" << tag << " = spirv.IAdd " << op_ssa << ", %cdp_" << tag
          << " : i32\n"
          << "              %cb1_" << tag << " = spirv.IAdd %cb0_" << tag << ", %chp_" << tag
          << " : i32\n"
          << "              %coi_" << tag << " = spirv.IAdd %cb1_" << tag << ", " << ow0_ssa
          << " : i32\n";
      b209::emit_load_f32(out, "bc_" + tag, dt_m, "%b1_f32", "%b1_i16", "%coi_" + tag,
                          "%cv_" + tag);
      out << "              spirv.Store \"Function\" %v_acc, %cv_" << tag << " : f32\n"
          << "              spirv.Branch ^bcd_" << tag << "\n"
          << "            ^bcd_" << tag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^bd_" << tag << "\n"
          << "          ^bnc_" << tag << ":\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %is_ref, ^br_" << tag << ", ^bp_" << tag << "\n"
          << "            ^br_" << tag << ":\n";
      emit_ref_cands("rd_" + tag, id_ssa, "%pF", "%iD", "%Dm1", "%tDm1", "%oD", od0_ssa);
      emit_ref_cands("rh_" + tag, ih_ssa, "%pT", "%iH", "%Hm1", "%tHm1", "%oH", oh0_ssa);
      emit_ref_cands("rw_" + tag, iw_ssa, "%pL", "%iW", "%Wm1", "%tWm1", "%oW", ow0_ssa);
      out << "              %rd12_" << tag << " = spirv.LogicalOr %v1_rd_" << tag << ", %v2_rd_"
          << tag << " : i1\n"
          << "              %rh12_" << tag << " = spirv.LogicalOr %v1_rh_" << tag << ", %v2_rh_"
          << tag << " : i1\n"
          << "              %rw12_" << tag << " = spirv.LogicalOr %v1_rw_" << tag << ", %v2_rw_"
          << tag << " : i1\n"
          << "              %ra12_" << tag << " = spirv.LogicalOr %rd12_" << tag << ", %rh12_"
          << tag << " : i1\n"
          << "              %rany_" << tag << " = spirv.LogicalOr %ra12_" << tag << ", %rw12_"
          << tag << " : i1\n"
          << "              %rnoref_" << tag << " = spirv.LogicalNot %rany_" << tag << " : i1\n"
          << "              %rv0dh_" << tag << " = spirv.LogicalAnd %v0_rd_" << tag << ", %v0_rh_"
          << tag << " : i1\n"
          << "              %rv0all_" << tag << " = spirv.LogicalAnd %rv0dh_" << tag << ", %v0_rw_"
          << tag << " : i1\n"
          << "              %rfast_" << tag << " = spirv.LogicalAnd %rnoref_" << tag
          << ", %rv0all_" << tag << " : i1\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %rfast_" << tag << ", ^brf_" << tag << ", ^brg_"
          << tag << "\n"
          << "              ^brf_" << tag << ":\n"
          << "                %rf_dp_" << tag << " = spirv.IMul " << od0_ssa << ", %oHW : i32\n"
          << "                %rf_hp_" << tag << " = spirv.IMul " << oh0_ssa << ", %oW : i32\n"
          << "                %rf_b0_" << tag << " = spirv.IAdd " << op_ssa << ", %rf_dp_" << tag
          << " : i32\n"
          << "                %rf_b1_" << tag << " = spirv.IAdd %rf_b0_" << tag << ", %rf_hp_"
          << tag << " : i32\n"
          << "                %rf_oi_" << tag << " = spirv.IAdd %rf_b1_" << tag << ", " << ow0_ssa
          << " : i32\n";
      b209::emit_load_f32(out, "rf_" + tag, dt_m, "%b1_f32", "%b1_i16", "%rf_oi_" + tag,
                          "%rfv_" + tag);
      out << "                spirv.Store \"Function\" %v_acc, %rfv_" << tag << " : f32\n"
          << "                spirv.Branch ^brd_" << tag << "\n"
          << "              ^brg_" << tag << ":\n"
          << "                spirv.Store \"Function\" %v_k, %c0 : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^rkh_" << tag << "\n"
          << "                ^rkh_" << tag << ":\n"
          << "                  %rk_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                  %rklt_" << tag << " = spirv.SLessThan %rk_" << tag << ", %c3 : i32\n"
          << "                  spirv.BranchConditional %rklt_" << tag << ", ^rkb_" << tag << ", ^rke_"
          << tag << "\n"
          << "                ^rkb_" << tag << ":\n"
          << "                  %rk0_" << tag << " = spirv.IEqual %rk_" << tag << ", %c0 : i32\n"
          << "                  %rk1_" << tag << " = spirv.IEqual %rk_" << tag << ", %c1 : i32\n"
          << "                  %rod12_" << tag << " = spirv.Select %rk1_" << tag << ", %o1_rd_"
          << tag << ", %o2_rd_" << tag << " : i1, i32\n"
          << "                  %rod_" << tag << " = spirv.Select %rk0_" << tag << ", " << od0_ssa
          << ", %rod12_" << tag << " : i1, i32\n"
          << "                  %rdv12_" << tag << " = spirv.Select %rk1_" << tag << ", %v1_rd_"
          << tag << ", %v2_rd_" << tag << " : i1, i1\n"
          << "                  %rdv_" << tag << " = spirv.Select %rk0_" << tag << ", %v0_rd_"
          << tag << ", %rdv12_" << tag << " : i1, i1\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %rdv_" << tag << ", ^rdg_" << tag
          << ", ^rde_" << tag << "\n"
          << "                  ^rdg_" << tag << ":\n"
          << "                    %rdp_" << tag << " = spirv.IMul %rod_" << tag << ", %oHW : i32\n"
          << "                    %rdb_" << tag << " = spirv.IAdd " << op_ssa << ", %rdp_" << tag
          << " : i32\n"
          << "                    spirv.Store \"Function\" %v_i, %c0 : i32\n"
          << "                    spirv.mlir.loop {\n"
          << "                      spirv.Branch ^rih_" << tag << "\n"
          << "                    ^rih_" << tag << ":\n"
          << "                      %ri_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                      %rilt_" << tag << " = spirv.SLessThan %ri_" << tag
          << ", %c3 : i32\n"
          << "                      spirv.BranchConditional %rilt_" << tag << ", ^rib_" << tag
          << ", ^rie_" << tag << "\n"
          << "                    ^rib_" << tag << ":\n"
          << "                      %ri0_" << tag << " = spirv.IEqual %ri_" << tag << ", %c0 : i32\n"
          << "                      %ri1_" << tag << " = spirv.IEqual %ri_" << tag << ", %c1 : i32\n"
          << "                      %roh12_" << tag << " = spirv.Select %ri1_" << tag << ", %o1_rh_"
          << tag << ", %o2_rh_" << tag << " : i1, i32\n"
          << "                      %roh_" << tag << " = spirv.Select %ri0_" << tag << ", " << oh0_ssa
          << ", %roh12_" << tag << " : i1, i32\n"
          << "                      %rhv12_" << tag << " = spirv.Select %ri1_" << tag << ", %v1_rh_"
          << tag << ", %v2_rh_" << tag << " : i1, i1\n"
          << "                      %rhv_" << tag << " = spirv.Select %ri0_" << tag << ", %v0_rh_"
          << tag << ", %rhv12_" << tag << " : i1, i1\n"
          << "                      spirv.mlir.selection {\n"
          << "                        spirv.BranchConditional %rhv_" << tag << ", ^rhg_" << tag
          << ", ^rhe_" << tag << "\n"
          << "                      ^rhg_" << tag << ":\n"
          << "                        %rhp_" << tag << " = spirv.IMul %roh_" << tag
          << ", %oW : i32\n"
          << "                        %rrb_" << tag << " = spirv.IAdd %rdb_" << tag << ", %rhp_"
          << tag << " : i32\n"
          << "                        spirv.Store \"Function\" %v_j, %c0 : i32\n"
          << "                        spirv.mlir.loop {\n"
          << "                          spirv.Branch ^rjh_" << tag << "\n"
          << "                        ^rjh_" << tag << ":\n"
          << "                          %rj_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                          %rjlt_" << tag << " = spirv.SLessThan %rj_" << tag
          << ", %c3 : i32\n"
          << "                          spirv.BranchConditional %rjlt_" << tag << ", ^rjb_" << tag
          << ", ^rje_" << tag << "\n"
          << "                        ^rjb_" << tag << ":\n"
          << "                          %rj0_" << tag << " = spirv.IEqual %rj_" << tag
          << ", %c0 : i32\n"
          << "                          %rj1_" << tag << " = spirv.IEqual %rj_" << tag
          << ", %c1 : i32\n"
          << "                          %row12_" << tag << " = spirv.Select %rj1_" << tag
          << ", %o1_rw_" << tag << ", %o2_rw_" << tag << " : i1, i32\n"
          << "                          %row_" << tag << " = spirv.Select %rj0_" << tag << ", "
          << ow0_ssa << ", %row12_" << tag << " : i1, i32\n"
          << "                          %rwv12_" << tag << " = spirv.Select %rj1_" << tag
          << ", %v1_rw_" << tag << ", %v2_rw_" << tag << " : i1, i1\n"
          << "                          %rwv_" << tag << " = spirv.Select %rj0_" << tag
          << ", %v0_rw_" << tag << ", %rwv12_" << tag << " : i1, i1\n"
          << "                          spirv.mlir.selection {\n"
          << "                            spirv.BranchConditional %rwv_" << tag << ", ^rwg_" << tag
          << ", ^rwe_" << tag << "\n"
          << "                          ^rwg_" << tag << ":\n"
          << "                            %roi_" << tag << " = spirv.IAdd %rrb_" << tag << ", %row_"
          << tag << " : i32\n";
      b209::emit_load_f32(out, "rg_" + tag, dt_m, "%b1_f32", "%b1_i16", "%roi_" + tag,
                          "%rgo_" + tag);
      out << "                            %ra_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                            %ran_" << tag << " = spirv.FAdd %ra_" << tag << ", %rgo_"
          << tag << " : f32\n"
          << "                            spirv.Store \"Function\" %v_acc, %ran_" << tag << " : f32\n"
          << "                            spirv.Branch ^rwe_" << tag << "\n"
          << "                          ^rwe_" << tag << ":\n"
          << "                            spirv.mlir.merge\n"
          << "                          }\n"
          << "                          spirv.Branch ^rjc_" << tag << "\n"
          << "                        ^rjc_" << tag << ":\n"
          << "                          %rjn_" << tag << " = spirv.IAdd %rj_" << tag << ", %c1 : i32\n"
          << "                          spirv.Store \"Function\" %v_j, %rjn_" << tag << " : i32\n"
          << "                          spirv.Branch ^rjh_" << tag << "\n"
          << "                        ^rje_" << tag << ":\n"
          << "                          spirv.mlir.merge\n"
          << "                        }\n"
          << "                        spirv.Branch ^rhe_" << tag << "\n"
          << "                      ^rhe_" << tag << ":\n"
          << "                        spirv.mlir.merge\n"
          << "                      }\n"
          << "                      spirv.Branch ^ric_" << tag << "\n"
          << "                    ^ric_" << tag << ":\n"
          << "                      %rin_" << tag << " = spirv.IAdd %ri_" << tag << ", %c1 : i32\n"
          << "                      spirv.Store \"Function\" %v_i, %rin_" << tag << " : i32\n"
          << "                      spirv.Branch ^rih_" << tag << "\n"
          << "                    ^rie_" << tag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.Branch ^rde_" << tag << "\n"
          << "                  ^rde_" << tag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^rkc_" << tag << "\n"
          << "                ^rkc_" << tag << ":\n"
          << "                  %rkn_" << tag << " = spirv.IAdd %rk_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_k, %rkn_" << tag << " : i32\n"
          << "                  spirv.Branch ^rkh_" << tag << "\n"
          << "                ^rke_" << tag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^brd_" << tag << "\n"
          << "              ^brd_" << tag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^bncd_" << tag << "\n"
          << "            ^bp_" << tag << ":\n";
      emit_rep_rng("pd_" + tag, id_ssa, "%Dm1", od0_ssa, "%oDm1", "%pdl_" + tag, "%pdh_" + tag);
      emit_rep_rng("ph_" + tag, ih_ssa, "%Hm1", oh0_ssa, "%oHm1", "%phl_" + tag, "%phh_" + tag);
      emit_rep_rng("pw_" + tag, iw_ssa, "%Wm1", ow0_ssa, "%oWm1", "%pwl_" + tag, "%pwh_" + tag);
      out << "              %pd1_" << tag << " = spirv.IEqual %pdl_" << tag << ", %pdh_" << tag
          << " : i32\n"
          << "              %ph1_" << tag << " = spirv.IEqual %phl_" << tag << ", %phh_" << tag
          << " : i32\n"
          << "              %pw1_" << tag << " = spirv.IEqual %pwl_" << tag << ", %pwh_" << tag
          << " : i32\n"
          << "              %pdh1_" << tag << " = spirv.LogicalAnd %pd1_" << tag << ", %ph1_" << tag
          << " : i1\n"
          << "              %pfast_" << tag << " = spirv.LogicalAnd %pdh1_" << tag << ", %pw1_"
          << tag << " : i1\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %pfast_" << tag << ", ^bpf_" << tag << ", ^bpg_"
          << tag << "\n"
          << "              ^bpf_" << tag << ":\n"
          << "                %pf_dp_" << tag << " = spirv.IMul %pdl_" << tag << ", %oHW : i32\n"
          << "                %pf_hp_" << tag << " = spirv.IMul %phl_" << tag << ", %oW : i32\n"
          << "                %pf_b0_" << tag << " = spirv.IAdd " << op_ssa << ", %pf_dp_" << tag
          << " : i32\n"
          << "                %pf_b1_" << tag << " = spirv.IAdd %pf_b0_" << tag << ", %pf_hp_"
          << tag << " : i32\n"
          << "                %pf_oi_" << tag << " = spirv.IAdd %pf_b1_" << tag << ", %pwl_" << tag
          << " : i32\n";
      b209::emit_load_f32(out, "pf_" + tag, dt_m, "%b1_f32", "%b1_i16", "%pf_oi_" + tag,
                          "%pfv_" + tag);
      out << "                spirv.Store \"Function\" %v_acc, %pfv_" << tag << " : f32\n"
          << "                spirv.Branch ^bpd_" << tag << "\n"
          << "              ^bpg_" << tag << ":\n"
          << "                spirv.Store \"Function\" %v_k, %pdl_" << tag << " : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^pkh_" << tag << "\n"
          << "                ^pkh_" << tag << ":\n"
          << "                  %pk_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                  %pkle_" << tag << " = spirv.SLessThanEqual %pk_" << tag << ", %pdh_"
          << tag << " : i32\n"
          << "                  spirv.BranchConditional %pkle_" << tag << ", ^pkb_" << tag
          << ", ^pke_" << tag << "\n"
          << "                ^pkb_" << tag << ":\n"
          << "                  %pkdp_" << tag << " = spirv.IMul %pk_" << tag << ", %oHW : i32\n"
          << "                  %pkdb_" << tag << " = spirv.IAdd " << op_ssa << ", %pkdp_" << tag
          << " : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %phl_" << tag << " : i32\n"
          << "                  spirv.mlir.loop {\n"
          << "                    spirv.Branch ^pih_" << tag << "\n"
          << "                  ^pih_" << tag << ":\n"
          << "                    %pi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                    %pile_" << tag << " = spirv.SLessThanEqual %pi_" << tag
          << ", %phh_" << tag << " : i32\n"
          << "                    spirv.BranchConditional %pile_" << tag << ", ^pib_" << tag
          << ", ^pie_" << tag << "\n"
          << "                  ^pib_" << tag << ":\n"
          << "                    %pihp_" << tag << " = spirv.IMul %pi_" << tag << ", %oW : i32\n"
          << "                    %pirb_" << tag << " = spirv.IAdd %pkdb_" << tag << ", %pihp_"
          << tag << " : i32\n"
          << "                    spirv.Store \"Function\" %v_j, %pwl_" << tag << " : i32\n"
          << "                    spirv.mlir.loop {\n"
          << "                      spirv.Branch ^pjh_" << tag << "\n"
          << "                    ^pjh_" << tag << ":\n"
          << "                      %pj_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                      %pjle_" << tag << " = spirv.SLessThanEqual %pj_" << tag
          << ", %pwh_" << tag << " : i32\n"
          << "                      spirv.BranchConditional %pjle_" << tag << ", ^pjb_" << tag
          << ", ^pje_" << tag << "\n"
          << "                    ^pjb_" << tag << ":\n"
          << "                      %poi_" << tag << " = spirv.IAdd %pirb_" << tag << ", %pj_"
          << tag << " : i32\n";
      b209::emit_load_f32(out, "pg_" + tag, dt_m, "%b1_f32", "%b1_i16", "%poi_" + tag,
                          "%pgo_" + tag);
      out << "                      %pa_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                      %pan_" << tag << " = spirv.FAdd %pa_" << tag << ", %pgo_" << tag
          << " : f32\n"
          << "                      spirv.Store \"Function\" %v_acc, %pan_" << tag << " : f32\n"
          << "                      spirv.Branch ^pjc_" << tag << "\n"
          << "                    ^pjc_" << tag << ":\n"
          << "                      %pjn_" << tag << " = spirv.IAdd %pj_" << tag << ", %c1 : i32\n"
          << "                      spirv.Store \"Function\" %v_j, %pjn_" << tag << " : i32\n"
          << "                      spirv.Branch ^pjh_" << tag << "\n"
          << "                    ^pje_" << tag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.Branch ^pic_" << tag << "\n"
          << "                  ^pic_" << tag << ":\n"
          << "                    %pin_" << tag << " = spirv.IAdd %pi_" << tag << ", %c1 : i32\n"
          << "                    spirv.Store \"Function\" %v_i, %pin_" << tag << " : i32\n"
          << "                    spirv.Branch ^pih_" << tag << "\n"
          << "                  ^pie_" << tag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^pkc_" << tag << "\n"
          << "                ^pkc_" << tag << ":\n"
          << "                  %pkn_" << tag << " = spirv.IAdd %pk_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_k, %pkn_" << tag << " : i32\n"
          << "                  spirv.Branch ^pkh_" << tag << "\n"
          << "                ^pke_" << tag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^bpd_" << tag << "\n"
          << "              ^bpd_" << tag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^bncd_" << tag << "\n"
          << "            ^bncd_" << tag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^bd_" << tag << "\n"
          << "          ^bd_" << tag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          " << out_f << " = spirv.Load \"Function\" %v_acc : f32\n";
    };

    // Unified bwd vec4 interior fast path (raw zero-conversion 16b / 32b copy!)
    // + compact m=0..3 boundary loop per dtype!
    auto emit_bwd_dt = [&](const std::string& dt_tag, int dt_m) {
      out << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %is_v4, ^bv4_" << dt_tag << ", ^bsc_" << dt_tag
          << "\n"
          << "        ^bv4_" << dt_tag << ":\n"
          << "          %iW4_" << dt_tag << " = spirv.ShiftRightLogical %iW, %c2 : i32, i32\n"
          << "          %vw4_" << dt_tag << " = spirv.UMod %gidx, %iW4_" << dt_tag << " : i32\n"
          << "          %vt0_" << dt_tag << " = spirv.UDiv %gidx, %iW4_" << dt_tag << " : i32\n"
          << "          %vih_" << dt_tag << " = spirv.UMod %vt0_" << dt_tag << ", %iH : i32\n"
          << "          %vt1_" << dt_tag << " = spirv.UDiv %vt0_" << dt_tag << ", %iH : i32\n"
          << "          %vid_" << dt_tag << " = spirv.UMod %vt1_" << dt_tag << ", %iD : i32\n"
          << "          %vnc_" << dt_tag << " = spirv.UDiv %vt1_" << dt_tag << ", %iD : i32\n"
          << "          %viw0_" << dt_tag << " = spirv.ShiftLeftLogical %vw4_" << dt_tag
          << ", %c2 : i32, i32\n"
          << "          %vop_" << dt_tag << " = spirv.IMul %vnc_" << dt_tag << ", %oDHW : i32\n"
          << "          %vod0_" << dt_tag << " = spirv.IAdd %vid_" << dt_tag << ", %pF : i32\n"
          << "          %voh0_" << dt_tag << " = spirv.IAdd %vih_" << dt_tag << ", %pT : i32\n"
          << "          %vow0_" << dt_tag << " = spirv.IAdd %viw0_" << dt_tag << ", %pL : i32\n"
          << "          %viw3_" << dt_tag << " = spirv.IAdd %viw0_" << dt_tag << ", %c3 : i32\n"
          << "          %vow3_" << dt_tag << " = spirv.IAdd %vow0_" << dt_tag << ", %c3 : i32\n"
          << "          %pB_" << dt_tag << " = spirv.ISub %oD, %iD : i32\n"
          << "          %pB2_" << dt_tag << " = spirv.ISub %pB_" << dt_tag << ", %pF : i32\n"
          << "          %pBot_" << dt_tag << " = spirv.ISub %oH, %iH : i32\n"
          << "          %pBot2_" << dt_tag << " = spirv.ISub %pBot_" << dt_tag << ", %pT : i32\n"
          << "          %pR_" << dt_tag << " = spirv.ISub %oW, %iW : i32\n"
          << "          %pR2_" << dt_tag << " = spirv.ISub %pR_" << dt_tag << ", %pL : i32\n"
          << "          %d_hi_lim_" << dt_tag << " = spirv.ISub %Dm1, %pB2_" << dt_tag << " : i32\n"
          << "          %h_hi_lim_" << dt_tag << " = spirv.ISub %Hm1, %pBot2_" << dt_tag
          << " : i32\n"
          << "          %w_hi_lim_" << dt_tag << " = spirv.ISub %Wm1, %pR2_" << dt_tag << " : i32\n"
          << "          %d_lo_lim_" << dt_tag << " = spirv.Select %is_ref, %pF, %c0 : i1, i32\n"
          << "          %h_lo_lim_" << dt_tag << " = spirv.Select %is_ref, %pT, %c0 : i1, i32\n"
          << "          %w_lo_lim_" << dt_tag << " = spirv.Select %is_ref, %pL, %c0 : i1, i32\n"
          << "          %d_hi_e_" << dt_tag << " = spirv.Select %is_ref, %d_hi_lim_" << dt_tag
          << ", %Dm1 : i1, i32\n"
          << "          %h_hi_e_" << dt_tag << " = spirv.Select %is_ref, %h_hi_lim_" << dt_tag
          << ", %Hm1 : i1, i32\n"
          << "          %w_hi_e_" << dt_tag << " = spirv.Select %is_ref, %w_hi_lim_" << dt_tag
          << ", %Wm1 : i1, i32\n"
          << "          %fi_d0_" << dt_tag << " = spirv.SGreaterThan %vid_" << dt_tag
          << ", %d_lo_lim_" << dt_tag << " : i32\n"
          << "          %fi_d1_" << dt_tag << " = spirv.SLessThan %vid_" << dt_tag << ", %d_hi_e_"
          << dt_tag << " : i32\n"
          << "          %fi_h0_" << dt_tag << " = spirv.SGreaterThan %vih_" << dt_tag
          << ", %h_lo_lim_" << dt_tag << " : i32\n"
          << "          %fi_h1_" << dt_tag << " = spirv.SLessThan %vih_" << dt_tag << ", %h_hi_e_"
          << dt_tag << " : i32\n"
          << "          %fi_w0_" << dt_tag << " = spirv.SGreaterThan %viw0_" << dt_tag
          << ", %w_lo_lim_" << dt_tag << " : i32\n"
          << "          %fi_w1_" << dt_tag << " = spirv.SLessThan %viw3_" << dt_tag << ", %w_hi_e_"
          << dt_tag << " : i32\n"
          << "          %fi_od0_" << dt_tag << " = spirv.SGreaterThanEqual %vod0_" << dt_tag
          << ", %c0 : i32\n"
          << "          %fi_od1_" << dt_tag << " = spirv.SLessThan %vod0_" << dt_tag
          << ", %oD : i32\n"
          << "          %fi_oh0_" << dt_tag << " = spirv.SGreaterThanEqual %voh0_" << dt_tag
          << ", %c0 : i32\n"
          << "          %fi_oh1_" << dt_tag << " = spirv.SLessThan %voh0_" << dt_tag
          << ", %oH : i32\n"
          << "          %fi_ow0_" << dt_tag << " = spirv.SGreaterThanEqual %vow0_" << dt_tag
          << ", %c0 : i32\n"
          << "          %fi_ow1_" << dt_tag << " = spirv.SLessThan %vow3_" << dt_tag
          << ", %oW : i32\n"
          << "          %fi_o0_" << dt_tag << " = spirv.LogicalAnd %fi_od0_" << dt_tag << ", %fi_od1_"
          << dt_tag << " : i1\n"
          << "          %fi_o1_" << dt_tag << " = spirv.LogicalAnd %fi_oh0_" << dt_tag << ", %fi_oh1_"
          << dt_tag << " : i1\n"
          << "          %fi_o2_" << dt_tag << " = spirv.LogicalAnd %fi_ow0_" << dt_tag << ", %fi_ow1_"
          << dt_tag << " : i1\n"
          << "          %fi_o01_" << dt_tag << " = spirv.LogicalAnd %fi_o0_" << dt_tag << ", %fi_o1_"
          << dt_tag << " : i1\n"
          << "          %fi_oall_" << dt_tag << " = spirv.LogicalAnd %fi_o01_" << dt_tag
          << ", %fi_o2_" << dt_tag << " : i1\n"
          << "          %fi_i0_" << dt_tag << " = spirv.LogicalAnd %fi_d0_" << dt_tag << ", %fi_d1_"
          << dt_tag << " : i1\n"
          << "          %fi_i1_" << dt_tag << " = spirv.LogicalAnd %fi_h0_" << dt_tag << ", %fi_h1_"
          << dt_tag << " : i1\n"
          << "          %fi_i2_" << dt_tag << " = spirv.LogicalAnd %fi_w0_" << dt_tag << ", %fi_w1_"
          << dt_tag << " : i1\n"
          << "          %fi_i01_" << dt_tag << " = spirv.LogicalAnd %fi_i0_" << dt_tag << ", %fi_i1_"
          << dt_tag << " : i1\n"
          << "          %fi_iall_" << dt_tag << " = spirv.LogicalAnd %fi_i01_" << dt_tag
          << ", %fi_i2_" << dt_tag << " : i1\n"
          << "          %fi_ok_nr_" << dt_tag << " = spirv.LogicalOr %is_const, %fi_iall_" << dt_tag
          << " : i1\n"
          << "          %fi_fast_" << dt_tag << " = spirv.LogicalAnd %fi_oall_" << dt_tag
          << ", %fi_ok_nr_" << dt_tag << " : i1\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %fi_fast_" << dt_tag << ", ^bv4f_" << dt_tag
          << ", ^bv4g_" << dt_tag << "\n"
          // Zero-conversion raw 32b / raw 16b interior bypass!
          << "          ^bv4f_" << dt_tag << ":\n"
          << "            %bf_dp_" << dt_tag << " = spirv.IMul %vod0_" << dt_tag << ", %oHW : i32\n"
          << "            %bf_hp_" << dt_tag << " = spirv.IMul %voh0_" << dt_tag << ", %oW : i32\n"
          << "            %bf_b0_" << dt_tag << " = spirv.IAdd %vop_" << dt_tag << ", %bf_dp_"
          << dt_tag << " : i32\n"
          << "            %bf_b1_" << dt_tag << " = spirv.IAdd %bf_b0_" << dt_tag << ", %bf_hp_"
          << dt_tag << " : i32\n"
          << "            %bf_rb_" << dt_tag << " = spirv.IAdd %bf_b1_" << dt_tag << ", %vow0_"
          << dt_tag << " : i32\n";
      if (dt_m == 0) {
        for (int k = 0; k < 4; ++k) {
          out << "            %fel" << k << "_" << dt_tag << " = spirv.IAdd %bf_rb_" << dt_tag
              << ", %c" << k << " : i32\n"
              << "            %fp" << k << "_" << dt_tag << " = spirv.AccessChain %b1_f32[%c0, %fel"
              << k << "_" << dt_tag << "] : " << b209::kSbF32
              << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
              << "            %fv" << k << "_" << dt_tag << " = spirv.Load \"StorageBuffer\" %fp"
              << k << "_" << dt_tag << " : f32\n";
        }
        out << "            %v4o_" << dt_tag << " = spirv.CompositeConstruct %fv0_" << dt_tag
            << ", %fv1_" << dt_tag << ", %fv2_" << dt_tag << ", %fv3_" << dt_tag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "            %dpv_" << dt_tag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : "
            << b209::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dpv_" << dt_tag << ", %v4o_" << dt_tag
            << " : vector<4xf32>\n";
      } else {
        for (int k = 0; k < 4; ++k) {
          out << "            %hel" << k << "_" << dt_tag << " = spirv.IAdd %bf_rb_" << dt_tag
              << ", %c" << k << " : i32\n"
              << "            %hp" << k << "_" << dt_tag << " = spirv.AccessChain %b1_i16[%c0, %hel"
              << k << "_" << dt_tag << "] : " << b209::kSbI16
              << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
              << "            %hv" << k << "_" << dt_tag << " = spirv.Load \"StorageBuffer\" %hp"
              << k << "_" << dt_tag << " : i16\n"
              << "            %hu" << k << "_" << dt_tag << " = spirv.UConvert %hv" << k << "_"
              << dt_tag << " : i16 to i32\n";
        }
        out << "            %hs1_" << dt_tag << " = spirv.ShiftLeftLogical %hu1_" << dt_tag
            << ", %c16 : i32, i32\n"
            << "            %hs3_" << dt_tag << " = spirv.ShiftLeftLogical %hu3_" << dt_tag
            << ", %c16 : i32, i32\n"
            << "            %hp01_" << dt_tag << " = spirv.BitwiseOr %hu0_" << dt_tag << ", %hs1_"
            << dt_tag << " : i32\n"
            << "            %hp23_" << dt_tag << " = spirv.BitwiseOr %hu2_" << dt_tag << ", %hs3_"
            << dt_tag << " : i32\n"
            << "            %v2o_" << dt_tag << " = spirv.CompositeConstruct %hp01_" << dt_tag
            << ", %hp23_" << dt_tag << " : (i32, i32) -> vector<2xi32>\n"
            << "            %dpv_" << dt_tag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
            << b209::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dpv_" << dt_tag << ", %v2o_" << dt_tag
            << " : vector<2xi32>\n";
      }
      // Compact m=0..3 boundary loop (single copy of emit_bwd_one!)
      out << "            spirv.Branch ^bv4_st_" << dt_tag << "\n"
          << "          ^bv4g_" << dt_tag << ":\n"
          << "            %g4b_" << dt_tag << " = spirv.ShiftLeftLogical %gidx, %c2 : i32, i32\n"
          << "            spirv.Store \"Function\" %v_m, %c0 : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^bmh_" << dt_tag << "\n"
          << "            ^bmh_" << dt_tag << ":\n"
          << "              %bm_" << dt_tag << " = spirv.Load \"Function\" %v_m : i32\n"
          << "              %bmlt_" << dt_tag << " = spirv.SLessThan %bm_" << dt_tag << ", %c4 : i32\n"
          << "              spirv.BranchConditional %bmlt_" << dt_tag << ", ^bmb_" << dt_tag
          << ", ^bme_" << dt_tag << "\n"
          << "            ^bmb_" << dt_tag << ":\n"
          << "              %biw_" << dt_tag << " = spirv.IAdd %viw0_" << dt_tag << ", %bm_" << dt_tag
          << " : i32\n"
          << "              %bow_" << dt_tag << " = spirv.IAdd %vow0_" << dt_tag << ", %bm_" << dt_tag
          << " : i32\n";
      emit_bwd_one(dt_tag + "_bg", dt_m, "%vop_" + dt_tag, "%vid_" + dt_tag, "%vih_" + dt_tag,
                   "%biw_" + dt_tag, "%vod0_" + dt_tag, "%voh0_" + dt_tag, "%bow_" + dt_tag,
                   "%bgv_" + dt_tag);
      out << "              %bdp_" << dt_tag << " = spirv.IAdd %g4b_" << dt_tag << ", %bm_" << dt_tag
          << " : i32\n";
      b209::emit_store_f32(out, dt_tag + "_bg", dt_m, "%b0_f32", "%b0_i16", "%bdp_" + dt_tag,
                           "%bgv_" + dt_tag);
      out << "              spirv.Branch ^bmc_" << dt_tag << "\n"
          << "            ^bmc_" << dt_tag << ":\n"
          << "              %bmn_" << dt_tag << " = spirv.IAdd %bm_" << dt_tag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_m, %bmn_" << dt_tag << " : i32\n"
          << "              spirv.Branch ^bmh_" << dt_tag << "\n"
          << "            ^bme_" << dt_tag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^bv4_st_" << dt_tag << "\n"
          << "          ^bv4_st_" << dt_tag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          spirv.Branch ^bd_" << dt_tag << "\n"
          // ---- Bwd Scalar Path (bit7 == 0, arbitrary iW) ----
          << "        ^bsc_" << dt_tag << ":\n"
          << "          %siw_" << dt_tag << " = spirv.UMod %gidx, %iW : i32\n"
          << "          %st0_" << dt_tag << " = spirv.UDiv %gidx, %iW : i32\n"
          << "          %sih_" << dt_tag << " = spirv.UMod %st0_" << dt_tag << ", %iH : i32\n"
          << "          %st1_" << dt_tag << " = spirv.UDiv %st0_" << dt_tag << ", %iH : i32\n"
          << "          %sid_" << dt_tag << " = spirv.UMod %st1_" << dt_tag << ", %iD : i32\n"
          << "          %snc_" << dt_tag << " = spirv.UDiv %st1_" << dt_tag << ", %iD : i32\n"
          << "          %sop_" << dt_tag << " = spirv.IMul %snc_" << dt_tag << ", %oDHW : i32\n"
          << "          %sod0_" << dt_tag << " = spirv.IAdd %sid_" << dt_tag << ", %pF : i32\n"
          << "          %soh0_" << dt_tag << " = spirv.IAdd %sih_" << dt_tag << ", %pT : i32\n"
          << "          %sow0_" << dt_tag << " = spirv.IAdd %siw_" << dt_tag << ", %pL : i32\n";
      emit_bwd_one(dt_tag + "_sc", dt_m, "%sop_" + dt_tag, "%sid_" + dt_tag, "%sih_" + dt_tag,
                   "%siw_" + dt_tag, "%sod0_" + dt_tag, "%soh0_" + dt_tag, "%sow0_" + dt_tag,
                   "%sv_" + dt_tag);
      b209::emit_store_f32(out, dt_tag + "_sc", dt_m, "%b0_f32", "%b0_i16", "%gidx",
                           "%sv_" + dt_tag);
      out << "          spirv.Branch ^bd_" << dt_tag << "\n"
          << "        ^bd_" << dt_tag << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    };

    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %dt_f32, ^b_f32, ^b_16\n"
        << "      ^b_f32:\n";
    emit_bwd_dt("f32", 0);
    out << "        spirv.Branch ^b_td\n"
        << "      ^b_16:\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_bf, ^b_bf16, ^b_f16\n"
        << "        ^b_bf16:\n";
    emit_bwd_dt("bf16", 1);
    out << "          spirv.Branch ^b_16d\n"
        << "        ^b_f16:\n";
    emit_bwd_dt("f16", 2);
    out << "          spirv.Branch ^b_16d\n"
        << "        ^b_16d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^b_td\n"
        << "      ^b_td:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  }

  out << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v2i, @arg1_f32, @arg1_i16, "
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels 5 & 6: metaflux_general_max_unpool_{fwd,bwd} (retires general-pool2d modes 21/22)
//   7 params = 3 SSBO + 4 PushConstant = 16 B, 0 B LDS, 0 atomics, 0 Float64
//   arg0 (W): dst (out [pre-zeroed] in fwd, grad_in in bwd)
//   arg1 (R): src (in in fwd, grad_out in bwd)
//   arg2 (R): indices (i64 pairs [lo, hi])
//   arg3 (PC): total_items (scalar: NC*iPlane; vec4 bit7: NC*(iPlane/4), requires iPlane%4==0)
//   arg4 (PC): flags (bits[1:0]=dt 0:f32 1:bf16 2:f16, bit7=vec4_fast)
//   arg5 (PC): iPlane (iW / iH*iW / iD*iH*iW)
//   arg6 (PC): oPlane (oW / oH*oW / oD*oH*oW)
// =============================================================================
std::string build_b209_max_unpool_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b209::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b209::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b209::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b209::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b209::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b209::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b209::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b209::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b209::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b209::kSbV4I32 << "\n";
  for (std::size_t i = 3U; i < 7U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b209::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  if (is_bwd) {
    out << "    %v_f = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_h = spirv.Variable : !spirv.ptr<i16, Function>\n";
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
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
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b209::kSbF32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b209::kSbV4F32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b209::kSbI16 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b209::kSbV2I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b209::kSbF32 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b209::kSbV4F32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b209::kSbI16 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b209::kSbV2I32 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b209::kSbV2I32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b209::kSbV4I32 << "\n";
  const char* const sn[4] = {"total_items", "flags", "iPlane", "oPlane"};
  for (std::size_t si = 0U; si < 4U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (3U + si) << " : " << b209::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b209::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %g_ok = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %g_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %v4_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %v4_b = spirv.BitwiseAnd %v4_sh, %c1 : i32\n"
      << "      %is_v4 = spirv.INotEqual %v4_b, %c0 : i32\n"
      << "      %ip_z = spirv.IEqual %iPlane, %c0 : i32\n"
      << "      %ip_s = spirv.Select %ip_z, %c1, %iPlane : i1, i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_v4, ^vec4, ^scalar\n"
      // ---- Fast Path (bit7 == 1, iPlane % 4 == 0): 4 elems/thread, 1 UDiv, 16B v4i idx,
      //      single %all_ok check -> straight-line 4-op VMEM clause (4x MLP)! ----
      << "      ^vec4:\n"
      << "        %ip4_0 = spirv.ShiftRightLogical %ip_s, %c2 : i32, i32\n"
      << "        %ip4_z = spirv.IEqual %ip4_0, %c0 : i32\n"
      << "        %ip4 = spirv.Select %ip4_z, %c1, %ip4_0 : i1, i32\n"
      << "        %v_ch = spirv.UDiv %gidx, %ip4 : i32\n"
      << "        %v_ob = spirv.IMul %v_ch, %oPlane : i32\n"
      << "        %idx_a = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "        %idx_b = spirv.IAdd %idx_a, %c1 : i32\n"
      << "        %ip_a = spirv.AccessChain %b2_v4i[%c0, %idx_a] : " << b209::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "        %ip_b = spirv.AccessChain %b2_v4i[%c0, %idx_b] : " << b209::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "        %iv_a = spirv.Load \"StorageBuffer\" %ip_a : vector<4xi32>\n"
      << "        %iv_b = spirv.Load \"StorageBuffer\" %ip_b : vector<4xi32>\n"
      << "        %lo0 = spirv.CompositeExtract %iv_a[0 : i32] : vector<4xi32>\n"
      << "        %hi0 = spirv.CompositeExtract %iv_a[1 : i32] : vector<4xi32>\n"
      << "        %lo1 = spirv.CompositeExtract %iv_a[2 : i32] : vector<4xi32>\n"
      << "        %hi1 = spirv.CompositeExtract %iv_a[3 : i32] : vector<4xi32>\n"
      << "        %lo2 = spirv.CompositeExtract %iv_b[0 : i32] : vector<4xi32>\n"
      << "        %hi2 = spirv.CompositeExtract %iv_b[1 : i32] : vector<4xi32>\n"
      << "        %lo3 = spirv.CompositeExtract %iv_b[2 : i32] : vector<4xi32>\n"
      << "        %hi3 = spirv.CompositeExtract %iv_b[3 : i32] : vector<4xi32>\n";
  for (int k = 0; k < 4; ++k) {
    out << "        %h0_" << k << " = spirv.IEqual %hi" << k << ", %c0 : i32\n"
        << "        %lt_" << k << " = spirv.ULessThan %lo" << k << ", %oPlane : i32\n"
        << "        %ok_" << k << " = spirv.LogicalAnd %h0_" << k << ", %lt_" << k << " : i1\n"
        << "        %pos_" << k << " = spirv.IAdd %v_ob, %lo" << k << " : i32\n";
  }
  out << "        %ok01 = spirv.LogicalAnd %ok_0, %ok_1 : i1\n"
      << "        %ok23 = spirv.LogicalAnd %ok_2, %ok_3 : i1\n"
      << "        %all_ok = spirv.LogicalAnd %ok01, %ok23 : i1\n";

  if (!is_bwd) {
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^vf_f32, ^vf_16\n"
        << "        ^vf_f32:\n"
        << "          %spv = spirv.AccessChain %b1_v4f[%c0, %gidx] : " << b209::kSbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "          %sv4 = spirv.Load \"StorageBuffer\" %spv : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "          %fv" << k << " = spirv.CompositeExtract %sv4[" << k
          << " : i32] : vector<4xf32>\n";
    }
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %all_ok, ^vff_fast, ^vff_slow\n"
        << "          ^vff_fast:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            %fdp" << k << " = spirv.AccessChain %b0_f32[%c0, %pos_" << k
          << "] : " << b209::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %fdp" << k << ", %fv" << k << " : f32\n";
    }
    out << "            spirv.Branch ^vff_d\n"
        << "          ^vff_slow:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ok_" << k << ", ^fw" << k << ", ^fd" << k << "\n"
          << "            ^fw" << k << ":\n"
          << "              %dp" << k << " = spirv.AccessChain %b0_f32[%c0, %pos_" << k
          << "] : " << b209::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %dp" << k << ", %fv" << k << " : f32\n"
          << "              spirv.Branch ^fd" << k << "\n"
          << "            ^fd" << k << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    }
    out << "            spirv.Branch ^vff_d\n"
        << "          ^vff_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^vf_d\n"
        << "        ^vf_16:\n"
        << "          %sp2 = spirv.AccessChain %b1_v2i[%c0, %gidx] : " << b209::kSbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "          %sv2 = spirv.Load \"StorageBuffer\" %sp2 : vector<2xi32>\n"
        << "          %w01 = spirv.CompositeExtract %sv2[0 : i32] : vector<2xi32>\n"
        << "          %w23 = spirv.CompositeExtract %sv2[1 : i32] : vector<2xi32>\n"
        << "          %u0 = spirv.BitwiseAnd %w01, %c_ffff : i32\n"
        << "          %u1 = spirv.ShiftRightLogical %w01, %c16 : i32, i32\n"
        << "          %u2 = spirv.BitwiseAnd %w23, %c_ffff : i32\n"
        << "          %u3 = spirv.ShiftRightLogical %w23, %c16 : i32, i32\n";
    for (int k = 0; k < 4; ++k) {
      out << "          %hv" << k << " = spirv.UConvert %u" << k << " : i32 to i16\n";
    }
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %all_ok, ^vfh_fast, ^vfh_slow\n"
        << "          ^vfh_fast:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            %fhdp" << k << " = spirv.AccessChain %b0_i16[%c0, %pos_" << k
          << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %fhdp" << k << ", %hv" << k << " : i16\n";
    }
    out << "            spirv.Branch ^vfh_d\n"
        << "          ^vfh_slow:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ok_" << k << ", ^hw" << k << ", ^hd" << k << "\n"
          << "            ^hw" << k << ":\n"
          << "              %hdp" << k << " = spirv.AccessChain %b0_i16[%c0, %pos_" << k
          << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %hdp" << k << ", %hv" << k << " : i16\n"
          << "              spirv.Branch ^hd" << k << "\n"
          << "            ^hd" << k << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    }
    out << "            spirv.Branch ^vfh_d\n"
        << "          ^vfh_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^vf_d\n"
        << "        ^vf_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  } else {
    // Bwd vec4: %all_ok straight-line 4-load VMEM clause (4x MLP!) -> 16B v4f / 8B v2i store!
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^vb_f32, ^vb_16\n"
        << "        ^vb_f32:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %all_ok, ^vbf_fast, ^vbf_slow\n"
        << "          ^vbf_fast:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            %fsp" << k << " = spirv.AccessChain %b1_f32[%c0, %pos_" << k
          << "] : " << b209::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "            %frv" << k << " = spirv.Load \"StorageBuffer\" %fsp" << k << " : f32\n";
    }
    out << "            %fgv4 = spirv.CompositeConstruct %frv0, %frv1, %frv2, %frv3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            %fdp4 = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << b209::kSbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %fdp4, %fgv4 : vector<4xf32>\n"
        << "            spirv.Branch ^vbf_d\n"
        << "          ^vbf_slow:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            spirv.Store \"Function\" %v_f, %z_f : f32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ok_" << k << ", ^fr" << k << ", ^frd" << k << "\n"
          << "            ^fr" << k << ":\n"
          << "              %sp" << k << " = spirv.AccessChain %b1_f32[%c0, %pos_" << k
          << "] : " << b209::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "              %rv" << k << " = spirv.Load \"StorageBuffer\" %sp" << k << " : f32\n"
          << "              spirv.Store \"Function\" %v_f, %rv" << k << " : f32\n"
          << "              spirv.Branch ^frd" << k << "\n"
          << "            ^frd" << k << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %gf" << k << " = spirv.Load \"Function\" %v_f : f32\n";
    }
    out << "            %gv4 = spirv.CompositeConstruct %gf0, %gf1, %gf2, %gf3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            %dp4 = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << b209::kSbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %dp4, %gv4 : vector<4xf32>\n"
        << "            spirv.Branch ^vbf_d\n"
        << "          ^vbf_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^vb_d\n"
        << "        ^vb_16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %all_ok, ^vbh_fast, ^vbh_slow\n"
        << "          ^vbh_fast:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            %fhsp" << k << " = spirv.AccessChain %b1_i16[%c0, %pos_" << k
          << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            %fhrv" << k << " = spirv.Load \"StorageBuffer\" %fhsp" << k << " : i16\n";
    }
    for (int k = 0; k < 4; ++k) {
      out << "            %fgu" << k << " = spirv.UConvert %fhrv" << k << " : i16 to i32\n";
    }
    out << "            %fgs1 = spirv.ShiftLeftLogical %fgu1, %c16 : i32, i32\n"
        << "            %fgs3 = spirv.ShiftLeftLogical %fgu3, %c16 : i32, i32\n"
        << "            %fgp01 = spirv.BitwiseOr %fgu0, %fgs1 : i32\n"
        << "            %fgp23 = spirv.BitwiseOr %fgu2, %fgs3 : i32\n"
        << "            %fgv2 = spirv.CompositeConstruct %fgp01, %fgp23 : (i32, i32) -> vector<2xi32>\n"
        << "            %fdp2 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b209::kSbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %fdp2, %fgv2 : vector<2xi32>\n"
        << "            spirv.Branch ^vbh_d\n"
        << "          ^vbh_slow:\n";
    for (int k = 0; k < 4; ++k) {
      out << "            spirv.Store \"Function\" %v_h, %z_i16 : i16\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ok_" << k << ", ^hr" << k << ", ^hrd" << k << "\n"
          << "            ^hr" << k << ":\n"
          << "              %hsp" << k << " = spirv.AccessChain %b1_i16[%c0, %pos_" << k
          << "] : " << b209::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "              %hrv" << k << " = spirv.Load \"StorageBuffer\" %hsp" << k << " : i16\n"
          << "              spirv.Store \"Function\" %v_h, %hrv" << k << " : i16\n"
          << "              spirv.Branch ^hrd" << k << "\n"
          << "            ^hrd" << k << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %gh" << k << " = spirv.Load \"Function\" %v_h : i16\n"
          << "            %gu" << k << " = spirv.UConvert %gh" << k << " : i16 to i32\n";
    }
    out << "            %gs1 = spirv.ShiftLeftLogical %gu1, %c16 : i32, i32\n"
        << "            %gs3 = spirv.ShiftLeftLogical %gu3, %c16 : i32, i32\n"
        << "            %gp01 = spirv.BitwiseOr %gu0, %gs1 : i32\n"
        << "            %gp23 = spirv.BitwiseOr %gu2, %gs3 : i32\n"
        << "            %gv2 = spirv.CompositeConstruct %gp01, %gp23 : (i32, i32) -> vector<2xi32>\n"
        << "            %dp2 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b209::kSbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %dp2, %gv2 : vector<2xi32>\n"
        << "            spirv.Branch ^vbh_d\n"
        << "          ^vbh_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^vb_d\n"
        << "        ^vb_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }

  out << "        spirv.Branch ^mode_d\n"
      << "      ^scalar:\n"
      << "        %s_ch = spirv.UDiv %gidx, %ip_s : i32\n"
      << "        %s_ip = spirv.AccessChain %b2_v2i[%c0, %gidx] : " << b209::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "        %s_iv = spirv.Load \"StorageBuffer\" %s_ip : vector<2xi32>\n"
      << "        %s_lo = spirv.CompositeExtract %s_iv[0 : i32] : vector<2xi32>\n"
      << "        %s_hi = spirv.CompositeExtract %s_iv[1 : i32] : vector<2xi32>\n"
      << "        %s_h0 = spirv.IEqual %s_hi, %c0 : i32\n"
      << "        %s_lt = spirv.ULessThan %s_lo, %oPlane : i32\n"
      << "        %s_ok = spirv.LogicalAnd %s_h0, %s_lt : i1\n"
      << "        %s_ob = spirv.IMul %s_ch, %oPlane : i32\n"
      << "        %s_pos = spirv.IAdd %s_ob, %s_lo : i32\n";
  if (!is_bwd) {
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %s_ok, ^sf_wr, ^sf_sk\n"
        << "        ^sf_wr:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^sf_32, ^sf_16\n"
        << "          ^sf_32:\n"
        << "            %sf_sp = spirv.AccessChain %b1_f32[%c0, %gidx] : " << b209::kSbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %sf_v = spirv.Load \"StorageBuffer\" %sf_sp : f32\n"
        << "            %sf_dp = spirv.AccessChain %b0_f32[%c0, %s_pos] : " << b209::kSbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sf_dp, %sf_v : f32\n"
        << "            spirv.Branch ^sf_td\n"
        << "          ^sf_16:\n"
        << "            %sh_sp = spirv.AccessChain %b1_i16[%c0, %gidx] : " << b209::kSbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %sh_v = spirv.Load \"StorageBuffer\" %sh_sp : i16\n"
        << "            %sh_dp = spirv.AccessChain %b0_i16[%c0, %s_pos] : " << b209::kSbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sh_dp, %sh_v : i16\n"
        << "            spirv.Branch ^sf_td\n"
        << "          ^sf_td:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^sf_sk\n"
        << "        ^sf_sk:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  } else {
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^sb_32, ^sb_16\n"
        << "        ^sb_32:\n"
        << "          spirv.Store \"Function\" %v_f, %z_f : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %s_ok, ^sb32_r, ^sb32_d\n"
        << "          ^sb32_r:\n"
        << "            %sb32_sp = spirv.AccessChain %b1_f32[%c0, %s_pos] : " << b209::kSbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %sb32_v = spirv.Load \"StorageBuffer\" %sb32_sp : f32\n"
        << "            spirv.Store \"Function\" %v_f, %sb32_v : f32\n"
        << "            spirv.Branch ^sb32_d\n"
        << "          ^sb32_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %sb32_out = spirv.Load \"Function\" %v_f : f32\n"
        << "          %sb32_dp = spirv.AccessChain %b0_f32[%c0, %gidx] : " << b209::kSbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "          spirv.Store \"StorageBuffer\" %sb32_dp, %sb32_out : f32\n"
        << "          spirv.Branch ^sb_td\n"
        << "        ^sb_16:\n"
        << "          spirv.Store \"Function\" %v_h, %z_i16 : i16\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %s_ok, ^sb16_r, ^sb16_d\n"
        << "          ^sb16_r:\n"
        << "            %sb16_sp = spirv.AccessChain %b1_i16[%c0, %s_pos] : " << b209::kSbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %sb16_v = spirv.Load \"StorageBuffer\" %sb16_sp : i16\n"
        << "            spirv.Store \"Function\" %v_h, %sb16_v : i16\n"
        << "            spirv.Branch ^sb16_d\n"
        << "          ^sb16_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %sb16_out = spirv.Load \"Function\" %v_h : i16\n"
        << "          %sb16_dp = spirv.AccessChain %b0_i16[%c0, %gidx] : " << b209::kSbI16
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "          spirv.Store \"StorageBuffer\" %sb16_dp, %sb16_out : i16\n"
        << "          spirv.Branch ^sb_td\n"
        << "        ^sb_td:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }

  out << "        spirv.Branch ^mode_d\n"
      << "      ^mode_d:\n"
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
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v2i, "
      << "@arg1_f32, @arg1_v4f, @arg1_i16, @arg1_v2i, @arg2_v2i, @arg2_v4i, "
      << "@arg3, @arg4, @arg5, @arg6\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
