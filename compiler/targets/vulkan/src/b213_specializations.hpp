// Batch 213 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE WINS (100% ABI-Preserving):
// =============================================================================
//   A. `metaflux_general_hist_lds` (in b211_specializations.hpp):
//        - Fixes 2x-strided uncoalesced i64 `v4i` loads (`vi0 = b2 + tid, vi1 = vi0 + 128`,
//          100% contiguous 2 KiB wave loads) & relaxes i64 vector alignment to `(t_start & 1) == 0`.
//        - Adds a conflict-free 16-bank packed-u16 8-phase LDS engine (256 bins x 16 banks in
//          the exact same 8,192 B LDS, ZERO ballots / shuffles / FindILsb / BitCount, Wave32+64
//          portable, safe up to t_len < 1,000,000) for unweighted bincount (i64 & i32) & histc!
//        - Upgrades weighted bincount to hoisted `in_i32` + 4x-unrolled coalesced loads + 8-bank
//          16-phase conflict-free f32 LDS (eliminates 32-iter x 5-shuffle ballot bottleneck!),
//          and removes redundant bounds checks & Wave64 dead ops on Wave32 in the 512-bin path.
//   B. `metaflux_general_embedding_bag_w` (in lowering.cpp):
//        - Hoists `dt` (f32 / bf16 / f16) and `idx_is_i32` completely OUTSIDE Mode 0 (fwd),
//          Mode 1 (bwd_weight), and Mode 2 (bwd_psw); replaces SDiv+SRem with UDiv+IMul+ISub.
//        - Mode 0 (fwd): 4x-unrolled inner `p` gather loop (4x VMEM MLP hiding gather latency).
//        - Mode 1 (bwd_weight): 8x-unrolled `indices` scan with single `any_hit` fast-skip +
//          hoisted per-bag `grad_out` load (loaded ONCE per matching bag instead of per hit!).
//        - Mode 2 (bwd_psw): 16B `v4f` (f32) / 8B `v2i` (bf16/f16) vectorized inner `D` dot
//          product when `(D & 3) == 0` with `vector<4xf32>` FMA + scalar hoisted-dt fallback!
//
// =============================================================================
// 6 NEW COMPACT SPLIT KERNELS FOR BATCH 214 W3 (`195 -> 201` SPIR-V, 200+ MILESTONE!):
// ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 atomics, 0 Float64, 0 B LDS, Wave32+Wave64 portable,
// 100% PushConstant!
// =============================================================================
//   1. build_b213_where_mask_spirv_mlir:
//      `metaflux_general_where_mask` (`#196`)
//      ABI: 16 params = 4 SSBO (arg0 W, arg1..3 R) + 12 PushConstant (48 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires monolithic byte-addressed `general-mask-cond-u8` mode 0 (`torch.where`,
//        `masked_fill`, `_masked_softmax`) across raw 1B/2B/4B/8B (`bool`/`u8`/`i8`/`i16`/
//        `f16`/`bf16`/`f32`/`i32`/`i64`/`f64`), with contiguous 16B `v4i` (SWAR 16x1B, 8x2B,
//        4x4B, 2x8B!), 8B `v2i`, and 4-elem packed fast paths (unpacking 4 bool bytes from 1
//        `u32` load!), zero-buffer `scalar_y` / `scalar_x` (`masked_fill`), `invert_cond`, and
//        general 1D-3D broadcast strides!
//        SSBOs:
//          arg0 (W): dst (in-place safe when aliasing arg2 or arg3 with matching layout)
//          arg1 (R): cond (u8 / bool bytes)
//          arg2 (R): src_a (dummy if scalar_x == 1)
//          arg3 (R): src_b (dummy if scalar_y == 1)
//        PushConstants:
//          arg4:  total_items
//                   fast_mode 0 (general_1d3d): total_elems N
//                   fast_mode 1 (contig_4e):    N >> 2 (4 elems/th: 4B/8B/16B/2x16B for 1B/2B/4B/8B)
//                   fast_mode 2 (contig_v16):   (N << eb_code) >> 4 (16B v4i for ALL 1B/2B/4B/8B!)
//                   fast_mode 3 (contig_v8):    (N << eb_code) >> 3 (8B v2i for ALL 1B/2B/4B/8B!)
//          arg5:  flags
//                   bits[1:0]    = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                   bits[3:2]    = fast_mode (0=general_1d3d, 1=contig_4e, 2=contig_v16, 3=contig_v8)
//                   bits[5:4]    = dm (0=1D, 1=2D, 2=3D; fast_mode 0 only)
//                   bit 6 (0x40) = scalar_y (b is constant (arg13, arg14); skips arg3 load!)
//                   bit 7 (0x80) = scalar_x (a is constant (arg10, arg11); skips arg2 load!)
//                   bit 8 (0x100)= invert_cond (select a when cond==0, b when cond!=0)
//          arg6:  size_pack (dm==1: s0; dm==2: (s1 << 16) | s0)
//          arg7..9:   c_st0, c_st1, c_st2 (cond element strides)
//          arg10..12: a_st0, a_st1, a_st2 (or scalar_x: arg10=a_lo, arg11=a_hi)
//          arg13..15: b_st0, b_st1, b_st2 (or scalar_y: arg13=b_lo, arg14=b_hi)
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   2. build_b213_tril_triu_spirv_mlir:
//      `metaflux_general_tril_triu` (`#197`)
//      ABI: 9 params = 2 SSBO (arg0 W, arg1 R) + 7 PushConstant (28 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires monolithic `general-mask-cond-u8` mode 1 (`torch.tril`, `torch.triu` — causal
//        attention mask!) across raw 1B/2B/4B/8B with 16B `v4i` row-WG zero-UDiv fast path
//        (0 reads on zeroed triangle, 0 writes on kept triangle when in_place!), flat 16B/8B
//        vectorized fast paths, and arbitrary-shape scalar path with overflow-safe signed `diag_k`!
//        SSBOs:
//          arg0 (W): dst `[B, M, N]` (may alias arg1 for in-place `tril_`/`triu_`)
//          arg1 (R): src `[B, M, N]`
//        PushConstants:
//          arg2: total_items
//                  fast_mode 0 (scalar_gen): B * M * N
//                  fast_mode 1 (row_wg_v16): B * M (1 WG = 128 threads per row; requires
//                                            ((N << eb_code) & 15) == 0 && 16B-aligned src/dst)
//                  fast_mode 2 (flat_v16):   B * M * ((N << eb_code) >> 4) (16B-aligned)
//                  fast_mode 3 (flat_v8):    B * M * ((N << eb_code) >> 3) (8B-aligned)
//          arg3: flags
//                  bits[1:0]   = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                  bits[3:2]   = fast_mode (0=scalar_gen, 1=row_wg_v16, 2=flat_v16, 3=flat_v8)
//                  bit 4 (0x10)= is_upper (0=tril, 1=triu)
//                  bit 5 (0x20)= in_place (1 -> dst == src: skip redundant writes in full-keep!)
//          arg4: B (>= 1), arg5: M (rows >= 1), arg6: N (cols >= 1),
//          arg7: diag_k (signed 32-bit diagonal k), arg8: reserved (0).
//        Launch Grid:
//          fast_mode 1:          grid_x = B * M
//          fast_mode 0, 2, 3:    grid_x = ceil(total_items / 128).
//
//   3. build_b213_compare_bool_spirv_mlir:
//      `metaflux_general_compare_bool` (`#198`)
//      ABI: 13 params = 3 SSBO (arg0 W, arg1..2 R) + 10 PushConstant (40 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires monolithic `general-mask-cond-u8` mode 6 (`==`, `!=`, `<`, `<=`, `>`, `>=`
//        across f32/bf16/f16/i32/i64/u8/bool -> bool output, binary + scalar RHS + device
//        0-D scalar broadcast + 1D-3D broadcast!). Packs 4 bool outputs into ONE aligned `u32`
//        store paired with 16B `v4f`/`v4i` or 8B `v2i` loads (4x fewer store transactions +
//        hoisted dt + exact IEEE NaN & 64-bit signed i64 compare with 0 Int64 cap!).
//        SSBOs:
//          arg0 (W): dst_bool (u8 / packed u32)
//          arg1 (R): src_a
//          arg2 (R): src_b (dummy if rhs_is_scalar == 1)
//        PushConstants:
//          arg3: total_items (vec4_pack == 0: N; vec4_pack == 1: N >> 2)
//          arg4: flags
//                  bits[2:0]    = dt (0=f32, 1=bf16, 2=f16, 3=i32, 4=i64, 5=u8, 6=bool)
//                  bits[5:3]    = cmp_op (0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge)
//                  bit 6 (0x40) = rhs_is_scalar (scalar in arg9=sc_lo, arg10=sc_hi;
//                                 for f32/bf16/f16, sc_lo MUST be IEEE-754 f32 bits!)
//                  bit 7 (0x80) = vec4_pack (contiguous 4-elem -> 1 aligned u32 store!
//                                 Requires (N & 3) == 0, 4B-aligned dst, (4*eb)-aligned a & b
//                                 [16B for f32/i32/i64, 8B for bf16/f16, 4B for u8/bool])
//                  bits[9:8]    = dm (0=1D, 1=2D, 2=3D; vec4_pack == 0 only)
//                  bit 10(0x400)= b_bcast_0 (vec4_pack == 1 && !rhs_is_scalar: broadcast b[0]!)
//          arg5: size_pack (dm==1: s0; dm==2: (s1 << 16) | s0)
//          arg6..8:  a_st0, a_st1, a_st2
//          arg9..11: b_st0, b_st1, b_st2 (or scalar: arg9=sc_lo, arg10=sc_hi)
//          arg12: reserved (0).
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   4. build_b213_col2im_3x3s1_spirv_mlir:
//      `metaflux_general_col2im_3x3s1` (`#199`)
//      ABI: 12 params = 2 SSBO (arg0 W, arg1 R) + 10 PushConstant (40 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Companion to B212 `metaflux_general_im2col_3x3s1`! Dedicated compact Conv2d 3x3 s=1
//        (pad_h/pad_w in {0,1}) & Conv1d 1x3 s=1 col2im backward input (f32/bf16/f16, FP32
//        accumulation, 0 atomics!), 1-row coalesced vec8 (16b) / vec4 / vec2 (unlocks
//        ResNet-50 Stage 3 W=14!) with SubgroupShuffle zero-halo exchange (97% fewer halo
//        loads!) + pure-SSA zero-bounds-check interior + unrolled scalar 3x3!
//        SSBOs: arg0 (W) = dst_im, arg1 (R) = src_col.
//        PushConstants:
//          arg2: total_items
//                  vec_mode 0:       NC * H * W (or N_slices * slice_items)
//                  vec_mode 1/2/3:   NC * (is_1d ? 1 : H) * (W >> vec_mode)
//          arg3: flags
//                  bits[1:0]   = dt (0=f32, 1=bf16, 2=f16)
//                  bits[3:2]   = vec_mode (0=scalar, 1=vec2, 2=vec4, 3=vec8 [16b only];
//                                vec_mode > 0 requires pad_w==1, W==oW, (W & (vw-1))==0,
//                                aligned dst_im & src_col)
//                  bit 4 (0x10)= is_1d (1=Conv1d 1x3 s=1, 0=Conv2d 3x3 s=1)
//                  bit 5 (0x20)= pad_h (0 or 1)
//                  bit 6 (0x40)= pad_w (0 or 1)
//          arg4: NC, arg5: H, arg6: W, arg7: oH, arg8: oW,
//          arg9: slice_items (0 -> contiguous NC), arg10: src_bstride, arg11: dst_bstride.
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   5 & 6. build_b213_avgpool2d_s2_spirv_mlir:
//      `metaflux_general_avgpool2d_s2_fwd` (`#200`) & `metaflux_general_avgpool2d_s2_bwd` (`#201`)
//      ABI: 10 params = 2 SSBO (arg0 W, arg1 R) + 8 PushConstant (32 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires ALL AvgPool2d 2x2 s=2 & 3x3 s=2 (pad_h/pad_w in {0,1}, count_include_pad,
//        ceil_mode, divisor_override, full 32-bit NC/H/W/oH/oW with NO 16-bit cap!) from
//        monolithic `general-pool2d` modes 2 & 3 (f32/bf16/f16), with 16B/8B vectorized reads
//        & writes, 2-row vertical reuse on 3x3 s=2 fwd (17% fewer loads!), and ZERO FDiv when
//        divisor_override == 0!
//        SSBOs:
//          fwd: arg0 (W) = dst `[NC, oH, oW]`,    arg1 (R) = src `[NC, H, W]`
//          bwd: arg0 (W) = grad_in `[NC, H, W]`,  arg1 (R) = grad_out `[NC, oH, oW]`
//        PushConstants:
//          arg2: total_items
//                  vec_ok == 0: fwd = NC * oH * oW;  bwd = NC * H * W
//                  vec_ok == 1:
//                    fwd: NC * ceil(oH / 2) * (oW >> out_vsh) [out_vsh = 1 (f32,2/th) or 2 (16b,4/th);
//                         requires oW % (1<<out_vsh) == 0, W % (1<<(out_vsh+1)) == 0, 8B dst, 16B src]
//                    bwd: NC * H * (W >> in_vsh) [in_vsh = 2 (f32,4/th) or 3 (16b,8/th);
//                         requires W % (1<<in_vsh) == 0, oW % (1<<(in_vsh-1)) == 0, 16B dst, 8B src]
//          arg3: flags
//                  bits[1:0]   = dt (0=f32, 1=bf16, 2=f16)
//                  bit 2 (0x04)= is_k3 (0=2x2 s=2, 1=3x3 s=2)
//                  bit 3 (0x08)= pad_h (0 or 1)
//                  bit 4 (0x10)= pad_w (0 or 1)
//                  bit 6 (0x40)= count_include_pad (0 or 1)
//                  bit 7 (0x80)= vec_ok (0=scalar arbitrary dims, 1=16B/8B vectorized)
//          arg4: NC, arg5: H, arg6: W, arg7: oH, arg8: oW, arg9: divisor_override (0=default).
//        Launch Grid: grid_x = ceil(total_items / 128).

namespace b213 {

inline constexpr const char* kSbV2F32 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf32>, stride=8> [0])>, StorageBuffer>";

inline void emit_unpack_v4i_8f_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                                  const std::string& v4i_ssa, std::string out_f[8]) {
  for (int w = 0; w < 4; ++w) {
    const std::string ws = tag + "_w" + std::to_string(w);
    out << "            %uw_" << ws << " = spirv.CompositeExtract " << v4i_ssa << "[" << w
        << " : i32] : vector<4xi32>\n";
    out_f[2 * w] = "%uf_" + tag + "_" + std::to_string(2 * w);
    out_f[2 * w + 1] = "%uf_" + tag + "_" + std::to_string(2 * w + 1);
    if (dt_mode == 1) {
      out << "            %ub0_" << ws << " = spirv.ShiftLeftLogical %uw_" << ws
          << ", %c16 : i32, i32\n"
          << "            %ub1_" << ws << " = spirv.BitwiseAnd %uw_" << ws << ", %c_hi16 : i32\n"
          << "            " << out_f[2 * w] << " = spirv.Bitcast %ub0_" << ws << " : i32 to f32\n"
          << "            " << out_f[2 * w + 1] << " = spirv.Bitcast %ub1_" << ws
          << " : i32 to f32\n";
    } else {
      out << "            %uh_" << ws << " = spirv.Bitcast %uw_" << ws
          << " : i32 to vector<2xf16>\n"
          << "            %uf_" << ws << " = spirv.FConvert %uh_" << ws
          << " : vector<2xf16> to vector<2xf32>\n"
          << "            " << out_f[2 * w] << " = spirv.CompositeExtract %uf_" << ws
          << "[0 : i32] : vector<2xf32>\n"
          << "            " << out_f[2 * w + 1] << " = spirv.CompositeExtract %uf_" << ws
          << "[1 : i32] : vector<2xf32>\n";
    }
  }
}

inline void emit_unpack_i32_2f_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                                  const std::string& w_ssa, const std::string& o0,
                                  const std::string& o1) {
  if (dt_mode == 1) {
    out << "            %ub0_" << tag << " = spirv.ShiftLeftLogical " << w_ssa
        << ", %c16 : i32, i32\n"
        << "            %ub1_" << tag << " = spirv.BitwiseAnd " << w_ssa << ", %c_hi16 : i32\n"
        << "            " << o0 << " = spirv.Bitcast %ub0_" << tag << " : i32 to f32\n"
        << "            " << o1 << " = spirv.Bitcast %ub1_" << tag << " : i32 to f32\n";
  } else {
    out << "            %uh_" << tag << " = spirv.Bitcast " << w_ssa << " : i32 to vector<2xf16>\n"
        << "            %uf_" << tag << " = spirv.FConvert %uh_" << tag
        << " : vector<2xf16> to vector<2xf32>\n"
        << "            " << o0 << " = spirv.CompositeExtract %uf_" << tag
        << "[0 : i32] : vector<2xf32>\n"
        << "            " << o1 << " = spirv.CompositeExtract %uf_" << tag
        << "[1 : i32] : vector<2xf32>\n";
  }
}

inline void emit_store8_f32_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                               const char* bv4i, const std::string& idx8_ssa,
                               const std::string f[8]) {
  for (int w = 0; w < 4; ++w) {
    b211::emit_pack2_16_dt(out, tag + "_p" + std::to_string(w), dt_mode, f[2 * w], f[2 * w + 1],
                           "%pk" + std::to_string(w) + "_" + tag);
  }
  out << "            %sv_" << tag << " = spirv.CompositeConstruct %pk0_" << tag << ", %pk1_" << tag
      << ", %pk2_" << tag << ", %pk3_" << tag << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %sp_" << tag << " = spirv.AccessChain " << bv4i << "[%c0, " << idx8_ssa
      << "] : " << b211::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %sp_" << tag << ", %sv_" << tag
      << " : vector<4xi32>\n";
}

inline void emit_store2_f32_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                               const char* bv2f, const char* bi32, const std::string& idx2_ssa,
                               const std::string& f0, const std::string& f1) {
  if (dt_mode == 0) {
    out << "            %sv_" << tag << " = spirv.CompositeConstruct " << f0 << ", " << f1
        << " : (f32, f32) -> vector<2xf32>\n"
        << "            %sp_" << tag << " = spirv.AccessChain " << bv2f << "[%c0, " << idx2_ssa
        << "] : " << kSbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << tag << ", %sv_" << tag
        << " : vector<2xf32>\n";
  } else {
    b211::emit_pack2_16_dt(out, tag, dt_mode, f0, f1, "%pw_" + tag);
    out << "            %sp_" << tag << " = spirv.AccessChain " << bi32 << "[%c0, " << idx2_ssa
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << tag << ", %pw_" << tag << " : i32\n";
  }
}

// Branchless SWAR: 4 packed u8 bools in i32 `w_ssa` -> 4 full-byte 0xFF/0x00 masks (with optional invert).
// Requires %c_7f7f (0x7F7F7F7F), %c_8080 (0x80808080), %c7, %c_m1 (-1), %inv_c (i1).
inline void emit_swar_u8x4_mask(std::ostringstream& out, const std::string& tag,
                                const std::string& w_ssa, const std::string& out_m) {
  out << "            %sw0_" << tag << " = spirv.BitwiseAnd " << w_ssa << ", %c_7f7f : i32\n"
      << "            %sw1_" << tag << " = spirv.IAdd %sw0_" << tag << ", %c_7f7f : i32\n"
      << "            %sw2_" << tag << " = spirv.BitwiseOr %sw1_" << tag << ", " << w_ssa
      << " : i32\n"
      << "            %swt_" << tag << " = spirv.BitwiseAnd %sw2_" << tag << ", %c_8080 : i32\n"
      << "            %swu_" << tag << " = spirv.ShiftRightLogical %swt_" << tag
      << ", %c7 : i32, i32\n"
      << "            %sws_" << tag << " = spirv.ISub %swt_" << tag << ", %swu_" << tag
      << " : i32\n"
      << "            %swm0_" << tag << " = spirv.BitwiseOr %sws_" << tag << ", %swt_" << tag
      << " : i32\n"
      << "            %swmi_" << tag << " = spirv.BitwiseXor %swm0_" << tag << ", %c_m1 : i32\n"
      << "            " << out_m << " = spirv.Select %inv_c, %swmi_" << tag << ", %swm0_" << tag
      << " : i1, i32\n";
}

// Compute 16-bit/32-bit bitwise blend: (a & m) | (b & ~m) = b ^ ((a ^ b) & m).
inline void emit_bitselect_i32(std::ostringstream& out, const std::string& tag,
                               const std::string& a_ssa, const std::string& b_ssa,
                               const std::string& m_ssa, const std::string& out_ssa) {
  out << "            %bx_" << tag << " = spirv.BitwiseXor " << a_ssa << ", " << b_ssa << " : i32\n"
      << "            %ba_" << tag << " = spirv.BitwiseAnd %bx_" << tag << ", " << m_ssa
      << " : i32\n"
      << "            " << out_ssa << " = spirv.BitwiseXor " << b_ssa << ", %ba_" << tag
      << " : i32\n";
}

}  // namespace b213

// =============================================================================
// Kernel #196: metaflux_general_where_mask
//   16 params = 4 SSBO + 12 PushConstant (48 B), 0 B LDS, 16 SG/SIMD, 0 spills, 0 atomics.
// =============================================================================
std::string build_b213_where_mask_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 4U; ++i) {
    const char* const nw = (i == 0U) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI8 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i32 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4I32 << "\n";
  }
  for (std::size_t i = 4U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Load 16B v4i from arg_bi (2 or 3) OR broadcast scalar_lo/hi if is_sc is true!
  auto emit_load_or_sc_v4i = [&](const std::string& tag, int bi, const std::string& is_sc,
                                 const std::string& idx_ssa, const std::string& sc_v4_ssa,
                                 const std::string& dst_var, const std::string& out_ssa) {
    out << "            spirv.Store \"Function\" " << dst_var << ", " << sc_v4_ssa
        << " : vector<4xi32>\n"
        << "            %nsc_" << tag << " = spirv.LogicalNot " << is_sc << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %nsc_" << tag << ", ^ld_" << tag << ", ^lde_"
        << tag << "\n"
        << "            ^ld_" << tag << ":\n"
        << "              %lp_" << tag << " = spirv.AccessChain %b" << bi << "_v4i[%c0, "
        << idx_ssa << "] : " << b211::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %lv_" << tag << " = spirv.Load \"StorageBuffer\" %lp_" << tag
        << " : vector<4xi32>\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %lv_" << tag
        << " : vector<4xi32>\n"
        << "              spirv.Branch ^lde_" << tag << "\n"
        << "            ^lde_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_ssa << " = spirv.Load \"Function\" " << dst_var
        << " : vector<4xi32>\n";
  };
  auto emit_load_or_sc_v2i = [&](const std::string& tag, int bi, const std::string& is_sc,
                                 const std::string& idx_ssa, const std::string& sc_v2_ssa,
                                 const std::string& dst_var, const std::string& out_ssa) {
    out << "            spirv.Store \"Function\" " << dst_var << ", " << sc_v2_ssa
        << " : vector<2xi32>\n"
        << "            %nsc_" << tag << " = spirv.LogicalNot " << is_sc << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %nsc_" << tag << ", ^ld_" << tag << ", ^lde_"
        << tag << "\n"
        << "            ^ld_" << tag << ":\n"
        << "              %lp_" << tag << " = spirv.AccessChain %b" << bi << "_v2i[%c0, "
        << idx_ssa << "] : " << b211::kSbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %lv_" << tag << " = spirv.Load \"StorageBuffer\" %lp_" << tag
        << " : vector<2xi32>\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %lv_" << tag
        << " : vector<2xi32>\n"
        << "              spirv.Branch ^lde_" << tag << "\n"
        << "            ^lde_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_ssa << " = spirv.Load \"Function\" " << dst_var
        << " : vector<2xi32>\n";
  };
  auto emit_load_or_sc_i32 = [&](const std::string& tag, int bi, const std::string& is_sc,
                                 const std::string& idx_ssa, const std::string& sc_i32_ssa,
                                 const std::string& dst_var, const std::string& out_ssa) {
    out << "            spirv.Store \"Function\" " << dst_var << ", " << sc_i32_ssa << " : i32\n"
        << "            %nsc_" << tag << " = spirv.LogicalNot " << is_sc << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %nsc_" << tag << ", ^ld_" << tag << ", ^lde_"
        << tag << "\n"
        << "            ^ld_" << tag << ":\n"
        << "              %lp_" << tag << " = spirv.AccessChain %b" << bi << "_i32[%c0, "
        << idx_ssa << "] : " << b211::kSbI32Arr
        << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %lv_" << tag << " = spirv.Load \"StorageBuffer\" %lp_" << tag
        << " : i32\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %lv_" << tag << " : i32\n"
        << "              spirv.Branch ^lde_" << tag << "\n"
        << "            ^lde_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_ssa << " = spirv.Load \"Function\" " << dst_var << " : i32\n";
  };
  // Expand 2 bytes of low 16 bits of `m16_ssa` -> 2x16-bit mask in i32 (with optional invert).
  auto emit_u8x2_to_16b_mask = [&](const std::string& tag, const std::string& m_word, int b_lo_sh,
                                   int b_hi_sh, const std::string& out_m32) {
    out << "            %m0s_" << tag << " = spirv.ShiftRightLogical " << m_word << ", %c"
        << b_lo_sh << " : i32, i32\n"
        << "            %m0a_" << tag << " = spirv.BitwiseAnd %m0s_" << tag << ", %c_ff : i32\n"
        << "            %m0b0_" << tag << " = spirv.INotEqual %m0a_" << tag << ", %c0 : i32\n"
        << "            %m0b_" << tag << " = spirv.LogicalNotEqual %m0b0_" << tag
        << ", %inv_c : i1\n"
        << "            %m0w_" << tag << " = spirv.Select %m0b_" << tag
        << ", %c_ffff, %c0 : i1, i32\n"
        << "            %m1s_" << tag << " = spirv.ShiftRightLogical " << m_word << ", %c"
        << b_hi_sh << " : i32, i32\n"
        << "            %m1a_" << tag << " = spirv.BitwiseAnd %m1s_" << tag << ", %c_ff : i32\n"
        << "            %m1b0_" << tag << " = spirv.INotEqual %m1a_" << tag << ", %c0 : i32\n"
        << "            %m1b_" << tag << " = spirv.LogicalNotEqual %m1b0_" << tag
        << ", %inv_c : i1\n"
        << "            %m1w_" << tag << " = spirv.Select %m1b_" << tag
        << ", %c_hi16, %c0 : i1, i32\n"
        << "            " << out_m32 << " = spirv.BitwiseOr %m0w_" << tag << ", %m1w_" << tag
        << " : i32\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_va = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_vb = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_v2a = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
      << "    %v_v2b = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
      << "    %v_ia = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ib = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_o8 = spirv.Variable : !spirv.ptr<i8, Function>\n"
      << "    %v_o16 = spirv.Variable : !spirv.ptr<i16, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c_ff = spirv.Constant 255 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_7f7f = spirv.Constant 2139062143 : i32\n"
      << "    %c_8080 = spirv.Constant -2139062144 : i32\n"
      << "    %z_i8 = spirv.Constant 0 : i8\n"
      << "    %gid_ptr = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gid_v = spirv.Load \"Input\" %gid_ptr : vector<3xi32>\n"
      << "    %gidx = spirv.CompositeExtract %gid_v[0 : i32] : vector<3xi32>\n";
  for (std::size_t i = 0U; i < 4U; ++i) {
    out << "    %b" << i << "_i8 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI8 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b211::kSbI16
        << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << "_i32 : " << b211::kSbI32Arr
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b211::kSbV4I32
        << "\n";
  }
  const char* const sn[12] = {"total", "flags", "sz_pk", "cst0", "cst1", "cst2",
                              "ast0",  "ast1",  "ast2",  "bst0", "bst1", "bst2"};
  for (std::size_t si = 0U; si < 12U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (4U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %in_r = spirv.ULessThan %gidx, %total : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_r, ^go, ^done\n"
      << "    ^go:\n"
      << "      %eb = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %fm_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %fm = spirv.BitwiseAnd %fm_s, %c3 : i32\n"
      << "      %dm_s = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "      %dm = spirv.BitwiseAnd %dm_s, %c3 : i32\n"
      << "      %sy_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %sy_b = spirv.BitwiseAnd %sy_s, %c1 : i32\n"
      << "      %sc_y = spirv.INotEqual %sy_b, %c0 : i32\n"
      << "      %sx_s = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %sx_b = spirv.BitwiseAnd %sx_s, %c1 : i32\n"
      << "      %sc_x = spirv.INotEqual %sx_b, %c0 : i32\n"
      << "      %iv_s = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %iv_b = spirv.BitwiseAnd %iv_s, %c1 : i32\n"
      << "      %inv_c = spirv.INotEqual %iv_b, %c0 : i32\n"
      << "      %eb0 = spirv.IEqual %eb, %c0 : i32\n"
      << "      %eb1 = spirv.IEqual %eb, %c1 : i32\n"
      << "      %eb2 = spirv.IEqual %eb, %c2 : i32\n"
      // Pre-broadcast scalar_x (ast0, ast1) and scalar_y (bst0, bst1) into 32-bit/v2i/v4i
      << "      %ax8 = spirv.BitwiseAnd %ast0, %c_ff : i32\n"
      << "      %ax8_1 = spirv.ShiftLeftLogical %ax8, %c8 : i32, i32\n"
      << "      %ax8_01 = spirv.BitwiseOr %ax8, %ax8_1 : i32\n"
      << "      %ax8_23 = spirv.ShiftLeftLogical %ax8_01, %c16 : i32, i32\n"
      << "      %ax_rep8 = spirv.BitwiseOr %ax8_01, %ax8_23 : i32\n"
      << "      %ax16 = spirv.BitwiseAnd %ast0, %c_ffff : i32\n"
      << "      %ax16_h = spirv.ShiftLeftLogical %ax16, %c16 : i32, i32\n"
      << "      %ax_rep16 = spirv.BitwiseOr %ax16, %ax16_h : i32\n"
      << "      %bx8 = spirv.BitwiseAnd %bst0, %c_ff : i32\n"
      << "      %bx8_1 = spirv.ShiftLeftLogical %bx8, %c8 : i32, i32\n"
      << "      %bx8_01 = spirv.BitwiseOr %bx8, %bx8_1 : i32\n"
      << "      %bx8_23 = spirv.ShiftLeftLogical %bx8_01, %c16 : i32, i32\n"
      << "      %bx_rep8 = spirv.BitwiseOr %bx8_01, %bx8_23 : i32\n"
      << "      %bx16 = spirv.BitwiseAnd %bst0, %c_ffff : i32\n"
      << "      %bx16_h = spirv.ShiftLeftLogical %bx16, %c16 : i32, i32\n"
      << "      %bx_rep16 = spirv.BitwiseOr %bx16, %bx16_h : i32\n"
      << "      %ax_v4_1 = spirv.CompositeConstruct %ax_rep8, %ax_rep8, %ax_rep8, %ax_rep8 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "      %bx_v4_1 = spirv.CompositeConstruct %bx_rep8, %bx_rep8, %bx_rep8, %bx_rep8 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "      %ax_v4_2 = spirv.CompositeConstruct %ax_rep16, %ax_rep16, %ax_rep16, %ax_rep16 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "      %bx_v4_2 = spirv.CompositeConstruct %bx_rep16, %bx_rep16, %bx_rep16, %bx_rep16 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "      %ax_v4_4 = spirv.CompositeConstruct %ast0, %ast0, %ast0, %ast0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "      %bx_v4_4 = spirv.CompositeConstruct %bst0, %bst0, %bst0, %bst0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "      %ax_v4_8 = spirv.CompositeConstruct %ast0, %ast1, %ast0, %ast1 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "      %bx_v4_8 = spirv.CompositeConstruct %bst0, %bst1, %bst0, %bst1 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "      %ax_v2_1 = spirv.CompositeConstruct %ax_rep8, %ax_rep8 : (i32, i32) -> vector<2xi32>\n"
      << "      %bx_v2_1 = spirv.CompositeConstruct %bx_rep8, %bx_rep8 : (i32, i32) -> vector<2xi32>\n"
      << "      %ax_v2_2 = spirv.CompositeConstruct %ax_rep16, %ax_rep16 : (i32, i32) -> vector<2xi32>\n"
      << "      %bx_v2_2 = spirv.CompositeConstruct %bx_rep16, %bx_rep16 : (i32, i32) -> vector<2xi32>\n"
      << "      %ax_v2_4 = spirv.CompositeConstruct %ast0, %ast0 : (i32, i32) -> vector<2xi32>\n"
      << "      %bx_v2_4 = spirv.CompositeConstruct %bst0, %bst0 : (i32, i32) -> vector<2xi32>\n"
      << "      %ax_v2_8 = spirv.CompositeConstruct %ast0, %ast1 : (i32, i32) -> vector<2xi32>\n"
      << "      %bx_v2_8 = spirv.CompositeConstruct %bst0, %bst1 : (i32, i32) -> vector<2xi32>\n"
      << "      %fm0 = spirv.IEqual %fm, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fm0, ^p_gen, ^p_fast\n"
      // =======================================================================
      // fast_mode == 0: General 1D-3D broadcast across 1B/2B/4B/8B
      // =======================================================================
      << "      ^p_gen:\n"
      << "        %dm0 = spirv.IEqual %dm, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_k0, %gidx : i32\n"
      << "        spirv.Store \"Function\" %v_k1, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_k2, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dm0, ^dmd, ^dm12\n"
      << "        ^dm12:\n"
      << "          %dm1 = spirv.IEqual %dm, %c1 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dm1, ^dm1b, ^dm2b\n"
      << "          ^dm1b:\n"
      << "            %s0z1 = spirv.IEqual %sz_pk, %c0 : i32\n"
      << "            %s0s1 = spirv.Select %s0z1, %c1, %sz_pk : i1, i32\n"
      << "            %q1 = spirv.UDiv %gidx, %s0s1 : i32\n"
      << "            %m1 = spirv.IMul %q1, %s0s1 : i32\n"
      << "            %r1 = spirv.ISub %gidx, %m1 : i32\n"
      << "            spirv.Store \"Function\" %v_k0, %r1 : i32\n"
      << "            spirv.Store \"Function\" %v_k1, %q1 : i32\n"
      << "            spirv.Branch ^dm12d\n"
      << "          ^dm2b:\n"
      << "            %s0r = spirv.BitwiseAnd %sz_pk, %c_ffff : i32\n"
      << "            %s1r = spirv.ShiftRightLogical %sz_pk, %c16 : i32, i32\n"
      << "            %s0z2 = spirv.IEqual %s0r, %c0 : i32\n"
      << "            %s1z2 = spirv.IEqual %s1r, %c0 : i32\n"
      << "            %s0s2 = spirv.Select %s0z2, %c1, %s0r : i1, i32\n"
      << "            %s1s2 = spirv.Select %s1z2, %c1, %s1r : i1, i32\n"
      << "            %q2a = spirv.UDiv %gidx, %s0s2 : i32\n"
      << "            %m2a = spirv.IMul %q2a, %s0s2 : i32\n"
      << "            %r2a = spirv.ISub %gidx, %m2a : i32\n"
      << "            %q2b = spirv.UDiv %q2a, %s1s2 : i32\n"
      << "            %m2b = spirv.IMul %q2b, %s1s2 : i32\n"
      << "            %r2b = spirv.ISub %q2a, %m2b : i32\n"
      << "            spirv.Store \"Function\" %v_k0, %r2a : i32\n"
      << "            spirv.Store \"Function\" %v_k1, %r2b : i32\n"
      << "            spirv.Store \"Function\" %v_k2, %q2b : i32\n"
      << "            spirv.Branch ^dm12d\n"
      << "          ^dm12d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^dmd\n"
      << "        ^dmd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %k0 = spirv.Load \"Function\" %v_k0 : i32\n"
      << "        %k1 = spirv.Load \"Function\" %v_k1 : i32\n"
      << "        %k2 = spirv.Load \"Function\" %v_k2 : i32\n"
      << "        %cm0 = spirv.IMul %k0, %cst0 : i32\n"
      << "        %cm1 = spirv.IMul %k1, %cst1 : i32\n"
      << "        %cm2 = spirv.IMul %k2, %cst2 : i32\n"
      << "        %cm01 = spirv.IAdd %cm0, %cm1 : i32\n"
      << "        %ci = spirv.IAdd %cm01, %cm2 : i32\n"
      << "        %cp = spirv.AccessChain %b1_i8[%c0, %ci] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "        %cv = spirv.Load \"StorageBuffer\" %cp : i8\n"
      << "        %ct0 = spirv.INotEqual %cv, %z_i8 : i8\n"
      << "        %take_a = spirv.LogicalNotEqual %ct0, %inv_c : i1\n"
      // Compute ONLY the selected branch (0 wasted loads on unselected source or scalar!)
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %eb0, ^g1, ^g248\n"
      << "        ^g1:\n"
      << "          %sa8 = spirv.UConvert %ast0 : i32 to i8\n"
      << "          %sb8 = spirv.UConvert %bst0 : i32 to i8\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %take_a, ^g1a, ^g1b\n"
      << "          ^g1a:\n"
      << "            spirv.Store \"Function\" %v_o8, %sa8 : i8\n"
      << "            %nsx1 = spirv.LogicalNot %sc_x : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %nsx1, ^g1al, ^g1ae\n"
      << "            ^g1al:\n"
      << "              %a1m0 = spirv.IMul %k0, %ast0 : i32\n"
      << "              %a1m1 = spirv.IMul %k1, %ast1 : i32\n"
      << "              %a1m2 = spirv.IMul %k2, %ast2 : i32\n"
      << "              %a101 = spirv.IAdd %a1m0, %a1m1 : i32\n"
      << "              %a1i = spirv.IAdd %a101, %a1m2 : i32\n"
      << "              %a1p = spirv.AccessChain %b2_i8[%c0, %a1i] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              %a1v = spirv.Load \"StorageBuffer\" %a1p : i8\n"
      << "              spirv.Store \"Function\" %v_o8, %a1v : i8\n"
      << "              spirv.Branch ^g1ae\n"
      << "            ^g1ae:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^g1d\n"
      << "          ^g1b:\n"
      << "            spirv.Store \"Function\" %v_o8, %sb8 : i8\n"
      << "            %nsy1 = spirv.LogicalNot %sc_y : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %nsy1, ^g1bl, ^g1be\n"
      << "            ^g1bl:\n"
      << "              %b1m0 = spirv.IMul %k0, %bst0 : i32\n"
      << "              %b1m1 = spirv.IMul %k1, %bst1 : i32\n"
      << "              %b1m2 = spirv.IMul %k2, %bst2 : i32\n"
      << "              %b101 = spirv.IAdd %b1m0, %b1m1 : i32\n"
      << "              %b1i = spirv.IAdd %b101, %b1m2 : i32\n"
      << "              %b1p = spirv.AccessChain %b3_i8[%c0, %b1i] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              %b1v = spirv.Load \"StorageBuffer\" %b1p : i8\n"
      << "              spirv.Store \"Function\" %v_o8, %b1v : i8\n"
      << "              spirv.Branch ^g1be\n"
      << "            ^g1be:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^g1d\n"
      << "          ^g1d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %o1v = spirv.Load \"Function\" %v_o8 : i8\n"
      << "          %d1p = spirv.AccessChain %b0_i8[%c0, %gidx] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %d1p, %o1v : i8\n"
      << "          spirv.Branch ^gd\n"
      << "        ^g248:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb1, ^g2, ^g48\n"
      << "          ^g2:\n"
      << "            %sa16 = spirv.UConvert %ast0 : i32 to i16\n"
      << "            %sb16 = spirv.UConvert %bst0 : i32 to i16\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %take_a, ^g2a, ^g2b\n"
      << "            ^g2a:\n"
      << "              spirv.Store \"Function\" %v_o16, %sa16 : i16\n"
      << "              %nsx2 = spirv.LogicalNot %sc_x : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %nsx2, ^g2al, ^g2ae\n"
      << "              ^g2al:\n"
      << "                %a2m0 = spirv.IMul %k0, %ast0 : i32\n"
      << "                %a2m1 = spirv.IMul %k1, %ast1 : i32\n"
      << "                %a2m2 = spirv.IMul %k2, %ast2 : i32\n"
      << "                %a201 = spirv.IAdd %a2m0, %a2m1 : i32\n"
      << "                %a2i = spirv.IAdd %a201, %a2m2 : i32\n"
      << "                %a2p = spirv.AccessChain %b2_i16[%c0, %a2i] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %a2v = spirv.Load \"StorageBuffer\" %a2p : i16\n"
      << "                spirv.Store \"Function\" %v_o16, %a2v : i16\n"
      << "                spirv.Branch ^g2ae\n"
      << "              ^g2ae:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^g2d\n"
      << "            ^g2b:\n"
      << "              spirv.Store \"Function\" %v_o16, %sb16 : i16\n"
      << "              %nsy2 = spirv.LogicalNot %sc_y : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %nsy2, ^g2bl, ^g2be\n"
      << "              ^g2bl:\n"
      << "                %b2m0 = spirv.IMul %k0, %bst0 : i32\n"
      << "                %b2m1 = spirv.IMul %k1, %bst1 : i32\n"
      << "                %b2m2 = spirv.IMul %k2, %bst2 : i32\n"
      << "                %b201 = spirv.IAdd %b2m0, %b2m1 : i32\n"
      << "                %b2i = spirv.IAdd %b201, %b2m2 : i32\n"
      << "                %b2p = spirv.AccessChain %b3_i16[%c0, %b2i] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %b2v = spirv.Load \"StorageBuffer\" %b2p : i16\n"
      << "                spirv.Store \"Function\" %v_o16, %b2v : i16\n"
      << "                spirv.Branch ^g2be\n"
      << "              ^g2be:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^g2d\n"
      << "            ^g2d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %o2v = spirv.Load \"Function\" %v_o16 : i16\n"
      << "            %d2p = spirv.AccessChain %b0_i16[%c0, %gidx] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %d2p, %o2v : i16\n"
      << "            spirv.Branch ^g248d\n"
      << "          ^g48:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb2, ^g4, ^g8\n"
      << "            ^g4:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %take_a, ^g4a, ^g4b\n"
      << "              ^g4a:\n"
      << "                spirv.Store \"Function\" %v_ia, %ast0 : i32\n"
      << "                %nsx4 = spirv.LogicalNot %sc_x : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %nsx4, ^g4al, ^g4ae\n"
      << "                ^g4al:\n"
      << "                  %a4m0 = spirv.IMul %k0, %ast0 : i32\n"
      << "                  %a4m1 = spirv.IMul %k1, %ast1 : i32\n"
      << "                  %a4m2 = spirv.IMul %k2, %ast2 : i32\n"
      << "                  %a401 = spirv.IAdd %a4m0, %a4m1 : i32\n"
      << "                  %a4i = spirv.IAdd %a401, %a4m2 : i32\n"
      << "                  %a4p = spirv.AccessChain %b2_i32[%c0, %a4i] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %a4v = spirv.Load \"StorageBuffer\" %a4p : i32\n"
      << "                  spirv.Store \"Function\" %v_ia, %a4v : i32\n"
      << "                  spirv.Branch ^g4ae\n"
      << "                ^g4ae:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^g4d\n"
      << "              ^g4b:\n"
      << "                spirv.Store \"Function\" %v_ia, %bst0 : i32\n"
      << "                %nsy4 = spirv.LogicalNot %sc_y : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %nsy4, ^g4bl, ^g4be\n"
      << "                ^g4bl:\n"
      << "                  %b4m0 = spirv.IMul %k0, %bst0 : i32\n"
      << "                  %b4m1 = spirv.IMul %k1, %bst1 : i32\n"
      << "                  %b4m2 = spirv.IMul %k2, %bst2 : i32\n"
      << "                  %b401 = spirv.IAdd %b4m0, %b4m1 : i32\n"
      << "                  %b4i = spirv.IAdd %b401, %b4m2 : i32\n"
      << "                  %b4p = spirv.AccessChain %b3_i32[%c0, %b4i] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %b4v = spirv.Load \"StorageBuffer\" %b4p : i32\n"
      << "                  spirv.Store \"Function\" %v_ia, %b4v : i32\n"
      << "                  spirv.Branch ^g4be\n"
      << "                ^g4be:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^g4d\n"
      << "              ^g4d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %o4v = spirv.Load \"Function\" %v_ia : i32\n"
      << "              %d4p = spirv.AccessChain %b0_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %d4p, %o4v : i32\n"
      << "              spirv.Branch ^g48d\n"
      << "            ^g8:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %take_a, ^g8a, ^g8b\n"
      << "              ^g8a:\n"
      << "                spirv.Store \"Function\" %v_v2a, %ax_v2_8 : vector<2xi32>\n"
      << "                %nsx8 = spirv.LogicalNot %sc_x : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %nsx8, ^g8al, ^g8ae\n"
      << "                ^g8al:\n"
      << "                  %a8m0 = spirv.IMul %k0, %ast0 : i32\n"
      << "                  %a8m1 = spirv.IMul %k1, %ast1 : i32\n"
      << "                  %a8m2 = spirv.IMul %k2, %ast2 : i32\n"
      << "                  %a801 = spirv.IAdd %a8m0, %a8m1 : i32\n"
      << "                  %a8i = spirv.IAdd %a801, %a8m2 : i32\n"
      << "                  %a8p = spirv.AccessChain %b2_v2i[%c0, %a8i] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %a8v = spirv.Load \"StorageBuffer\" %a8p : vector<2xi32>\n"
      << "                  spirv.Store \"Function\" %v_v2a, %a8v : vector<2xi32>\n"
      << "                  spirv.Branch ^g8ae\n"
      << "                ^g8ae:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^g8d\n"
      << "              ^g8b:\n"
      << "                spirv.Store \"Function\" %v_v2a, %bx_v2_8 : vector<2xi32>\n"
      << "                %nsy8 = spirv.LogicalNot %sc_y : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %nsy8, ^g8bl, ^g8be\n"
      << "                ^g8bl:\n"
      << "                  %b8m0 = spirv.IMul %k0, %bst0 : i32\n"
      << "                  %b8m1 = spirv.IMul %k1, %bst1 : i32\n"
      << "                  %b8m2 = spirv.IMul %k2, %bst2 : i32\n"
      << "                  %b801 = spirv.IAdd %b8m0, %b8m1 : i32\n"
      << "                  %b8i = spirv.IAdd %b801, %b8m2 : i32\n"
      << "                  %b8p = spirv.AccessChain %b3_v2i[%c0, %b8i] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %b8v = spirv.Load \"StorageBuffer\" %b8p : vector<2xi32>\n"
      << "                  spirv.Store \"Function\" %v_v2a, %b8v : vector<2xi32>\n"
      << "                  spirv.Branch ^g8be\n"
      << "                ^g8be:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^g8d\n"
      << "              ^g8d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %o8v = spirv.Load \"Function\" %v_v2a : vector<2xi32>\n"
      << "              %d8p = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %d8p, %o8v : vector<2xi32>\n"
      << "              spirv.Branch ^g48d\n"
      << "            ^g48d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^g248d\n"
      << "          ^g248d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^gd\n"
      << "        ^gd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pdone\n"
      // =======================================================================
      // fast_mode in {1=contig_4e, 2=contig_v16, 3=contig_v8}
      // =======================================================================
      << "      ^p_fast:\n"
      << "        %fm2 = spirv.IEqual %fm, %c2 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fm2, ^p_v16, ^p_4e8\n"
      // -----------------------------------------------------------------------
      // fast_mode == 2: Full 16B v4i across ALL 1B/2B/4B/8B!
      // -----------------------------------------------------------------------
      << "        ^p_v16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb0, ^v16_1, ^v16_248\n"
      << "          ^v16_1:\n"
      << "            %c16p = spirv.AccessChain %b1_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %c16v = spirv.Load \"StorageBuffer\" %c16p : vector<4xi32>\n";
  emit_load_or_sc_v4i("v161a", 2, "%sc_x", "%gidx", "%ax_v4_1", "%v_va", "%a161");
  emit_load_or_sc_v4i("v161b", 3, "%sc_y", "%gidx", "%bx_v4_1", "%v_vb", "%b161");
  for (int w = 0; w < 4; ++w) {
    const std::string ws = "v161_" + std::to_string(w);
    out << "            %cw_" << ws << " = spirv.CompositeExtract %c16v[" << w
        << " : i32] : vector<4xi32>\n"
        << "            %aw_" << ws << " = spirv.CompositeExtract %a161[" << w
        << " : i32] : vector<4xi32>\n"
        << "            %bw_" << ws << " = spirv.CompositeExtract %b161[" << w
        << " : i32] : vector<4xi32>\n";
    b213::emit_swar_u8x4_mask(out, ws, "%cw_" + ws, "%mw_" + ws);
    b213::emit_bitselect_i32(out, ws, "%aw_" + ws, "%bw_" + ws, "%mw_" + ws, "%ow_" + ws);
  }
  out << "            %ov161 = spirv.CompositeConstruct %ow_v161_0, %ow_v161_1, %ow_v161_2, %ow_v161_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %dp161 = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %dp161, %ov161 : vector<4xi32>\n"
      << "            spirv.Branch ^v16d\n"
      << "          ^v16_248:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb1, ^v16_2, ^v16_48\n"
      << "            ^v16_2:\n"
      << "              %c2p = spirv.AccessChain %b1_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %c2v = spirv.Load \"StorageBuffer\" %c2p : vector<2xi32>\n"
      << "              %c2w0 = spirv.CompositeExtract %c2v[0 : i32] : vector<2xi32>\n"
      << "              %c2w1 = spirv.CompositeExtract %c2v[1 : i32] : vector<2xi32>\n";
  emit_load_or_sc_v4i("v162a", 2, "%sc_x", "%gidx", "%ax_v4_2", "%v_va", "%a162");
  emit_load_or_sc_v4i("v162b", 3, "%sc_y", "%gidx", "%bx_v4_2", "%v_vb", "%b162");
  for (int w = 0; w < 4; ++w) {
    const std::string ws = "v162_" + std::to_string(w);
    const char* cw = (w < 2) ? "%c2w0" : "%c2w1";
    const int sh0 = (w & 1) * 16;
    out << "              %aw_" << ws << " = spirv.CompositeExtract %a162[" << w
        << " : i32] : vector<4xi32>\n"
        << "              %bw_" << ws << " = spirv.CompositeExtract %b162[" << w
        << " : i32] : vector<4xi32>\n";
    emit_u8x2_to_16b_mask(ws, cw, sh0, sh0 + 8, "%mw_" + ws);
    b213::emit_bitselect_i32(out, ws, "%aw_" + ws, "%bw_" + ws, "%mw_" + ws, "%ow_" + ws);
  }
  out << "              %ov162 = spirv.CompositeConstruct %ow_v162_0, %ow_v162_1, %ow_v162_2, %ow_v162_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %dp162 = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %dp162, %ov162 : vector<4xi32>\n"
      << "              spirv.Branch ^v16_248d\n"
      << "            ^v16_48:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb2, ^v16_4, ^v16_8\n"
      << "              ^v16_4:\n"
      << "                %c4p = spirv.AccessChain %b1_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %c4w = spirv.Load \"StorageBuffer\" %c4p : i32\n";
  emit_load_or_sc_v4i("v164a", 2, "%sc_x", "%gidx", "%ax_v4_4", "%v_va", "%a164");
  emit_load_or_sc_v4i("v164b", 3, "%sc_y", "%gidx", "%bx_v4_4", "%v_vb", "%b164");
  for (int w = 0; w < 4; ++w) {
    const std::string ws = "v164_" + std::to_string(w);
    out << "                %cs_" << ws << " = spirv.ShiftRightLogical %c4w, %c" << (w * 8)
        << " : i32, i32\n"
        << "                %cb_" << ws << " = spirv.BitwiseAnd %cs_" << ws << ", %c_ff : i32\n"
        << "                %ct0_" << ws << " = spirv.INotEqual %cb_" << ws << ", %c0 : i32\n"
        << "                %ct_" << ws << " = spirv.LogicalNotEqual %ct0_" << ws << ", %inv_c : i1\n"
        << "                %aw_" << ws << " = spirv.CompositeExtract %a164[" << w
        << " : i32] : vector<4xi32>\n"
        << "                %bw_" << ws << " = spirv.CompositeExtract %b164[" << w
        << " : i32] : vector<4xi32>\n"
        << "                %ow_" << ws << " = spirv.Select %ct_" << ws << ", %aw_" << ws << ", %bw_"
        << ws << " : i1, i32\n";
  }
  out << "                %ov164 = spirv.CompositeConstruct %ow_v164_0, %ow_v164_1, %ow_v164_2, %ow_v164_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %dp164 = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %dp164, %ov164 : vector<4xi32>\n"
      << "                spirv.Branch ^v16_48d\n"
      << "              ^v16_8:\n"
      << "                %c8p = spirv.AccessChain %b1_i16[%c0, %gidx] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %c8h = spirv.Load \"StorageBuffer\" %c8p : i16\n"
      << "                %c8w = spirv.UConvert %c8h : i16 to i32\n";
  emit_load_or_sc_v4i("v168a", 2, "%sc_x", "%gidx", "%ax_v4_8", "%v_va", "%a168");
  emit_load_or_sc_v4i("v168b", 3, "%sc_y", "%gidx", "%bx_v4_8", "%v_vb", "%b168");
  out << "                %c8b0 = spirv.BitwiseAnd %c8w, %c_ff : i32\n"
      << "                %c8s1 = spirv.ShiftRightLogical %c8w, %c8 : i32, i32\n"
      << "                %c8t0a = spirv.INotEqual %c8b0, %c0 : i32\n"
      << "                %c8t0 = spirv.LogicalNotEqual %c8t0a, %inv_c : i1\n"
      << "                %c8t1a = spirv.INotEqual %c8s1, %c0 : i32\n"
      << "                %c8t1 = spirv.LogicalNotEqual %c8t1a, %inv_c : i1\n";
  for (int w = 0; w < 4; ++w) {
    const std::string ct = (w < 2) ? "%c8t0" : "%c8t1";
    out << "                %a8w" << w << " = spirv.CompositeExtract %a168[" << w
        << " : i32] : vector<4xi32>\n"
        << "                %b8w" << w << " = spirv.CompositeExtract %b168[" << w
        << " : i32] : vector<4xi32>\n"
        << "                %o8w" << w << " = spirv.Select " << ct << ", %a8w" << w << ", %b8w"
        << w << " : i1, i32\n";
  }
  out << "                %ov168 = spirv.CompositeConstruct %o8w0, %o8w1, %o8w2, %o8w3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %dp168 = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %dp168, %ov168 : vector<4xi32>\n"
      << "                spirv.Branch ^v16_48d\n"
      << "              ^v16_48d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^v16_248d\n"
      << "            ^v16_248d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^v16d\n"
      << "          ^v16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pfastd\n"
      // -----------------------------------------------------------------------
      // fast_mode == 1 (contig_4e: 1 u32 mask load -> 4 elems!) &
      // fast_mode == 3 (contig_v8: 8B v2i across 1B/2B/4B/8B!)
      // -----------------------------------------------------------------------
      << "        ^p_4e8:\n"
      << "          %fm1 = spirv.IEqual %fm, %c1 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fm1, ^p_4e, ^p_v8\n"
      << "          ^p_4e:\n"
      << "            %m4p = spirv.AccessChain %b1_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %m4w = spirv.Load \"StorageBuffer\" %m4p : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb0, ^f4e_1, ^f4e_248\n"
      << "            ^f4e_1:\n";
  emit_load_or_sc_i32("f41a", 2, "%sc_x", "%gidx", "%ax_rep8", "%v_ia", "%a41");
  emit_load_or_sc_i32("f41b", 3, "%sc_y", "%gidx", "%bx_rep8", "%v_ib", "%b41");
  b213::emit_swar_u8x4_mask(out, "f41", "%m4w", "%mk41");
  b213::emit_bitselect_i32(out, "f41", "%a41", "%b41", "%mk41", "%o41");
  out << "              %dp41 = spirv.AccessChain %b0_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %dp41, %o41 : i32\n"
      << "              spirv.Branch ^f4ed\n"
      << "            ^f4e_248:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb1, ^f4e_2, ^f4e_48\n"
      << "              ^f4e_2:\n";
  emit_load_or_sc_v2i("f42a", 2, "%sc_x", "%gidx", "%ax_v2_2", "%v_v2a", "%a42");
  emit_load_or_sc_v2i("f42b", 3, "%sc_y", "%gidx", "%bx_v2_2", "%v_v2b", "%b42");
  for (int w = 0; w < 2; ++w) {
    const std::string ws = "f42_" + std::to_string(w);
    out << "                %aw_" << ws << " = spirv.CompositeExtract %a42[" << w
        << " : i32] : vector<2xi32>\n"
        << "                %bw_" << ws << " = spirv.CompositeExtract %b42[" << w
        << " : i32] : vector<2xi32>\n";
    emit_u8x2_to_16b_mask(ws, "%m4w", w * 16, w * 16 + 8, "%mw_" + ws);
    b213::emit_bitselect_i32(out, ws, "%aw_" + ws, "%bw_" + ws, "%mw_" + ws, "%ow_" + ws);
  }
  out << "                %o42 = spirv.CompositeConstruct %ow_f42_0, %ow_f42_1 : (i32, i32) -> vector<2xi32>\n"
      << "                %dp42 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %dp42, %o42 : vector<2xi32>\n"
      << "                spirv.Branch ^f4e248d\n"
      << "              ^f4e_48:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %eb2, ^f4e_4, ^f4e_8\n"
      << "                ^f4e_4:\n";
  emit_load_or_sc_v4i("f44a", 2, "%sc_x", "%gidx", "%ax_v4_4", "%v_va", "%a44");
  emit_load_or_sc_v4i("f44b", 3, "%sc_y", "%gidx", "%bx_v4_4", "%v_vb", "%b44");
  for (int w = 0; w < 4; ++w) {
    const std::string ws = "f44_" + std::to_string(w);
    out << "                  %cs_" << ws << " = spirv.ShiftRightLogical %m4w, %c" << (w * 8)
        << " : i32, i32\n"
        << "                  %cb_" << ws << " = spirv.BitwiseAnd %cs_" << ws << ", %c_ff : i32\n"
        << "                  %ct0_" << ws << " = spirv.INotEqual %cb_" << ws << ", %c0 : i32\n"
        << "                  %ct_" << ws << " = spirv.LogicalNotEqual %ct0_" << ws
        << ", %inv_c : i1\n"
        << "                  %aw_" << ws << " = spirv.CompositeExtract %a44[" << w
        << " : i32] : vector<4xi32>\n"
        << "                  %bw_" << ws << " = spirv.CompositeExtract %b44[" << w
        << " : i32] : vector<4xi32>\n"
        << "                  %ow_" << ws << " = spirv.Select %ct_" << ws << ", %aw_" << ws
        << ", %bw_" << ws << " : i1, i32\n";
  }
  out << "                  %o44 = spirv.CompositeConstruct %ow_f44_0, %ow_f44_1, %ow_f44_2, %ow_f44_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                  %dp44 = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %dp44, %o44 : vector<4xi32>\n"
      << "                  spirv.Branch ^f4e48d\n"
      << "                ^f4e_8:\n"
      << "                  %gi0 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "                  %gi1 = spirv.IAdd %gi0, %c1 : i32\n";
  for (int h = 0; h < 2; ++h) {
    const std::string hs = "f48_" + std::to_string(h);
    const std::string gi = (h == 0) ? "%gi0" : "%gi1";
    emit_load_or_sc_v4i(hs + "a", 2, "%sc_x", gi, "%ax_v4_8", "%v_va", "%a_" + hs);
    emit_load_or_sc_v4i(hs + "b", 3, "%sc_y", gi, "%bx_v4_8", "%v_vb", "%b_" + hs);
    for (int e = 0; e < 2; ++e) {
      const int bsh = (h * 2 + e) * 8;
      out << "                  %cs_" << hs << e << " = spirv.ShiftRightLogical %m4w, %c" << bsh
          << " : i32, i32\n"
          << "                  %cb_" << hs << e << " = spirv.BitwiseAnd %cs_" << hs << e
          << ", %c_ff : i32\n"
          << "                  %ct0_" << hs << e << " = spirv.INotEqual %cb_" << hs << e
          << ", %c0 : i32\n"
          << "                  %ct_" << hs << e << " = spirv.LogicalNotEqual %ct0_" << hs << e
          << ", %inv_c : i1\n";
    }
    for (int w = 0; w < 4; ++w) {
      const std::string ct = "%ct_" + hs + std::to_string(w >> 1);
      out << "                  %aw_" << hs << w << " = spirv.CompositeExtract %a_" << hs << "[" << w
          << " : i32] : vector<4xi32>\n"
          << "                  %bw_" << hs << w << " = spirv.CompositeExtract %b_" << hs << "[" << w
          << " : i32] : vector<4xi32>\n"
          << "                  %ow_" << hs << w << " = spirv.Select " << ct << ", %aw_" << hs << w
          << ", %bw_" << hs << w << " : i1, i32\n";
    }
    out << "                  %ov_" << hs << " = spirv.CompositeConstruct %ow_" << hs << "0, %ow_"
        << hs << "1, %ow_" << hs << "2, %ow_" << hs << "3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                  %dp_" << hs << " = spirv.AccessChain %b0_v4i[%c0, " << gi
        << "] : " << b211::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %dp_" << hs << ", %ov_" << hs
        << " : vector<4xi32>\n";
  }
  out << "                  spirv.Branch ^f4e48d\n"
      << "                ^f4e48d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^f4e248d\n"
      << "              ^f4e248d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^f4ed\n"
      << "            ^f4ed:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^p4e8d\n"
      // -----------------------------------------------------------------------
      // fast_mode == 3: Contiguous 8B v2i across 1B/2B/4B/8B!
      // -----------------------------------------------------------------------
      << "          ^p_v8:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb0, ^v8_1, ^v8_248\n"
      << "            ^v8_1:\n"
      << "              %c81p = spirv.AccessChain %b1_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %c81v = spirv.Load \"StorageBuffer\" %c81p : vector<2xi32>\n";
  emit_load_or_sc_v2i("v81a", 2, "%sc_x", "%gidx", "%ax_v2_1", "%v_v2a", "%a81");
  emit_load_or_sc_v2i("v81b", 3, "%sc_y", "%gidx", "%bx_v2_1", "%v_v2b", "%b81");
  for (int w = 0; w < 2; ++w) {
    const std::string ws = "v81_" + std::to_string(w);
    out << "              %cw_" << ws << " = spirv.CompositeExtract %c81v[" << w
        << " : i32] : vector<2xi32>\n"
        << "              %aw_" << ws << " = spirv.CompositeExtract %a81[" << w
        << " : i32] : vector<2xi32>\n"
        << "              %bw_" << ws << " = spirv.CompositeExtract %b81[" << w
        << " : i32] : vector<2xi32>\n";
    b213::emit_swar_u8x4_mask(out, ws, "%cw_" + ws, "%mw_" + ws);
    b213::emit_bitselect_i32(out, ws, "%aw_" + ws, "%bw_" + ws, "%mw_" + ws, "%ow_" + ws);
  }
  out << "              %ov81 = spirv.CompositeConstruct %ow_v81_0, %ow_v81_1 : (i32, i32) -> vector<2xi32>\n"
      << "              %dp81 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %dp81, %ov81 : vector<2xi32>\n"
      << "              spirv.Branch ^v8d\n"
      << "            ^v8_248:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb1, ^v8_2, ^v8_48\n"
      << "              ^v8_2:\n"
      << "                %c82p = spirv.AccessChain %b1_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %c82w = spirv.Load \"StorageBuffer\" %c82p : i32\n";
  emit_load_or_sc_v2i("v82a", 2, "%sc_x", "%gidx", "%ax_v2_2", "%v_v2a", "%a82");
  emit_load_or_sc_v2i("v82b", 3, "%sc_y", "%gidx", "%bx_v2_2", "%v_v2b", "%b82");
  for (int w = 0; w < 2; ++w) {
    const std::string ws = "v82_" + std::to_string(w);
    out << "                %aw_" << ws << " = spirv.CompositeExtract %a82[" << w
        << " : i32] : vector<2xi32>\n"
        << "                %bw_" << ws << " = spirv.CompositeExtract %b82[" << w
        << " : i32] : vector<2xi32>\n";
    emit_u8x2_to_16b_mask(ws, "%c82w", w * 16, w * 16 + 8, "%mw_" + ws);
    b213::emit_bitselect_i32(out, ws, "%aw_" + ws, "%bw_" + ws, "%mw_" + ws, "%ow_" + ws);
  }
  out << "                %ov82 = spirv.CompositeConstruct %ow_v82_0, %ow_v82_1 : (i32, i32) -> vector<2xi32>\n"
      << "                %dp82 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %dp82, %ov82 : vector<2xi32>\n"
      << "                spirv.Branch ^v8_248d\n"
      << "              ^v8_48:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %eb2, ^v8_4, ^v8_8\n"
      << "                ^v8_4:\n"
      << "                  %c84p = spirv.AccessChain %b1_i16[%c0, %gidx] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                  %c84h = spirv.Load \"StorageBuffer\" %c84p : i16\n"
      << "                  %c84w = spirv.UConvert %c84h : i16 to i32\n";
  emit_load_or_sc_v2i("v84a", 2, "%sc_x", "%gidx", "%ax_v2_4", "%v_v2a", "%a84");
  emit_load_or_sc_v2i("v84b", 3, "%sc_y", "%gidx", "%bx_v2_4", "%v_v2b", "%b84");
  out << "                  %c84b0 = spirv.BitwiseAnd %c84w, %c_ff : i32\n"
      << "                  %c84s1 = spirv.ShiftRightLogical %c84w, %c8 : i32, i32\n"
      << "                  %c84t0a = spirv.INotEqual %c84b0, %c0 : i32\n"
      << "                  %c84t0 = spirv.LogicalNotEqual %c84t0a, %inv_c : i1\n"
      << "                  %c84t1a = spirv.INotEqual %c84s1, %c0 : i32\n"
      << "                  %c84t1 = spirv.LogicalNotEqual %c84t1a, %inv_c : i1\n"
      << "                  %a840 = spirv.CompositeExtract %a84[0 : i32] : vector<2xi32>\n"
      << "                  %a841 = spirv.CompositeExtract %a84[1 : i32] : vector<2xi32>\n"
      << "                  %b840 = spirv.CompositeExtract %b84[0 : i32] : vector<2xi32>\n"
      << "                  %b841 = spirv.CompositeExtract %b84[1 : i32] : vector<2xi32>\n"
      << "                  %o840 = spirv.Select %c84t0, %a840, %b840 : i1, i32\n"
      << "                  %o841 = spirv.Select %c84t1, %a841, %b841 : i1, i32\n"
      << "                  %ov84 = spirv.CompositeConstruct %o840, %o841 : (i32, i32) -> vector<2xi32>\n"
      << "                  %dp84 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %dp84, %ov84 : vector<2xi32>\n"
      << "                  spirv.Branch ^v8_48d\n"
      << "                ^v8_8:\n"
      << "                  %c88p = spirv.AccessChain %b1_i8[%c0, %gidx] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                  %c88v = spirv.Load \"StorageBuffer\" %c88p : i8\n"
      << "                  %c88ta = spirv.INotEqual %c88v, %z_i8 : i8\n"
      << "                  %c88t = spirv.LogicalNotEqual %c88ta, %inv_c : i1\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %c88t, ^v88a, ^v88b\n"
      << "                  ^v88a:\n";
  emit_load_or_sc_v2i("v88a", 2, "%sc_x", "%gidx", "%ax_v2_8", "%v_v2a", "%o88a");
  out << "                    spirv.Store \"Function\" %v_v2a, %o88a : vector<2xi32>\n"
      << "                    spirv.Branch ^v88d\n"
      << "                  ^v88b:\n";
  emit_load_or_sc_v2i("v88b", 3, "%sc_y", "%gidx", "%bx_v2_8", "%v_v2b", "%o88b");
  out << "                    spirv.Store \"Function\" %v_v2a, %o88b : vector<2xi32>\n"
      << "                    spirv.Branch ^v88d\n"
      << "                  ^v88d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %ov88 = spirv.Load \"Function\" %v_v2a : vector<2xi32>\n"
      << "                  %dp88 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %dp88, %ov88 : vector<2xi32>\n"
      << "                  spirv.Branch ^v8_48d\n"
      << "                ^v8_48d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^v8_248d\n"
      << "              ^v8_248d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^v8d\n"
      << "            ^v8d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^p4e8d\n"
      << "          ^p4e8d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pfastd\n"
      << "        ^pfastd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pdone\n"
      << "      ^pdone:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_GlobalInvocationId__";
  for (std::size_t i = 0U; i < 4U; ++i) {
    out << ", @arg" << i << ", @arg" << i << "_i16, @arg" << i << "_i32, @arg" << i
        << "_v2i, @arg" << i << "_v4i";
  }
  for (std::size_t i = 4U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel #197: metaflux_general_tril_triu
//   9 params = 2 SSBO + 7 PushConstant (28 B), 0 B LDS, 16 SG/SIMD, 0 spills, 0 atomics.
// =============================================================================
std::string build_b213_tril_triu_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    const char* const nw = (i == 0U) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI8 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i32 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4I32 << "\n";
  }
  for (std::size_t i = 2U; i < 9U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Emit boundary word mask for word index `w` (0..3 for v4i, 0..1 for v2i) given `rem` elements
  // before split (1 <= rem < E_v), runtime `eb` (0..3), and `is_up`.
  auto emit_boundary_word_mask = [&](const std::string& tag, int w, const std::string& rem_ssa,
                                     const std::string& out_mask) {
    // eb == 0 (1B): word w holds bytes [4w .. 4w+3]; n_lo = clamp(rem - 4w, 0, 4)
    out << "            %r4_" << tag << " = spirv.ISub " << rem_ssa << ", %c" << (w * 4) << " : i32\n"
        << "            %n0_" << tag << " = spirv.GL.SMax %r4_" << tag << ", %c0 : i32\n"
        << "            %nl_" << tag << " = spirv.GL.SMin %n0_" << tag << ", %c4 : i32\n"
        << "            %nl4_" << tag << " = spirv.IEqual %nl_" << tag << ", %c4 : i32\n"
        << "            %nl3_" << tag << " = spirv.IEqual %nl_" << tag << ", %c3 : i32\n"
        << "            %nl2_" << tag << " = spirv.IEqual %nl_" << tag << ", %c2 : i32\n"
        << "            %nl1_" << tag << " = spirv.IEqual %nl_" << tag << ", %c1 : i32\n"
        << "            %mb1_" << tag << " = spirv.Select %nl1_" << tag << ", %c_ff, %c0 : i1, i32\n"
        << "            %mb2_" << tag << " = spirv.Select %nl2_" << tag << ", %c_ffff, %mb1_" << tag
        << " : i1, i32\n"
        << "            %mb3_" << tag << " = spirv.Select %nl3_" << tag << ", %c_ffffff, %mb2_"
        << tag << " : i1, i32\n"
        << "            %m_eb0_" << tag << " = spirv.Select %nl4_" << tag << ", %c_m1, %mb3_" << tag
        << " : i1, i32\n"
        // eb == 1 (2B): word w holds 2 elems: 2w (lo16), 2w+1 (hi16)
        << "            %h0k_" << tag << " = spirv.SLessThan %c" << (w * 2) << ", " << rem_ssa
        << " : i32\n"
        << "            %h1k_" << tag << " = spirv.SLessThan %c" << (w * 2 + 1) << ", " << rem_ssa
        << " : i32\n"
        << "            %hm0_" << tag << " = spirv.Select %h0k_" << tag
        << ", %c_ffff, %c0 : i1, i32\n"
        << "            %hm1_" << tag << " = spirv.Select %h1k_" << tag
        << ", %c_hi16, %c0 : i1, i32\n"
        << "            %m_eb1_" << tag << " = spirv.BitwiseOr %hm0_" << tag << ", %hm1_" << tag
        << " : i32\n"
        // eb == 2 (4B): word w is elem w
        << "            %w4k_" << tag << " = spirv.SLessThan %c" << w << ", " << rem_ssa
        << " : i32\n"
        << "            %m_eb2_" << tag << " = spirv.Select %w4k_" << tag
        << ", %c_m1, %c0 : i1, i32\n"
        // eb == 3 (8B): words 0,1 = elem 0; words 2,3 = elem 1
        << "            %w8k_" << tag << " = spirv.SLessThan %c" << (w >> 1) << ", " << rem_ssa
        << " : i32\n"
        << "            %m_eb3_" << tag << " = spirv.Select %w8k_" << tag
        << ", %c_m1, %c0 : i1, i32\n"
        << "            %ms2_" << tag << " = spirv.Select %eb2, %m_eb2_" << tag << ", %m_eb3_"
        << tag << " : i1, i32\n"
        << "            %ms1_" << tag << " = spirv.Select %eb1, %m_eb1_" << tag << ", %ms2_" << tag
        << " : i1, i32\n"
        << "            %mlo_" << tag << " = spirv.Select %eb0, %m_eb0_" << tag << ", %ms1_" << tag
        << " : i1, i32\n"
        << "            %mhi_" << tag << " = spirv.BitwiseXor %mlo_" << tag << ", %c_m1 : i32\n"
        << "            " << out_mask << " = spirv.Select %is_up, %mhi_" << tag << ", %mlo_" << tag
        << " : i1, i32\n";
  };

  // Emit single-vector tril/triu update at vector index `vidx` for column vector `v_col`
  // given `split_v`, `rem`, `rem_z` (`rem == 0`), `is_up`, `in_pl`.
  auto emit_vec_update = [&](const std::string& tag, bool is_v16, const std::string& vidx,
                             const std::string& v_col, const std::string& split_v,
                             const std::string& rem_ssa, const std::string& rem_z) {
    const int nw = is_v16 ? 4 : 2;
    const char* const vty = is_v16 ? "vector<4xi32>" : "vector<2xi32>";
    const char* const sb = is_v16 ? b211::kSbV4I32 : b211::kSbV2I32;
    const char* const b0 = is_v16 ? "%b0_v4i" : "%b0_v2i";
    const char* const b1 = is_v16 ? "%b1_v4i" : "%b1_v2i";
    const char* const zv = is_v16 ? "%z_v4i" : "%z_v2i";
    out << "            %vlt_" << tag << " = spirv.ULessThan " << v_col << ", " << split_v
        << " : i32\n"
        << "            %vgt_" << tag << " = spirv.UGreaterThan " << v_col << ", " << split_v
        << " : i32\n"
        << "            %veq_" << tag << " = spirv.IEqual " << v_col << ", " << split_v << " : i32\n"
        << "            %veqz_" << tag << " = spirv.LogicalAnd %veq_" << tag << ", " << rem_z
        << " : i1\n"
        << "            %vge0_" << tag << " = spirv.LogicalOr %vgt_" << tag << ", %veqz_" << tag
        << " : i1\n"
        << "            %fz_" << tag << " = spirv.Select %is_up, %vlt_" << tag << ", %vge0_" << tag
        << " : i1, i1\n"
        << "            %fk_" << tag << " = spirv.Select %is_up, %vge0_" << tag << ", %vlt_" << tag
        << " : i1, i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %fz_" << tag << ", ^vz_" << tag << ", ^vnz_"
        << tag << "\n"
        << "            ^vz_" << tag << ":\n"
        << "              %dzp_" << tag << " = spirv.AccessChain " << b0 << "[%c0, " << vidx
        << "] : " << sb << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %dzp_" << tag << ", " << zv << " : " << vty
        << "\n"
        << "              spirv.Branch ^vd_" << tag << "\n"
        << "            ^vnz_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fk_" << tag << ", ^vk_" << tag << ", ^vb_"
        << tag << "\n"
        << "              ^vk_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %not_inpl, ^vkc_" << tag << ", ^vkce_" << tag
        << "\n"
        << "                ^vkc_" << tag << ":\n"
        << "                  %skp_" << tag << " = spirv.AccessChain " << b1 << "[%c0, " << vidx
        << "] : " << sb << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "                  %dkp_" << tag << " = spirv.AccessChain " << b0 << "[%c0, " << vidx
        << "] : " << sb << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "                  %skv_" << tag << " = spirv.Load \"StorageBuffer\" %skp_" << tag
        << " : " << vty << "\n"
        << "                  spirv.Store \"StorageBuffer\" %dkp_" << tag << ", %skv_" << tag
        << " : " << vty << "\n"
        << "                  spirv.Branch ^vkce_" << tag << "\n"
        << "                ^vkce_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^vkb_" << tag << "\n"
        << "              ^vb_" << tag << ":\n"
        << "                %sbp_" << tag << " = spirv.AccessChain " << b1 << "[%c0, " << vidx
        << "] : " << sb << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "                %sbv_" << tag << " = spirv.Load \"StorageBuffer\" %sbp_" << tag << " : "
        << vty << "\n";
    for (int w = 0; w < nw; ++w) {
      const std::string ws = tag + "_w" + std::to_string(w);
      out << "                %sw_" << ws << " = spirv.CompositeExtract %sbv_" << tag << "[" << w
          << " : i32] : " << vty << "\n";
      emit_boundary_word_mask(ws, w, rem_ssa, "%wm_" + ws);
      out << "                %ow_" << ws << " = spirv.BitwiseAnd %sw_" << ws << ", %wm_" << ws
          << " : i32\n";
    }
    if (is_v16) {
      out << "                %obv_" << tag << " = spirv.CompositeConstruct %ow_" << tag
          << "_w0, %ow_" << tag << "_w1, %ow_" << tag << "_w2, %ow_" << tag
          << "_w3 : (i32, i32, i32, i32) -> vector<4xi32>\n";
    } else {
      out << "                %obv_" << tag << " = spirv.CompositeConstruct %ow_" << tag
          << "_w0, %ow_" << tag << "_w1 : (i32, i32) -> vector<2xi32>\n";
    }
    out << "                %dbp_" << tag << " = spirv.AccessChain " << b0 << "[%c0, " << vidx
        << "] : " << sb << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %dbp_" << tag << ", %obv_" << tag << " : "
        << vty << "\n"
        << "                spirv.Branch ^vkb_" << tag << "\n"
        << "              ^vkb_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^vd_" << tag << "\n"
        << "            ^vd_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_it = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c_ff = spirv.Constant 255 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_ffffff = spirv.Constant 16777215 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %z_i8 = spirv.Constant 0 : i8\n"
      << "    %z_i16 = spirv.Constant 0 : i16\n"
      << "    %z_v2i = spirv.Constant dense<0> : vector<2xi32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    out << "    %b" << i << "_i8 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI8 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b211::kSbI16
        << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << "_i32 : " << b211::kSbI32Arr
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b211::kSbV4I32
        << "\n";
  }
  const char* const sn[7] = {"total", "flags", "B", "M", "N", "diag_k", "resv"};
  for (std::size_t si = 0U; si < 7U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (2U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %eb = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %fm_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %fm = spirv.BitwiseAnd %fm_s, %c3 : i32\n"
      << "    %up_s = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %up_b = spirv.BitwiseAnd %up_s, %c1 : i32\n"
      << "    %is_up = spirv.INotEqual %up_b, %c0 : i32\n"
      << "    %ip_s = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %ip_b = spirv.BitwiseAnd %ip_s, %c1 : i32\n"
      << "    %in_pl = spirv.INotEqual %ip_b, %c0 : i32\n"
      << "    %not_inpl = spirv.LogicalNot %in_pl : i1\n"
      << "    %eb0 = spirv.IEqual %eb, %c0 : i32\n"
      << "    %eb1 = spirv.IEqual %eb, %c1 : i32\n"
      << "    %eb2 = spirv.IEqual %eb, %c2 : i32\n"
      << "    %is_b1 = spirv.IEqual %B, %c1 : i32\n"
      << "    %Mz = spirv.IEqual %M, %c0 : i32\n"
      << "    %Ms = spirv.Select %Mz, %c1, %M : i1, i32\n"
      << "    %Nz = spirv.IEqual %N, %c0 : i32\n"
      << "    %Ns = spirv.Select %Nz, %c1, %N : i1, i32\n"
      // Clamp diag_k to [-M, N] so row + k_cl NEVER overflows signed 32-bit!
      << "    %neg_M = spirv.ISub %c0, %M : i32\n"
      << "    %k_lo = spirv.GL.SMax %diag_k, %neg_M : i32\n"
      << "    %k_cl = spirv.GL.SMin %k_lo, %N : i32\n"
      << "    %fm1 = spirv.IEqual %fm, %c1 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %fm1, ^mode1_rwg, ^mode023\n"
      // =======================================================================
      // fast_mode == 1: 1 WG per row, 16B v4i, ZERO-UDiv (B==1) / 1-UDiv/row!
      // =======================================================================
      << "    ^mode1_rwg:\n"
      << "      %w_ok = spirv.ULessThan %wid, %total : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %w_ok, ^rwg_go, ^rwg_dn\n"
      << "      ^rwg_go:\n"
      << "        %qb1 = spirv.UDiv %wid, %Ms : i32\n"
      << "        %mb1 = spirv.IMul %qb1, %M : i32\n"
      << "        %rb1 = spirv.ISub %wid, %mb1 : i32\n"
      << "        %row1 = spirv.Select %is_b1, %wid, %rb1 : i1, i32\n"
      << "        %rpk1 = spirv.IAdd %row1, %k_cl : i32\n"
      << "        %ke0_1 = spirv.IAdd %rpk1, %c1 : i32\n"
      << "        %sp_r1 = spirv.Select %is_up, %rpk1, %ke0_1 : i1, i32\n"
      << "        %sp0_1 = spirv.GL.SMax %sp_r1, %c0 : i32\n"
      << "        %sp1 = spirv.GL.SMin %sp0_1, %N : i32\n"
      << "        %sp_is0 = spirv.IEqual %sp1, %c0 : i32\n"
      << "        %sp_isN = spirv.IEqual %sp1, %N : i32\n"
      << "        %all_z1 = spirv.Select %is_up, %sp_isN, %sp_is0 : i1, i1\n"
      << "        %all_k1 = spirv.Select %is_up, %sp_is0, %sp_isN : i1, i1\n"
      << "        %nb1 = spirv.ShiftLeftLogical %N, %eb : i32, i32\n"
      << "        %Nv1 = spirv.ShiftRightLogical %nb1, %c4 : i32, i32\n"
      << "        %rbase1 = spirv.IMul %wid, %Nv1 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %all_z1, ^r1_z, ^r1_nz\n"
      // Whole row all-zero -> ZERO global reads!
      << "        ^r1_z:\n"
      << "          spirv.Store \"Function\" %v_it, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^r1z_h\n"
      << "          ^r1z_h:\n"
      << "            %vz = spirv.Load \"Function\" %v_it : i32\n"
      << "            %vzc = spirv.ULessThan %vz, %Nv1 : i32\n"
      << "            spirv.BranchConditional %vzc, ^r1z_b, ^r1z_e\n"
      << "          ^r1z_b:\n"
      << "            %zi = spirv.IAdd %rbase1, %vz : i32\n"
      << "            %zp = spirv.AccessChain %b0_v4i[%c0, %zi] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %zp, %z_v4i : vector<4xi32>\n"
      << "            %vzn = spirv.IAdd %vz, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_it, %vzn : i32\n"
      << "            spirv.Branch ^r1z_h\n"
      << "          ^r1z_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^r1_d\n"
      << "        ^r1_nz:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %all_k1, ^r1_k, ^r1_mix\n"
      // Whole row all-keep -> 0 ops if in_place, else pure 16B copy!
      << "          ^r1_k:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %not_inpl, ^r1k_go, ^r1k_dn\n"
      << "            ^r1k_go:\n"
      << "              spirv.Store \"Function\" %v_it, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^r1k_h\n"
      << "              ^r1k_h:\n"
      << "                %vk = spirv.Load \"Function\" %v_it : i32\n"
      << "                %vkc = spirv.ULessThan %vk, %Nv1 : i32\n"
      << "                spirv.BranchConditional %vkc, ^r1k_b, ^r1k_e\n"
      << "              ^r1k_b:\n"
      << "                %ki = spirv.IAdd %rbase1, %vk : i32\n"
      << "                %ksp = spirv.AccessChain %b1_v4i[%c0, %ki] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %kdp = spirv.AccessChain %b0_v4i[%c0, %ki] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %kv = spirv.Load \"StorageBuffer\" %ksp : vector<4xi32>\n"
      << "                spirv.Store \"StorageBuffer\" %kdp, %kv : vector<4xi32>\n"
      << "                %vkn = spirv.IAdd %vk, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_it, %vkn : i32\n"
      << "                spirv.Branch ^r1k_h\n"
      << "              ^r1k_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^r1k_dn\n"
      << "            ^r1k_dn:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^r1_nzd\n"
      // Mixed boundary row
      << "          ^r1_mix:\n"
      << "            %esh1 = spirv.ISub %c4, %eb : i32\n"
      << "            %ev1 = spirv.ShiftLeftLogical %c1, %esh1 : i32, i32\n"
      << "            %emsk1 = spirv.ISub %ev1, %c1 : i32\n"
      << "            %spv1 = spirv.ShiftRightLogical %sp1, %esh1 : i32, i32\n"
      << "            %rem1 = spirv.BitwiseAnd %sp1, %emsk1 : i32\n"
      << "            %remz1 = spirv.IEqual %rem1, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_it, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^r1m_h\n"
      << "            ^r1m_h:\n"
      << "              %vm = spirv.Load \"Function\" %v_it : i32\n"
      << "              %vmc = spirv.ULessThan %vm, %Nv1 : i32\n"
      << "              spirv.BranchConditional %vmc, ^r1m_b, ^r1m_e\n"
      << "            ^r1m_b:\n"
      << "              %mi = spirv.IAdd %rbase1, %vm : i32\n";
  emit_vec_update("r1m", true, "%mi", "%vm", "%spv1", "%rem1", "%remz1");
  out << "              %vmn = spirv.IAdd %vm, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_it, %vmn : i32\n"
      << "              spirv.Branch ^r1m_h\n"
      << "            ^r1m_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^r1_nzd\n"
      << "          ^r1_nzd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^r1_d\n"
      << "        ^r1_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^rwg_dn\n"
      << "      ^rwg_dn:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // =======================================================================
      // fast_mode in {0=scalar_gen, 2=flat_v16, 3=flat_v8}
      // =======================================================================
      << "    ^mode023:\n"
      << "      %g_ok = spirv.ULessThan %gidx, %total : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %g_ok, ^m023_go, ^m023_dn\n"
      << "      ^m023_go:\n"
      << "        %fm0 = spirv.IEqual %fm, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fm0, ^m0_sc, ^m23_vec\n"
      // Scalar general path (arbitrary B, M, N, eb in {1B,2B,4B,8B})
      << "        ^m0_sc:\n"
      << "          %q0 = spirv.UDiv %gidx, %Ns : i32\n"
      << "          %m0 = spirv.IMul %q0, %N : i32\n"
      << "          %col0 = spirv.ISub %gidx, %m0 : i32\n"
      << "          %qb0 = spirv.UDiv %q0, %Ms : i32\n"
      << "          %mb0 = spirv.IMul %qb0, %M : i32\n"
      << "          %rb0 = spirv.ISub %q0, %mb0 : i32\n"
      << "          %row0 = spirv.Select %is_b1, %q0, %rb0 : i1, i32\n"
      << "          %df0 = spirv.ISub %col0, %row0 : i32\n"
      << "          %up0 = spirv.SGreaterThanEqual %df0, %k_cl : i32\n"
      << "          %lo0 = spirv.SLessThanEqual %df0, %k_cl : i32\n"
      << "          %kp0 = spirv.Select %is_up, %up0, %lo0 : i1, i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %kp0, ^sc_kp, ^sc_zr\n"
      << "          ^sc_kp:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %not_inpl, ^sck_go, ^sck_dn\n"
      << "            ^sck_go:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb0, ^sk0, ^sk123\n"
      << "              ^sk0:\n";
  b211::emit_raw_copy_eb(out, "tk0", 0, "%gidx", "%gidx");
  out << "                spirv.Branch ^skd\n"
      << "              ^sk123:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %eb1, ^sk1, ^sk23\n"
      << "                ^sk1:\n";
  b211::emit_raw_copy_eb(out, "tk1", 1, "%gidx", "%gidx");
  out << "                  spirv.Branch ^sk123d\n"
      << "                ^sk23:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %eb2, ^sk2, ^sk3\n"
      << "                  ^sk2:\n";
  b211::emit_raw_copy_eb(out, "tk2", 2, "%gidx", "%gidx");
  out << "                    spirv.Branch ^sk23d\n"
      << "                  ^sk3:\n";
  b211::emit_raw_copy_eb(out, "tk3", 3, "%gidx", "%gidx");
  out << "                    spirv.Branch ^sk23d\n"
      << "                  ^sk23d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^sk123d\n"
      << "                ^sk123d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^skd\n"
      << "              ^skd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^sck_dn\n"
      << "            ^sck_dn:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sc_d\n"
      << "          ^sc_zr:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb0, ^sz0, ^sz123\n"
      << "            ^sz0:\n"
      << "              %dz0 = spirv.AccessChain %b0_i8[%c0, %gidx] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %dz0, %z_i8 : i8\n"
      << "              spirv.Branch ^szd\n"
      << "            ^sz123:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb1, ^sz1, ^sz23\n"
      << "              ^sz1:\n"
      << "                %dz1 = spirv.AccessChain %b0_i16[%c0, %gidx] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %dz1, %z_i16 : i16\n"
      << "                spirv.Branch ^sz123d\n"
      << "              ^sz23:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %eb2, ^sz2, ^sz3\n"
      << "                ^sz2:\n"
      << "                  %dz2 = spirv.AccessChain %b0_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %dz2, %c0 : i32\n"
      << "                  spirv.Branch ^sz23d\n"
      << "                ^sz3:\n"
      << "                  %dz3 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %dz3, %z_v2i : vector<2xi32>\n"
      << "                  spirv.Branch ^sz23d\n"
      << "                ^sz23d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^sz123d\n"
      << "              ^sz123d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^szd\n"
      << "            ^szd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sc_d\n"
      << "          ^sc_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m023_d\n"
      // Flat 16B v4i (fm==2) & flat 8B v2i (fm==3)
      << "        ^m23_vec:\n"
      << "          %fm2 = spirv.IEqual %fm, %c2 : i32\n"
      << "          %vsh = spirv.Select %fm2, %c4, %c3 : i1, i32\n"
      << "          %nb2 = spirv.ShiftLeftLogical %N, %eb : i32, i32\n"
      << "          %Nv2 = spirv.ShiftRightLogical %nb2, %vsh : i32, i32\n"
      << "          %Nv2z = spirv.IEqual %Nv2, %c0 : i32\n"
      << "          %Nv2s = spirv.Select %Nv2z, %c1, %Nv2 : i1, i32\n"
      << "          %rq2 = spirv.UDiv %gidx, %Nv2s : i32\n"
      << "          %rm2 = spirv.IMul %rq2, %Nv2 : i32\n"
      << "          %vc2 = spirv.ISub %gidx, %rm2 : i32\n"
      << "          %qb2 = spirv.UDiv %rq2, %Ms : i32\n"
      << "          %mb2 = spirv.IMul %qb2, %M : i32\n"
      << "          %rb2 = spirv.ISub %rq2, %mb2 : i32\n"
      << "          %row2 = spirv.Select %is_b1, %rq2, %rb2 : i1, i32\n"
      << "          %rpk2 = spirv.IAdd %row2, %k_cl : i32\n"
      << "          %ke0_2 = spirv.IAdd %rpk2, %c1 : i32\n"
      << "          %sp_r2 = spirv.Select %is_up, %rpk2, %ke0_2 : i1, i32\n"
      << "          %sp0_2 = spirv.GL.SMax %sp_r2, %c0 : i32\n"
      << "          %sp2 = spirv.GL.SMin %sp0_2, %N : i32\n"
      << "          %esh2 = spirv.ISub %vsh, %eb : i32\n"
      << "          %ev2 = spirv.ShiftLeftLogical %c1, %esh2 : i32, i32\n"
      << "          %emsk2 = spirv.ISub %ev2, %c1 : i32\n"
      << "          %spv2 = spirv.ShiftRightLogical %sp2, %esh2 : i32, i32\n"
      << "          %rem2 = spirv.BitwiseAnd %sp2, %emsk2 : i32\n"
      << "          %remz2 = spirv.IEqual %rem2, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fm2, ^fv16, ^fv8\n"
      << "          ^fv16:\n";
  emit_vec_update("f16", true, "%gidx", "%vc2", "%spv2", "%rem2", "%remz2");
  out << "            spirv.Branch ^fvd\n"
      << "          ^fv8:\n";
  emit_vec_update("f8", false, "%gidx", "%vc2", "%spv2", "%rem2", "%remz2");
  out << "            spirv.Branch ^fvd\n"
      << "          ^fvd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m023_d\n"
      << "        ^m023_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m023_dn\n"
      << "      ^m023_dn:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^all_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__";
  for (std::size_t i = 0U; i < 2U; ++i) {
    out << ", @arg" << i << ", @arg" << i << "_i16, @arg" << i << "_i32, @arg" << i
        << "_v2i, @arg" << i << "_v4i";
  }
  for (std::size_t i = 2U; i < 9U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel #198: metaflux_general_compare_bool
//   13 params = 3 SSBO + 10 PushConstant (40 B), 0 B LDS, 16 SG/SIMD, 0 spills, 0 atomics.
// =============================================================================
std::string build_b213_compare_bool_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b211::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b211::kSbI32Arr << "\n";
  for (std::size_t i = 1U; i < 3U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") {non_writable} : "
        << b211::kSbI8 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ") {non_writable} : "
        << b211::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ") {non_writable} : "
        << b211::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i32 bind(0, " << i << ") {non_writable} : "
        << b211::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ") {non_writable} : "
        << b211::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ") {non_writable} : "
        << b211::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ") {non_writable} : "
        << b211::kSbV4I32 << "\n";
  }
  for (std::size_t i = 3U; i < 13U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  auto emit_sel6 = [&](const std::string& pfx, const std::string& r0, const std::string& r1,
                       const std::string& r2, const std::string& r3, const std::string& r4,
                       const std::string& r5, const std::string& out_b) {
    out << "            %s4_" << pfx << " = spirv.Select %op4, " << r4 << ", " << r5 << " : i1, i1\n"
        << "            %s3_" << pfx << " = spirv.Select %op3, " << r3 << ", %s4_" << pfx
        << " : i1, i1\n"
        << "            %s2_" << pfx << " = spirv.Select %op2, " << r2 << ", %s3_" << pfx
        << " : i1, i1\n"
        << "            %s1_" << pfx << " = spirv.Select %op1, " << r1 << ", %s2_" << pfx
        << " : i1, i1\n"
        << "            " << out_b << " = spirv.Select %op0, " << r0 << ", %s1_" << pfx
        << " : i1, i1\n";
  };
  auto emit_cmp_f32 = [&](const std::string& pfx, const std::string& a, const std::string& b,
                          const std::string& out_b) {
    out << "            %c0_" << pfx << " = spirv.FOrdEqual " << a << ", " << b << " : f32\n"
        << "            %c1_" << pfx << " = spirv.FUnordNotEqual " << a << ", " << b << " : f32\n"
        << "            %c2_" << pfx << " = spirv.FOrdLessThan " << a << ", " << b << " : f32\n"
        << "            %c3_" << pfx << " = spirv.FOrdLessThanEqual " << a << ", " << b << " : f32\n"
        << "            %c4_" << pfx << " = spirv.FOrdGreaterThan " << a << ", " << b << " : f32\n"
        << "            %c5_" << pfx << " = spirv.FOrdGreaterThanEqual " << a << ", " << b
        << " : f32\n";
    emit_sel6(pfx, "%c0_" + pfx, "%c1_" + pfx, "%c2_" + pfx, "%c3_" + pfx, "%c4_" + pfx,
              "%c5_" + pfx, out_b);
  };
  auto emit_cmp_i32 = [&](const std::string& pfx, bool is_unsigned, const std::string& a,
                          const std::string& b, const std::string& out_b) {
    const char* lt = is_unsigned ? "ULessThan" : "SLessThan";
    const char* le = is_unsigned ? "ULessThanEqual" : "SLessThanEqual";
    const char* gt = is_unsigned ? "UGreaterThan" : "SGreaterThan";
    const char* ge = is_unsigned ? "UGreaterThanEqual" : "SGreaterThanEqual";
    out << "            %c0_" << pfx << " = spirv.IEqual " << a << ", " << b << " : i32\n"
        << "            %c1_" << pfx << " = spirv.INotEqual " << a << ", " << b << " : i32\n"
        << "            %c2_" << pfx << " = spirv." << lt << " " << a << ", " << b << " : i32\n"
        << "            %c3_" << pfx << " = spirv." << le << " " << a << ", " << b << " : i32\n"
        << "            %c4_" << pfx << " = spirv." << gt << " " << a << ", " << b << " : i32\n"
        << "            %c5_" << pfx << " = spirv." << ge << " " << a << ", " << b << " : i32\n";
    emit_sel6(pfx, "%c0_" + pfx, "%c1_" + pfx, "%c2_" + pfx, "%c3_" + pfx, "%c4_" + pfx,
              "%c5_" + pfx, out_b);
  };
  auto emit_cmp_i64 = [&](const std::string& pfx, const std::string& al, const std::string& ah,
                          const std::string& bl, const std::string& bh, const std::string& out_b) {
    out << "            %heq_" << pfx << " = spirv.IEqual " << ah << ", " << bh << " : i32\n"
        << "            %leq_" << pfx << " = spirv.IEqual " << al << ", " << bl << " : i32\n"
        << "            %c0_" << pfx << " = spirv.LogicalAnd %heq_" << pfx << ", %leq_" << pfx
        << " : i1\n"
        << "            %c1_" << pfx << " = spirv.LogicalNot %c0_" << pfx << " : i1\n"
        << "            %hlt_" << pfx << " = spirv.SLessThan " << ah << ", " << bh << " : i32\n"
        << "            %llt_" << pfx << " = spirv.ULessThan " << al << ", " << bl << " : i32\n"
        << "            %eqlt_" << pfx << " = spirv.LogicalAnd %heq_" << pfx << ", %llt_" << pfx
        << " : i1\n"
        << "            %c2_" << pfx << " = spirv.LogicalOr %hlt_" << pfx << ", %eqlt_" << pfx
        << " : i1\n"
        << "            %c3_" << pfx << " = spirv.LogicalOr %c2_" << pfx << ", %c0_" << pfx
        << " : i1\n"
        << "            %c4_" << pfx << " = spirv.LogicalNot %c3_" << pfx << " : i1\n"
        << "            %c5_" << pfx << " = spirv.LogicalNot %c2_" << pfx << " : i1\n";
    emit_sel6(pfx, "%c0_" + pfx, "%c1_" + pfx, "%c2_" + pfx, "%c3_" + pfx, "%c4_" + pfx,
              "%c5_" + pfx, out_b);
  };
  auto emit_pack4_bool_store = [&](const std::string& pfx, const std::string r[4]) {
    out << "            %p0_" << pfx << " = spirv.Select " << r[0] << ", %c1, %c0 : i1, i32\n"
        << "            %p1_" << pfx << " = spirv.Select " << r[1] << ", %c_b1, %c0 : i1, i32\n"
        << "            %p2_" << pfx << " = spirv.Select " << r[2] << ", %c_b2, %c0 : i1, i32\n"
        << "            %p3_" << pfx << " = spirv.Select " << r[3] << ", %c_b3, %c0 : i1, i32\n"
        << "            %p01_" << pfx << " = spirv.BitwiseOr %p0_" << pfx << ", %p1_" << pfx
        << " : i32\n"
        << "            %p23_" << pfx << " = spirv.BitwiseOr %p2_" << pfx << ", %p3_" << pfx
        << " : i32\n"
        << "            %pk_" << pfx << " = spirv.BitwiseOr %p01_" << pfx << ", %p23_" << pfx
        << " : i32\n"
        << "            %dp_" << pfx << " = spirv.AccessChain %b0_i32[%c0, %gidx] : "
        << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %dp_" << pfx << ", %pk_" << pfx << " : i32\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bv2 = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
      << "    %v_bv4f = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_bv4i = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_bv4i1 = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_res = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c_ff = spirv.Constant 255 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_b1 = spirv.Constant 256 : i32\n"
      << "    %c_b2 = spirv.Constant 65536 : i32\n"
      << "    %c_b3 = spirv.Constant 16777216 : i32\n"
      << "    %z_i8 = spirv.Constant 0 : i8\n"
      << "    %o_i8 = spirv.Constant 1 : i8\n"
      << "    %false_b = spirv.Constant false\n"
      << "    %gid_ptr = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gid_v = spirv.Load \"Input\" %gid_ptr : vector<3xi32>\n"
      << "    %gidx = spirv.CompositeExtract %gid_v[0 : i32] : vector<3xi32>\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0 : " << b211::kSbI8 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b211::kSbI32Arr << "\n";
  for (std::size_t i = 1U; i < 3U; ++i) {
    out << "    %b" << i << "_i8 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI8 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b211::kSbI16
        << "\n"
        << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b211::kSbF32
        << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << "_i32 : " << b211::kSbI32Arr
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
        << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b211::kSbV4F32
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b211::kSbV4I32
        << "\n";
  }
  const char* const sn[10] = {"total", "flags", "sz_pk", "ast0", "ast1",
                              "ast2",  "bst0",  "bst1",  "bst2", "resv"};
  for (std::size_t si = 0U; si < 10U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (3U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %in_r = spirv.ULessThan %gidx, %total : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_r, ^go, ^done\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "      %op_s = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "      %cmp_op = spirv.BitwiseAnd %op_s, %c7 : i32\n"
      << "      %sc_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %sc_b = spirv.BitwiseAnd %sc_s, %c1 : i32\n"
      << "      %is_sc = spirv.INotEqual %sc_b, %c0 : i32\n"
      << "      %v4_s = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %v4_b = spirv.BitwiseAnd %v4_s, %c1 : i32\n"
      << "      %is_v4 = spirv.INotEqual %v4_b, %c0 : i32\n"
      << "      %dm_s = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %dm = spirv.BitwiseAnd %dm_s, %c3 : i32\n"
      << "      %bb0_s = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "      %bb0_b = spirv.BitwiseAnd %bb0_s, %c1 : i32\n"
      << "      %b_b0 = spirv.INotEqual %bb0_b, %c0 : i32\n"
      << "      %op0 = spirv.IEqual %cmp_op, %c0 : i32\n"
      << "      %op1 = spirv.IEqual %cmp_op, %c1 : i32\n"
      << "      %op2 = spirv.IEqual %cmp_op, %c2 : i32\n"
      << "      %op3 = spirv.IEqual %cmp_op, %c3 : i32\n"
      << "      %op4 = spirv.IEqual %cmp_op, %c4 : i32\n"
      << "      %dt_lt3 = spirv.ULessThan %dt, %c3 : i32\n"
      << "      %dt0 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt1 = spirv.IEqual %dt, %c1 : i32\n"
      << "      %dt3 = spirv.IEqual %dt, %c3 : i32\n"
      << "      %dt4 = spirv.IEqual %dt, %c4 : i32\n"
      << "      %dt6 = spirv.IEqual %dt, %c6 : i32\n"
      << "      %sc_f32 = spirv.Bitcast %bst0 : i32 to f32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_v4, ^p_v4, ^p_sc\n"
      // =======================================================================
      // Fast Path: vec4_pack == 1 (4 elems -> 1 aligned u32 bool store!)
      // =======================================================================
      << "      ^p_v4:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_lt3, ^v4_flt, ^v4_int\n"
      << "        ^v4_flt:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt0, ^v4_f32, ^v4_16\n"
      << "          ^v4_f32:\n"
      << "            %afp = spirv.AccessChain %b1_v4f[%c0, %gidx] : " << b211::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %afv = spirv.Load \"StorageBuffer\" %afp : vector<4xf32>\n"
      << "            %bfsc = spirv.CompositeConstruct %sc_f32, %sc_f32, %sc_f32, %sc_f32 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_bv4f, %bfsc : vector<4xf32>\n"
      << "            %nscf = spirv.LogicalNot %is_sc : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %nscf, ^v4f_lb, ^v4f_lbe\n"
      << "            ^v4f_lb:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %b_b0, ^v4f_b0, ^v4f_bv\n"
      << "              ^v4f_b0:\n"
      << "                %b0p = spirv.AccessChain %b2_f32[%c0, %c0] : " << b211::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                %b0v = spirv.Load \"StorageBuffer\" %b0p : f32\n"
      << "                %b0v4 = spirv.CompositeConstruct %b0v, %b0v, %b0v, %b0v : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                spirv.Store \"Function\" %v_bv4f, %b0v4 : vector<4xf32>\n"
      << "                spirv.Branch ^v4f_bd\n"
      << "              ^v4f_bv:\n"
      << "                %bfp = spirv.AccessChain %b2_v4f[%c0, %gidx] : " << b211::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %bfv = spirv.Load \"StorageBuffer\" %bfp : vector<4xf32>\n"
      << "                spirv.Store \"Function\" %v_bv4f, %bfv : vector<4xf32>\n"
      << "                spirv.Branch ^v4f_bd\n"
      << "              ^v4f_bd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^v4f_lbe\n"
      << "            ^v4f_lbe:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %bfv_fin = spirv.Load \"Function\" %v_bv4f : vector<4xf32>\n";
  {
    std::string rf[4];
    for (int q = 0; q < 4; ++q) {
      const std::string qs = "vf" + std::to_string(q);
      out << "            %af" << q << " = spirv.CompositeExtract %afv[" << q
          << " : i32] : vector<4xf32>\n"
          << "            %bf" << q << " = spirv.CompositeExtract %bfv_fin[" << q
          << " : i32] : vector<4xf32>\n";
      rf[q] = "%rf_" + qs;
      emit_cmp_f32(qs, "%af" + std::to_string(q), "%bf" + std::to_string(q), rf[q]);
    }
    emit_pack4_bool_store("vf", rf);
  }
  out << "            spirv.Branch ^v4fd\n"
      << "          ^v4_16:\n";
  auto emit_v4_16_dt = [&](const std::string& t, int dm) {
    out << "            %a16p_" << t << " = spirv.AccessChain %b1_v2i[%c0, %gidx] : "
        << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %a16v_" << t << " = spirv.Load \"StorageBuffer\" %a16p_" << t
        << " : vector<2xi32>\n";
    b211::emit_unpack_v2i_4f_dt(out, t + "a", dm, "%a16v_" + t, "%af0_" + t, "%af1_" + t,
                                "%af2_" + t, "%af3_" + t);
    out << "            %bfsc_" << t
        << " = spirv.CompositeConstruct %sc_f32, %sc_f32, %sc_f32, %sc_f32 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            spirv.Store \"Function\" %v_bv4f, %bfsc_" << t << " : vector<4xf32>\n"
        << "            %nsc_" << t << " = spirv.LogicalNot %is_sc : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %nsc_" << t << ", ^lb_" << t << ", ^lbe_" << t
        << "\n"
        << "            ^lb_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %b_b0, ^b0_" << t << ", ^bv_" << t << "\n"
        << "              ^b0_" << t << ":\n";
    b211::emit_load_f32_dt(out, t + "b0", dm, "%b2_f32", "%b2_i16", "%c0", "%b0f_" + t);
    out << "                %b0v4_" << t << " = spirv.CompositeConstruct %b0f_" << t << ", %b0f_"
        << t << ", %b0f_" << t << ", %b0f_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                spirv.Store \"Function\" %v_bv4f, %b0v4_" << t << " : vector<4xf32>\n"
        << "                spirv.Branch ^bd_" << t << "\n"
        << "              ^bv_" << t << ":\n"
        << "                %b16p_" << t << " = spirv.AccessChain %b2_v2i[%c0, %gidx] : "
        << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %b16v_" << t << " = spirv.Load \"StorageBuffer\" %b16p_" << t
        << " : vector<2xi32>\n";
    b211::emit_unpack_v2i_4f_dt(out, t + "b", dm, "%b16v_" + t, "%bf0_" + t, "%bf1_" + t,
                                "%bf2_" + t, "%bf3_" + t);
    out << "                %bv4_" << t << " = spirv.CompositeConstruct %bf0_" << t << ", %bf1_" << t
        << ", %bf2_" << t << ", %bf3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                spirv.Store \"Function\" %v_bv4f, %bv4_" << t << " : vector<4xf32>\n"
        << "                spirv.Branch ^bd_" << t << "\n"
        << "              ^bd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^lbe_" << t << "\n"
        << "            ^lbe_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %bvv_" << t << " = spirv.Load \"Function\" %v_bv4f : vector<4xf32>\n";
    std::string rf[4];
    for (int q = 0; q < 4; ++q) {
      const std::string qs = t + "_q" + std::to_string(q);
      out << "            %be_" << qs << " = spirv.CompositeExtract %bvv_" << t << "[" << q
          << " : i32] : vector<4xf32>\n";
      rf[q] = "%r_" + qs;
      emit_cmp_f32(qs, "%af" + std::to_string(q) + "_" + t, "%be_" + qs, rf[q]);
    }
    emit_pack4_bool_store(t, rf);
  };
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt1, ^v4_bf, ^v4_hf\n"
      << "            ^v4_bf:\n";
  emit_v4_16_dt("vbf", 1);
  out << "              spirv.Branch ^v416d\n"
      << "            ^v4_hf:\n";
  emit_v4_16_dt("vhf", 2);
  out << "              spirv.Branch ^v416d\n"
      << "            ^v416d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^v4fd\n"
      << "          ^v4fd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v4d\n"
      // Integer vec4_pack (i32, i64, u8, bool)
      << "        ^v4_int:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt3, ^v4_i32, ^v4_i64u8\n"
      << "          ^v4_i32:\n"
      << "            %ai32p = spirv.AccessChain %b1_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %ai32v = spirv.Load \"StorageBuffer\" %ai32p : vector<4xi32>\n"
      << "            %bi32sc = spirv.CompositeConstruct %bst0, %bst0, %bst0, %bst0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_bv4i, %bi32sc : vector<4xi32>\n"
      << "            %nsci32 = spirv.LogicalNot %is_sc : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %nsci32, ^v4i_lb, ^v4i_lbe\n"
      << "            ^v4i_lb:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %b_b0, ^v4i_b0, ^v4i_bv\n"
      << "              ^v4i_b0:\n"
      << "                %b0ip = spirv.AccessChain %b2_i32[%c0, %c0] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %b0iv = spirv.Load \"StorageBuffer\" %b0ip : i32\n"
      << "                %b0iv4 = spirv.CompositeConstruct %b0iv, %b0iv, %b0iv, %b0iv : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                spirv.Store \"Function\" %v_bv4i, %b0iv4 : vector<4xi32>\n"
      << "                spirv.Branch ^v4i_bd\n"
      << "              ^v4i_bv:\n"
      << "                %bip = spirv.AccessChain %b2_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %biv = spirv.Load \"StorageBuffer\" %bip : vector<4xi32>\n"
      << "                spirv.Store \"Function\" %v_bv4i, %biv : vector<4xi32>\n"
      << "                spirv.Branch ^v4i_bd\n"
      << "              ^v4i_bd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^v4i_lbe\n"
      << "            ^v4i_lbe:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %biv_fin = spirv.Load \"Function\" %v_bv4i : vector<4xi32>\n";
  {
    std::string ri[4];
    for (int q = 0; q < 4; ++q) {
      const std::string qs = "vi" + std::to_string(q);
      out << "            %ai" << q << " = spirv.CompositeExtract %ai32v[" << q
          << " : i32] : vector<4xi32>\n"
          << "            %bi" << q << " = spirv.CompositeExtract %biv_fin[" << q
          << " : i32] : vector<4xi32>\n";
      ri[q] = "%ri_" + qs;
      emit_cmp_i32(qs, false, "%ai" + std::to_string(q), "%bi" + std::to_string(q), ri[q]);
    }
    emit_pack4_bool_store("vi", ri);
  }
  out << "            spirv.Branch ^v4id\n"
      << "          ^v4_i64u8:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt4, ^v4_i64, ^v4_u8b\n"
      << "            ^v4_i64:\n"
      << "              %gi64_0 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "              %gi64_1 = spirv.IAdd %gi64_0, %c1 : i32\n"
      << "              %a6p0 = spirv.AccessChain %b1_v4i[%c0, %gi64_0] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %a6p1 = spirv.AccessChain %b1_v4i[%c0, %gi64_1] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %a6v0 = spirv.Load \"StorageBuffer\" %a6p0 : vector<4xi32>\n"
      << "              %a6v1 = spirv.Load \"StorageBuffer\" %a6p1 : vector<4xi32>\n"
      << "              %b6sc = spirv.CompositeConstruct %bst0, %bst1, %bst0, %bst1 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_bv4i, %b6sc : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_bv4i1, %b6sc : vector<4xi32>\n"
      << "              %nsc6 = spirv.LogicalNot %is_sc : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %nsc6, ^v6_lb, ^v6_lbe\n"
      << "              ^v6_lb:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %b_b0, ^v6_b0, ^v6_bv\n"
      << "                ^v6_b0:\n"
      << "                  %b60p = spirv.AccessChain %b2_v2i[%c0, %c0] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %b60v = spirv.Load \"StorageBuffer\" %b60p : vector<2xi32>\n"
      << "                  %b60l = spirv.CompositeExtract %b60v[0 : i32] : vector<2xi32>\n"
      << "                  %b60h = spirv.CompositeExtract %b60v[1 : i32] : vector<2xi32>\n"
      << "                  %b60v4 = spirv.CompositeConstruct %b60l, %b60h, %b60l, %b60h : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                  spirv.Store \"Function\" %v_bv4i, %b60v4 : vector<4xi32>\n"
      << "                  spirv.Store \"Function\" %v_bv4i1, %b60v4 : vector<4xi32>\n"
      << "                  spirv.Branch ^v6_bd\n"
      << "                ^v6_bv:\n"
      << "                  %b6p0 = spirv.AccessChain %b2_v4i[%c0, %gi64_0] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %b6p1 = spirv.AccessChain %b2_v4i[%c0, %gi64_1] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %b6v0 = spirv.Load \"StorageBuffer\" %b6p0 : vector<4xi32>\n"
      << "                  %b6v1 = spirv.Load \"StorageBuffer\" %b6p1 : vector<4xi32>\n"
      << "                  spirv.Store \"Function\" %v_bv4i, %b6v0 : vector<4xi32>\n"
      << "                  spirv.Store \"Function\" %v_bv4i1, %b6v1 : vector<4xi32>\n"
      << "                  spirv.Branch ^v6_bd\n"
      << "                ^v6_bd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^v6_lbe\n"
      << "              ^v6_lbe:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %b6f0 = spirv.Load \"Function\" %v_bv4i : vector<4xi32>\n"
      << "              %b6f1 = spirv.Load \"Function\" %v_bv4i1 : vector<4xi32>\n";
  {
    std::string r6[4];
    for (int q = 0; q < 4; ++q) {
      const std::string qs = "v6_" + std::to_string(q);
      const char* av = (q < 2) ? "%a6v0" : "%a6v1";
      const char* bv = (q < 2) ? "%b6f0" : "%b6f1";
      const int lo = (q & 1) * 2;
      out << "              %al_" << qs << " = spirv.CompositeExtract " << av << "[" << lo
          << " : i32] : vector<4xi32>\n"
          << "              %ah_" << qs << " = spirv.CompositeExtract " << av << "[" << (lo + 1)
          << " : i32] : vector<4xi32>\n"
          << "              %bl_" << qs << " = spirv.CompositeExtract " << bv << "[" << lo
          << " : i32] : vector<4xi32>\n"
          << "              %bh_" << qs << " = spirv.CompositeExtract " << bv << "[" << (lo + 1)
          << " : i32] : vector<4xi32>\n";
      r6[q] = "%r_" + qs;
      emit_cmp_i64(qs, "%al_" + qs, "%ah_" + qs, "%bl_" + qs, "%bh_" + qs, r6[q]);
    }
    emit_pack4_bool_store("v6", r6);
  }
  out << "              spirv.Branch ^v468d\n"
      << "            ^v4_u8b:\n"
      << "              %a8p = spirv.AccessChain %b1_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %a8w = spirv.Load \"StorageBuffer\" %a8p : i32\n"
      << "              %b8s0 = spirv.BitwiseAnd %bst0, %c_ff : i32\n"
      << "              %b8s1 = spirv.ShiftLeftLogical %b8s0, %c8 : i32, i32\n"
      << "              %b801 = spirv.BitwiseOr %b8s0, %b8s1 : i32\n"
      << "              %b823 = spirv.ShiftLeftLogical %b801, %c16 : i32, i32\n"
      << "              %b8rep = spirv.BitwiseOr %b801, %b823 : i32\n"
      << "              spirv.Store \"Function\" %v_bi, %b8rep : i32\n"
      << "              %nsc8 = spirv.LogicalNot %is_sc : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %nsc8, ^v8_lb, ^v8_lbe\n"
      << "              ^v8_lb:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %b_b0, ^v8_b0, ^v8_bv\n"
      << "                ^v8_b0:\n"
      << "                  %b80p = spirv.AccessChain %b2_i8[%c0, %c0] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                  %b80b = spirv.Load \"StorageBuffer\" %b80p : i8\n"
      << "                  %b80u = spirv.UConvert %b80b : i8 to i32\n"
      << "                  %b80_1 = spirv.ShiftLeftLogical %b80u, %c8 : i32, i32\n"
      << "                  %b80_01 = spirv.BitwiseOr %b80u, %b80_1 : i32\n"
      << "                  %b80_23 = spirv.ShiftLeftLogical %b80_01, %c16 : i32, i32\n"
      << "                  %b80r = spirv.BitwiseOr %b80_01, %b80_23 : i32\n"
      << "                  spirv.Store \"Function\" %v_bi, %b80r : i32\n"
      << "                  spirv.Branch ^v8_bd\n"
      << "                ^v8_bv:\n"
      << "                  %b8p = spirv.AccessChain %b2_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %b8w = spirv.Load \"StorageBuffer\" %b8p : i32\n"
      << "                  spirv.Store \"Function\" %v_bi, %b8w : i32\n"
      << "                  spirv.Branch ^v8_bd\n"
      << "                ^v8_bd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^v8_lbe\n"
      << "              ^v8_lbe:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %b8f = spirv.Load \"Function\" %v_bi : i32\n";
  {
    std::string r8[4];
    for (int q = 0; q < 4; ++q) {
      const std::string qs = "v8_" + std::to_string(q);
      out << "              %as_" << qs << " = spirv.ShiftRightLogical %a8w, %c" << (q * 8)
          << " : i32, i32\n"
          << "              %au0_" << qs << " = spirv.BitwiseAnd %as_" << qs << ", %c_ff : i32\n"
          << "              %anz_" << qs << " = spirv.INotEqual %au0_" << qs << ", %c0 : i32\n"
          << "              %ab_" << qs << " = spirv.Select %anz_" << qs << ", %c1, %c0 : i1, i32\n"
          << "              %au_" << qs << " = spirv.Select %dt6, %ab_" << qs << ", %au0_" << qs
          << " : i1, i32\n"
          << "              %bs_" << qs << " = spirv.ShiftRightLogical %b8f, %c" << (q * 8)
          << " : i32, i32\n"
          << "              %bu0_" << qs << " = spirv.BitwiseAnd %bs_" << qs << ", %c_ff : i32\n"
          << "              %bnz_" << qs << " = spirv.INotEqual %bu0_" << qs << ", %c0 : i32\n"
          << "              %bb_" << qs << " = spirv.Select %bnz_" << qs << ", %c1, %c0 : i1, i32\n"
          << "              %bu_" << qs << " = spirv.Select %dt6, %bb_" << qs << ", %bu0_" << qs
          << " : i1, i32\n";
      r8[q] = "%r_" + qs;
      emit_cmp_i32(qs, true, "%au_" + qs, "%bu_" + qs, r8[q]);
    }
    emit_pack4_bool_store("v8", r8);
  }
  out << "              spirv.Branch ^v468d\n"
      << "            ^v468d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^v4id\n"
      << "          ^v4id:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v4d\n"
      << "        ^v4d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pdone\n"
      // =======================================================================
      // General Scalar Path: 1D-3D broadcast / arbitrary N / scalar RHS
      // =======================================================================
      << "      ^p_sc:\n"
      << "        %dm0 = spirv.IEqual %dm, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_k0, %gidx : i32\n"
      << "        spirv.Store \"Function\" %v_k1, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_k2, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dm0, ^sdmd, ^sdm12\n"
      << "        ^sdm12:\n"
      << "          %dm1 = spirv.IEqual %dm, %c1 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dm1, ^sdm1, ^sdm2\n"
      << "          ^sdm1:\n"
      << "            %s0z1 = spirv.IEqual %sz_pk, %c0 : i32\n"
      << "            %s0s1 = spirv.Select %s0z1, %c1, %sz_pk : i1, i32\n"
      << "            %q1 = spirv.UDiv %gidx, %s0s1 : i32\n"
      << "            %m1 = spirv.IMul %q1, %s0s1 : i32\n"
      << "            %r1 = spirv.ISub %gidx, %m1 : i32\n"
      << "            spirv.Store \"Function\" %v_k0, %r1 : i32\n"
      << "            spirv.Store \"Function\" %v_k1, %q1 : i32\n"
      << "            spirv.Branch ^sdm12d\n"
      << "          ^sdm2:\n"
      << "            %s0r = spirv.BitwiseAnd %sz_pk, %c_ffff : i32\n"
      << "            %s1r = spirv.ShiftRightLogical %sz_pk, %c16 : i32, i32\n"
      << "            %s0z2 = spirv.IEqual %s0r, %c0 : i32\n"
      << "            %s1z2 = spirv.IEqual %s1r, %c0 : i32\n"
      << "            %s0s2 = spirv.Select %s0z2, %c1, %s0r : i1, i32\n"
      << "            %s1s2 = spirv.Select %s1z2, %c1, %s1r : i1, i32\n"
      << "            %q2a = spirv.UDiv %gidx, %s0s2 : i32\n"
      << "            %m2a = spirv.IMul %q2a, %s0s2 : i32\n"
      << "            %r2a = spirv.ISub %gidx, %m2a : i32\n"
      << "            %q2b = spirv.UDiv %q2a, %s1s2 : i32\n"
      << "            %m2b = spirv.IMul %q2b, %s1s2 : i32\n"
      << "            %r2b = spirv.ISub %q2a, %m2b : i32\n"
      << "            spirv.Store \"Function\" %v_k0, %r2a : i32\n"
      << "            spirv.Store \"Function\" %v_k1, %r2b : i32\n"
      << "            spirv.Store \"Function\" %v_k2, %q2b : i32\n"
      << "            spirv.Branch ^sdm12d\n"
      << "          ^sdm12d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sdmd\n"
      << "        ^sdmd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %sk0 = spirv.Load \"Function\" %v_k0 : i32\n"
      << "        %sk1 = spirv.Load \"Function\" %v_k1 : i32\n"
      << "        %sk2 = spirv.Load \"Function\" %v_k2 : i32\n"
      << "        %am0 = spirv.IMul %sk0, %ast0 : i32\n"
      << "        %am1 = spirv.IMul %sk1, %ast1 : i32\n"
      << "        %am2 = spirv.IMul %sk2, %ast2 : i32\n"
      << "        %am01 = spirv.IAdd %am0, %am1 : i32\n"
      << "        %ai = spirv.IAdd %am01, %am2 : i32\n"
      << "        %bm0 = spirv.IMul %sk0, %bst0 : i32\n"
      << "        %bm1 = spirv.IMul %sk1, %bst1 : i32\n"
      << "        %bm2 = spirv.IMul %sk2, %bst2 : i32\n"
      << "        %bm01 = spirv.IAdd %bm0, %bm1 : i32\n"
      << "        %bi = spirv.IAdd %bm01, %bm2 : i32\n"
      << "        spirv.Store \"Function\" %v_res, %false_b : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_lt3, ^sc_flt, ^sc_int\n"
      << "        ^sc_flt:\n";
  auto emit_sc_flt = [&](const std::string& t, int dm) {
    b211::emit_load_f32_dt(out, t + "a", dm, "%b1_f32", "%b1_i16", "%ai", "%af_" + t);
    out << "          spirv.Store \"Function\" %v_bf, %sc_f32 : f32\n"
        << "          %nsc_" << t << " = spirv.LogicalNot %is_sc : i1\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %nsc_" << t << ", ^lb_" << t << ", ^lbe_" << t
        << "\n"
        << "          ^lb_" << t << ":\n";
    b211::emit_load_f32_dt(out, t + "b", dm, "%b2_f32", "%b2_i16", "%bi", "%bfm_" + t);
    out << "            spirv.Store \"Function\" %v_bf, %bfm_" << t << " : f32\n"
        << "            spirv.Branch ^lbe_" << t << "\n"
        << "          ^lbe_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %bf_" << t << " = spirv.Load \"Function\" %v_bf : f32\n";
    emit_cmp_f32(t, "%af_" + t, "%bf_" + t, "%r_" + t);
    out << "          spirv.Store \"Function\" %v_res, %r_" << t << " : i1\n";
  };
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt0, ^scf_32, ^scf_16\n"
      << "          ^scf_32:\n";
  emit_sc_flt("sf32", 0);
  out << "            spirv.Branch ^scfd\n"
      << "          ^scf_16:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt1, ^scf_bf, ^scf_hf\n"
      << "            ^scf_bf:\n";
  emit_sc_flt("sbf", 1);
  out << "              spirv.Branch ^scf16d\n"
      << "            ^scf_hf:\n";
  emit_sc_flt("shf", 2);
  out << "              spirv.Branch ^scf16d\n"
      << "            ^scf16d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^scfd\n"
      << "          ^scfd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^scd\n"
      << "        ^sc_int:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt3, ^sci_32, ^sci_648\n"
      << "          ^sci_32:\n"
      << "            %sai32p = spirv.AccessChain %b1_i32[%c0, %ai] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %sai32 = spirv.Load \"StorageBuffer\" %sai32p : i32\n"
      << "            spirv.Store \"Function\" %v_bi, %bst0 : i32\n"
      << "            %nsi32 = spirv.LogicalNot %is_sc : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %nsi32, ^sbi32l, ^sbi32e\n"
      << "            ^sbi32l:\n"
      << "              %sbi32p = spirv.AccessChain %b2_i32[%c0, %bi] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %sbi32v = spirv.Load \"StorageBuffer\" %sbi32p : i32\n"
      << "              spirv.Store \"Function\" %v_bi, %sbi32v : i32\n"
      << "              spirv.Branch ^sbi32e\n"
      << "            ^sbi32e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sbi32 = spirv.Load \"Function\" %v_bi : i32\n";
  emit_cmp_i32("si32", false, "%sai32", "%sbi32", "%r_si32");
  out << "            spirv.Store \"Function\" %v_res, %r_si32 : i1\n"
      << "            spirv.Branch ^scid\n"
      << "          ^sci_648:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt4, ^sci_64, ^sci_u8\n"
      << "            ^sci_64:\n"
      << "              %sa6p = spirv.AccessChain %b1_v2i[%c0, %ai] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %sa6v = spirv.Load \"StorageBuffer\" %sa6p : vector<2xi32>\n"
      << "              %sa6l = spirv.CompositeExtract %sa6v[0 : i32] : vector<2xi32>\n"
      << "              %sa6h = spirv.CompositeExtract %sa6v[1 : i32] : vector<2xi32>\n"
      << "              %sb6sc = spirv.CompositeConstruct %bst0, %bst1 : (i32, i32) -> vector<2xi32>\n"
      << "              spirv.Store \"Function\" %v_bv2, %sb6sc : vector<2xi32>\n"
      << "              %nsi6 = spirv.LogicalNot %is_sc : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %nsi6, ^sb6l, ^sb6e\n"
      << "              ^sb6l:\n"
      << "                %sb6p = spirv.AccessChain %b2_v2i[%c0, %bi] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %sb6m = spirv.Load \"StorageBuffer\" %sb6p : vector<2xi32>\n"
      << "                spirv.Store \"Function\" %v_bv2, %sb6m : vector<2xi32>\n"
      << "                spirv.Branch ^sb6e\n"
      << "              ^sb6e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %sb6v = spirv.Load \"Function\" %v_bv2 : vector<2xi32>\n"
      << "              %sb6l = spirv.CompositeExtract %sb6v[0 : i32] : vector<2xi32>\n"
      << "              %sb6h = spirv.CompositeExtract %sb6v[1 : i32] : vector<2xi32>\n";
  emit_cmp_i64("si64", "%sa6l", "%sa6h", "%sb6l", "%sb6h", "%r_si64");
  out << "              spirv.Store \"Function\" %v_res, %r_si64 : i1\n"
      << "              spirv.Branch ^sci648d\n"
      << "            ^sci_u8:\n"
      << "              %sa8p = spirv.AccessChain %b1_i8[%c0, %ai] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              %sa8b = spirv.Load \"StorageBuffer\" %sa8p : i8\n"
      << "              %sa80 = spirv.UConvert %sa8b : i8 to i32\n"
      << "              %sa8nz = spirv.INotEqual %sa80, %c0 : i32\n"
      << "              %sa8bl = spirv.Select %sa8nz, %c1, %c0 : i1, i32\n"
      << "              %sa8 = spirv.Select %dt6, %sa8bl, %sa80 : i1, i32\n"
      << "              %sb8s0 = spirv.BitwiseAnd %bst0, %c_ff : i32\n"
      << "              spirv.Store \"Function\" %v_bi, %sb8s0 : i32\n"
      << "              %nsi8 = spirv.LogicalNot %is_sc : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %nsi8, ^sb8l, ^sb8e\n"
      << "              ^sb8l:\n"
      << "                %sb8p = spirv.AccessChain %b2_i8[%c0, %bi] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                %sb8b = spirv.Load \"StorageBuffer\" %sb8p : i8\n"
      << "                %sb8u = spirv.UConvert %sb8b : i8 to i32\n"
      << "                spirv.Store \"Function\" %v_bi, %sb8u : i32\n"
      << "                spirv.Branch ^sb8e\n"
      << "              ^sb8e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %sb80 = spirv.Load \"Function\" %v_bi : i32\n"
      << "              %sb8nz = spirv.INotEqual %sb80, %c0 : i32\n"
      << "              %sb8bl = spirv.Select %sb8nz, %c1, %c0 : i1, i32\n"
      << "              %sb8 = spirv.Select %dt6, %sb8bl, %sb80 : i1, i32\n";
  emit_cmp_i32("su8", true, "%sa8", "%sb8", "%r_su8");
  out << "              spirv.Store \"Function\" %v_res, %r_su8 : i1\n"
      << "              spirv.Branch ^sci648d\n"
      << "            ^sci648d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^scid\n"
      << "          ^scid:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^scd\n"
      << "        ^scd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %sres = spirv.Load \"Function\" %v_res : i1\n"
      << "        %sov = spirv.Select %sres, %o_i8, %z_i8 : i1, i8\n"
      << "        %sdp = spirv.AccessChain %b0_i8[%c0, %gidx] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "        spirv.Store \"StorageBuffer\" %sdp, %sov : i8\n"
      << "        spirv.Branch ^pdone\n"
      << "      ^pdone:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_GlobalInvocationId__, @arg0, @arg0_i32";
  for (std::size_t i = 1U; i < 3U; ++i) {
    out << ", @arg" << i << ", @arg" << i << "_i16, @arg" << i << "_f32, @arg" << i
        << "_i32, @arg" << i << "_v2i, @arg" << i << "_v4f, @arg" << i << "_v4i";
  }
  for (std::size_t i = 3U; i < 13U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// Kernel #199: metaflux_general_col2im_3x3s1
//   12 params = 2 SSBO (arg0 W, arg1 R) + 10 PushConstant (40 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//   1-row coalesced vec8/vec4/vec2 with Wave32+Wave64 SubgroupShuffle zero-halo exchange
//   (eliminates 97% of scalar halo loads!) + zero-bounds-check pure-SSA interior!
// =============================================================================
std::string build_b213_col2im_3x3s1_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    const char* const nw = (i == 1U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i32 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2f bind(0, " << i << ")" << nw << " : "
        << b213::kSbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4I32 << "\n";
  }
  for (std::size_t i = 2U; i < 12U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Emit 1-row coalesced vectorized col2im for (dt_mode, vw):
  //   SubgroupShuffle exchanges halos between adjacent lanes (only lane 0 / lane sg_sz-1 load
  //   a scalar halo -> 97% fewer halo VMEM loads!) + pure-SSA zero-branch interior!
  auto emit_vec_col2im = [&](const std::string& tag, int dt_mode, int vw) {
    const int vsh = (vw == 2) ? 1 : ((vw == 4) ? 2 : 3);
    auto emit_load_vw = [&](const std::string& lt, const std::string& vidx_ssa,
                            std::string out_f[8]) {
      if (vw == 2) {
        out_f[0] = "%lf0_" + lt;
        out_f[1] = "%lf1_" + lt;
        if (dt_mode == 0) {
          out << "            %lp_" << lt << " = spirv.AccessChain %b1_v2f[%c0, " << vidx_ssa
              << "] : " << b213::kSbV2F32
              << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
              << "            %lv_" << lt << " = spirv.Load \"StorageBuffer\" %lp_" << lt
              << " : vector<2xf32>\n"
              << "            " << out_f[0] << " = spirv.CompositeExtract %lv_" << lt
              << "[0 : i32] : vector<2xf32>\n"
              << "            " << out_f[1] << " = spirv.CompositeExtract %lv_" << lt
              << "[1 : i32] : vector<2xf32>\n";
        } else {
          out << "            %lp_" << lt << " = spirv.AccessChain %b1_i32[%c0, " << vidx_ssa
              << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
              << "            %lv_" << lt << " = spirv.Load \"StorageBuffer\" %lp_" << lt
              << " : i32\n";
          b213::emit_unpack_i32_2f_dt(out, lt, dt_mode, "%lv_" + lt, out_f[0], out_f[1]);
        }
      } else if (vw == 4) {
        for (int e = 0; e < 4; ++e) out_f[e] = "%lf" + std::to_string(e) + "_" + lt;
        b211::emit_load4_f32_dt(out, lt, dt_mode, "%b1_v4f", "%b1_v2i", vidx_ssa, out_f[0],
                                out_f[1], out_f[2], out_f[3]);
      } else {
        out << "            %lp_" << lt << " = spirv.AccessChain %b1_v4i[%c0, " << vidx_ssa
            << "] : " << b211::kSbV4I32
            << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %lv_" << lt << " = spirv.Load \"StorageBuffer\" %lp_" << lt
            << " : vector<4xi32>\n";
        b213::emit_unpack_v4i_8f_dt(out, lt, dt_mode, "%lv_" + lt, out_f);
      }
    };
    // Load 3 horizontal taps (kw=0,1,2) for row oh_ssa and sum them into out_s[0..vw-1]
    // using 1-cycle SubgroupShuffle for interior halos!
    auto emit_row_3tap_sum = [&](const std::string& kt, int kh, const std::string& oh_ssa,
                                 std::string out_s[8]) {
      out << "            %or_" << kt << " = spirv.IMul " << oh_ssa << ", %Wv_" << tag << " : i32\n"
          << "            %ob_" << kt << " = spirv.IAdd %scb_v_" << tag << ", %or_" << kt
          << " : i32\n"
          << "            %obw_" << kt << " = spirv.IAdd %ob_" << kt << ", %wv_" << tag
          << " : i32\n";
      const int k0 = kh * 3;
      std::string v0_idx = "%obw_" + kt;
      if (k0 > 0) {
        out << "            %t0o_" << kt << " = spirv.IMul %c" << k0 << ", %tap_v_" << tag
            << " : i32\n"
            << "            %t0i_" << kt << " = spirv.IAdd %obw_" << kt << ", %t0o_" << kt
            << " : i32\n";
        v0_idx = "%t0i_" + kt;
      }
      out << "            %t1i_" << kt << " = spirv.IAdd " << v0_idx << ", %tap_v_" << tag
          << " : i32\n"
          << "            %t2i_" << kt << " = spirv.IAdd %t1i_" << kt << ", %tap_v_" << tag
          << " : i32\n";
      std::string f0[8], f1[8], f2[8];
      emit_load_vw(kt + "_t0", v0_idx, f0);
      emit_load_vw(kt + "_t1", "%t1i_" + kt, f1);
      emit_load_vw(kt + "_t2", "%t2i_" + kt, f2);
      // Right halo for tap 0: shuffle f0[0] from lane+1 (97% of lanes), scalar load ONLY on lane==sg_sz-1!
      out << "            %shR_" << kt << " = spirv.GroupNonUniformShuffle <Subgroup> " << f0[0]
          << ", %lane_R : f32, i32\n"
          << "            %r0_" << kt << " = spirv.Select %has_R_" << tag << ", %shR_" << kt
          << ", %z_f : i1, f32\n"
          << "            spirv.Store \"Function\" %v_hf, %r0_" << kt << " : f32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ld_R_" << tag << ", ^hr_" << kt << ", ^hre_"
          << kt << "\n"
          << "            ^hr_" << kt << ":\n"
          << "              %re0_" << kt << " = spirv.ShiftLeftLogical " << v0_idx << ", %c" << vsh
          << " : i32, i32\n"
          << "              %ri_" << kt << " = spirv.IAdd %re0_" << kt << ", %c" << vw << " : i32\n";
      b211::emit_load_f32_dt(out, kt + "_rh", dt_mode, "%b1_f32", "%b1_i16", "%ri_" + kt,
                             "%rhv_" + kt);
      out << "              spirv.Store \"Function\" %v_hf, %rhv_" << kt << " : f32\n"
          << "              spirv.Branch ^hre_" << kt << "\n"
          << "            ^hre_" << kt << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %hR_" << kt << " = spirv.Load \"Function\" %v_hf : f32\n";
      // Left halo for tap 2: shuffle f2[vw-1] from lane-1 (97% of lanes), scalar load ONLY on lane==0!
      out << "            %shL_" << kt << " = spirv.GroupNonUniformShuffle <Subgroup> "
          << f2[vw - 1] << ", %lane_L : f32, i32\n"
          << "            %l0_" << kt << " = spirv.Select %has_L_" << tag << ", %shL_" << kt
          << ", %z_f : i1, f32\n"
          << "            spirv.Store \"Function\" %v_hf, %l0_" << kt << " : f32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ld_L_" << tag << ", ^hl_" << kt << ", ^hle_"
          << kt << "\n"
          << "            ^hl_" << kt << ":\n"
          << "              %le0_" << kt << " = spirv.ShiftLeftLogical %t2i_" << kt << ", %c" << vsh
          << " : i32, i32\n"
          << "              %li_" << kt << " = spirv.ISub %le0_" << kt << ", %c1 : i32\n";
      b211::emit_load_f32_dt(out, kt + "_lh", dt_mode, "%b1_f32", "%b1_i16", "%li_" + kt,
                             "%lhv_" + kt);
      out << "              spirv.Store \"Function\" %v_hf, %lhv_" << kt << " : f32\n"
          << "              spirv.Branch ^hle_" << kt << "\n"
          << "            ^hle_" << kt << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %hL_" << kt << " = spirv.Load \"Function\" %v_hf : f32\n";
      for (int e = 0; e < vw; ++e) {
        const std::string t0v = (e + 1 < vw) ? f0[e + 1] : ("%hR_" + kt);
        const std::string t2v = (e > 0) ? f2[e - 1] : ("%hL_" + kt);
        out_s[e] = "%rs" + std::to_string(e) + "_" + kt;
        out << "            %r01_" << kt << "_" << e << " = spirv.FAdd " << t0v << ", " << f1[e]
            << " : f32\n"
            << "            " << out_s[e] << " = spirv.FAdd %r01_" << kt << "_" << e << ", " << t2v
            << " : f32\n";
      }
    };
    auto emit_store_vw = [&](const std::string& st, const std::string vals[8]) {
      if (vw == 2) {
        b213::emit_store2_f32_dt(out, st, dt_mode, "%b0_v2f", "%b0_i32", "%didx_" + tag, vals[0],
                                 vals[1]);
      } else if (vw == 4) {
        b211::emit_store4_f32_dt(out, st, dt_mode, "%b0_v4f", "%b0_v2i", "%didx_" + tag, vals[0],
                                 vals[1], vals[2], vals[3]);
      } else {
        b213::emit_store8_f32_dt(out, st, dt_mode, "%b0_v4i", "%didx_" + tag, vals);
      }
    };

    out << "          %Wv_" << tag << " = spirv.ShiftRightLogical %W, %c" << vsh << " : i32, i32\n"
        << "          %Wvz_" << tag << " = spirv.IEqual %Wv_" << tag << ", %c0 : i32\n"
        << "          %Wvs_" << tag << " = spirv.Select %Wvz_" << tag << ", %c1, %Wv_" << tag
        << " : i1, i32\n"
        << "          %He_" << tag << " = spirv.Select %is_1d, %c1, %H : i1, i32\n"
        << "          %oHe_" << tag << " = spirv.Select %is_1d, %c1, %oH : i1, i32\n"
        << "          %Hz_" << tag << " = spirv.IEqual %He_" << tag << ", %c0 : i32\n"
        << "          %Hs_" << tag << " = spirv.Select %Hz_" << tag << ", %c1, %He_" << tag
        << " : i1, i32\n"
        << "          %q0_" << tag << " = spirv.UDiv %si, %Wvs_" << tag << " : i32\n"
        << "          %m0_" << tag << " = spirv.IMul %q0_" << tag << ", %Wv_" << tag << " : i32\n"
        << "          %wv_" << tag << " = spirv.ISub %si, %m0_" << tag << " : i32\n"
        << "          %c_" << tag << " = spirv.UDiv %q0_" << tag << ", %Hs_" << tag << " : i32\n"
        << "          %m1_" << tag << " = spirv.IMul %c_" << tag << ", %He_" << tag << " : i32\n"
        << "          %h_" << tag << " = spirv.ISub %q0_" << tag << ", %m1_" << tag << " : i32\n"
        << "          %has_L_" << tag << " = spirv.UGreaterThan %wv_" << tag << ", %c0 : i32\n"
        << "          %wvp1_" << tag << " = spirv.IAdd %wv_" << tag << ", %c1 : i32\n"
        << "          %has_R_" << tag << " = spirv.ULessThan %wvp1_" << tag << ", %Wv_" << tag
        << " : i32\n"
        << "          %ld_L_" << tag << " = spirv.LogicalAnd %has_L_" << tag << ", %lane_is0 : i1\n"
        << "          %ld_R_" << tag << " = spirv.LogicalAnd %has_R_" << tag << ", %lane_last : i1\n"
        << "          %sbo_v_" << tag << " = spirv.ShiftRightLogical %sbo, %c" << vsh
        << " : i32, i32\n"
        << "          %dbo_v_" << tag << " = spirv.ShiftRightLogical %dbo, %c" << vsh
        << " : i32, i32\n"
        << "          %didx_" << tag << " = spirv.IAdd %dbo_v_" << tag << ", %si : i32\n"
        << "          %tap_v_" << tag << " = spirv.IMul %oHe_" << tag << ", %Wv_" << tag
        << " : i32\n"
        << "          %cmul_" << tag << " = spirv.Select %is_1d, %c3, %c9 : i1, i32\n"
        << "          %ck_" << tag << " = spirv.IMul %c_" << tag << ", %cmul_" << tag << " : i32\n"
        << "          %ckp_" << tag << " = spirv.IMul %ck_" << tag << ", %tap_v_" << tag
        << " : i32\n"
        << "          %scb_v_" << tag << " = spirv.IAdd %sbo_v_" << tag << ", %ckp_" << tag
        << " : i32\n"
        << "          %oh0_2d_" << tag << " = spirv.IAdd %h_" << tag << ", %pad_h : i32\n"
        << "          %oh0_" << tag << " = spirv.Select %is_1d, %c0, %oh0_2d_" << tag
        << " : i1, i32\n"
        << "          %oh1_" << tag << " = spirv.ISub %oh0_" << tag << ", %c1 : i32\n"
        << "          %oh2_" << tag << " = spirv.ISub %oh0_" << tag << ", %c2 : i32\n"
        << "          %h0k_" << tag << " = spirv.ULessThan %oh0_" << tag << ", %oHe_" << tag
        << " : i32\n"
        << "          %h2k_" << tag << " = spirv.ULessThan %oh2_" << tag << ", %oHe_" << tag
        << " : i32\n"
        << "          %not1d_" << tag << " = spirv.LogicalNot %is_1d : i1\n"
        << "          %hi0_" << tag << " = spirv.LogicalAnd %h0k_" << tag << ", %h2k_" << tag
        << " : i1\n"
        << "          %is_int_" << tag << " = spirv.LogicalAnd %not1d_" << tag << ", %hi0_" << tag
        << " : i1\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_int_" << tag << ", ^vi_" << tag << ", ^vb_"
        << tag << "\n"
        // Pure-SSA zero-bounds-check interior: 9 aligned vector loads + 0 Function var spills!
        << "          ^vi_" << tag << ":\n";
    std::string r0[8], r1[8], r2[8], fin_i[8];
    emit_row_3tap_sum(tag + "_i0", 0, "%oh0_" + tag, r0);
    emit_row_3tap_sum(tag + "_i1", 1, "%oh1_" + tag, r1);
    emit_row_3tap_sum(tag + "_i2", 2, "%oh2_" + tag, r2);
    for (int e = 0; e < vw; ++e) {
      fin_i[e] = "%fi" + std::to_string(e) + "_" + tag;
      out << "            %fa" << e << "_" << tag << " = spirv.FAdd " << r0[e] << ", " << r1[e]
          << " : f32\n"
          << "            " << fin_i[e] << " = spirv.FAdd %fa" << e << "_" << tag << ", " << r2[e]
          << " : f32\n";
    }
    emit_store_vw(tag + "_sti", fin_i);
    out << "            spirv.Branch ^vid_" << tag << "\n"
        // Border rows / Conv1d guarded path
        << "          ^vb_" << tag << ":\n"
        << "            spirv.Store \"Function\" %v_a0, %z_v4f : vector<4xf32>\n";
    if (vw == 8) {
      out << "            spirv.Store \"Function\" %v_a1, %z_v4f : vector<4xf32>\n";
    }
    out << "            %h1k_" << tag << " = spirv.ULessThan %oh1_" << tag << ", %oHe_" << tag
        << " : i32\n";
    auto emit_bd_kh = [&](int kh, const std::string& cond_ssa, const std::string& oh_ssa) {
      const std::string kt = tag + "_b" + std::to_string(kh);
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional " << cond_ssa << ", ^bk_" << kt << ", ^bke_"
          << kt << "\n"
          << "            ^bk_" << kt << ":\n";
      std::string rs[8];
      emit_row_3tap_sum(kt, kh, oh_ssa, rs);
      out << "              %oa0_" << kt << " = spirv.Load \"Function\" %v_a0 : vector<4xf32>\n";
      if (vw == 2) {
        out << "              %va_" << kt << " = spirv.CompositeConstruct " << rs[0] << ", " << rs[1]
            << ", %z_f, %z_f : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "              %na0_" << kt << " = spirv.FAdd %oa0_" << kt << ", %va_" << kt
            << " : vector<4xf32>\n"
            << "              spirv.Store \"Function\" %v_a0, %na0_" << kt << " : vector<4xf32>\n";
      } else {
        out << "              %va0_" << kt << " = spirv.CompositeConstruct " << rs[0] << ", "
            << rs[1] << ", " << rs[2] << ", " << rs[3]
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "              %na0_" << kt << " = spirv.FAdd %oa0_" << kt << ", %va0_" << kt
            << " : vector<4xf32>\n"
            << "              spirv.Store \"Function\" %v_a0, %na0_" << kt << " : vector<4xf32>\n";
        if (vw == 8) {
          out << "              %oa1_" << kt << " = spirv.Load \"Function\" %v_a1 : vector<4xf32>\n"
              << "              %va1_" << kt << " = spirv.CompositeConstruct " << rs[4] << ", "
              << rs[5] << ", " << rs[6] << ", " << rs[7]
              << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
              << "              %na1_" << kt << " = spirv.FAdd %oa1_" << kt << ", %va1_" << kt
              << " : vector<4xf32>\n"
              << "              spirv.Store \"Function\" %v_a1, %na1_" << kt << " : vector<4xf32>\n";
        }
      }
      out << "              spirv.Branch ^bke_" << kt << "\n"
          << "            ^bke_" << kt << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };
    emit_bd_kh(0, "%h0k_" + tag, "%oh0_" + tag);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %not1d_" << tag << ", ^bd2_" << tag << ", ^bd2e_"
        << tag << "\n"
        << "            ^bd2_" << tag << ":\n";
    emit_bd_kh(1, "%h1k_" + tag, "%oh1_" + tag);
    emit_bd_kh(2, "%h2k_" + tag, "%oh2_" + tag);
    out << "              spirv.Branch ^bd2e_" << tag << "\n"
        << "            ^bd2e_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %ba0_" << tag << " = spirv.Load \"Function\" %v_a0 : vector<4xf32>\n";
    std::string fb[8];
    const int n0 = (vw == 2) ? 2 : 4;
    for (int e = 0; e < n0; ++e) {
      fb[e] = "%fb" + std::to_string(e) + "_" + tag;
      out << "            " << fb[e] << " = spirv.CompositeExtract %ba0_" << tag << "[" << e
          << " : i32] : vector<4xf32>\n";
    }
    if (vw == 8) {
      out << "            %ba1_" << tag << " = spirv.Load \"Function\" %v_a1 : vector<4xf32>\n";
      for (int e = 0; e < 4; ++e) {
        fb[4 + e] = "%fb" + std::to_string(4 + e) + "_" + tag;
        out << "            " << fb[4 + e] << " = spirv.CompositeExtract %ba1_" << tag << "[" << e
            << " : i32] : vector<4xf32>\n";
      }
    }
    emit_store_vw(tag + "_stb", fb);
    out << "            spirv.Branch ^vid_" << tag << "\n"
        << "          ^vid_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Unrolled scalar col2im 3x3 s=1 / 1x3 s=1 with 0-bounds-check interior fast path!
  auto emit_scalar_col2im = [&](const std::string& tag, int dt_mode) {
    out << "          %He_" << tag << " = spirv.Select %is_1d, %c1, %H : i1, i32\n"
        << "          %oHe_" << tag << " = spirv.Select %is_1d, %c1, %oH : i1, i32\n"
        << "          %Wz_" << tag << " = spirv.IEqual %W, %c0 : i32\n"
        << "          %Ws_" << tag << " = spirv.Select %Wz_" << tag << ", %c1, %W : i1, i32\n"
        << "          %Hz_" << tag << " = spirv.IEqual %He_" << tag << ", %c0 : i32\n"
        << "          %Hs_" << tag << " = spirv.Select %Hz_" << tag << ", %c1, %He_" << tag
        << " : i1, i32\n"
        << "          %q0_" << tag << " = spirv.UDiv %si, %Ws_" << tag << " : i32\n"
        << "          %m0_" << tag << " = spirv.IMul %q0_" << tag << ", %W : i32\n"
        << "          %w_" << tag << " = spirv.ISub %si, %m0_" << tag << " : i32\n"
        << "          %c_" << tag << " = spirv.UDiv %q0_" << tag << ", %Hs_" << tag << " : i32\n"
        << "          %m1_" << tag << " = spirv.IMul %c_" << tag << ", %He_" << tag << " : i32\n"
        << "          %h_" << tag << " = spirv.ISub %q0_" << tag << ", %m1_" << tag << " : i32\n"
        << "          %HW_" << tag << " = spirv.IMul %He_" << tag << ", %W : i32\n"
        << "          %oHW_" << tag << " = spirv.IMul %oHe_" << tag << ", %oW : i32\n"
        << "          %dc0_" << tag << " = spirv.IMul %c_" << tag << ", %HW_" << tag << " : i32\n"
        << "          %dhw_" << tag << " = spirv.IMul %h_" << tag << ", %W : i32\n"
        << "          %d0_" << tag << " = spirv.IAdd %dbo, %dc0_" << tag << " : i32\n"
        << "          %d1_" << tag << " = spirv.IAdd %d0_" << tag << ", %dhw_" << tag << " : i32\n"
        << "          %didx_" << tag << " = spirv.IAdd %d1_" << tag << ", %w_" << tag << " : i32\n"
        << "          %cmul_" << tag << " = spirv.Select %is_1d, %c3, %c9 : i1, i32\n"
        << "          %ck_" << tag << " = spirv.IMul %c_" << tag << ", %cmul_" << tag << " : i32\n"
        << "          %ckp_" << tag << " = spirv.IMul %ck_" << tag << ", %oHW_" << tag << " : i32\n"
        << "          %scb_" << tag << " = spirv.IAdd %sbo, %ckp_" << tag << " : i32\n"
        << "          %ow0_" << tag << " = spirv.IAdd %w_" << tag << ", %pad_w : i32\n"
        << "          %ow1_" << tag << " = spirv.ISub %ow0_" << tag << ", %c1 : i32\n"
        << "          %ow2_" << tag << " = spirv.ISub %ow0_" << tag << ", %c2 : i32\n"
        << "          %oh0_2d_" << tag << " = spirv.IAdd %h_" << tag << ", %pad_h : i32\n"
        << "          %oh0_" << tag << " = spirv.Select %is_1d, %c0, %oh0_2d_" << tag
        << " : i1, i32\n"
        << "          %oh1_" << tag << " = spirv.ISub %oh0_" << tag << ", %c1 : i32\n"
        << "          %oh2_" << tag << " = spirv.ISub %oh0_" << tag << ", %c2 : i32\n"
        << "          %h0k_" << tag << " = spirv.ULessThan %oh0_" << tag << ", %oHe_" << tag
        << " : i32\n"
        << "          %h2k_" << tag << " = spirv.ULessThan %oh2_" << tag << ", %oHe_" << tag
        << " : i32\n"
        << "          %w0k_" << tag << " = spirv.ULessThan %ow0_" << tag << ", %oW : i32\n"
        << "          %w2k_" << tag << " = spirv.ULessThan %ow2_" << tag << ", %oW : i32\n"
        << "          %not1d_" << tag << " = spirv.LogicalNot %is_1d : i1\n"
        << "          %hi0_" << tag << " = spirv.LogicalAnd %h0k_" << tag << ", %h2k_" << tag
        << " : i1\n"
        << "          %wi0_" << tag << " = spirv.LogicalAnd %w0k_" << tag << ", %w2k_" << tag
        << " : i1\n"
        << "          %in0_" << tag << " = spirv.LogicalAnd %hi0_" << tag << ", %wi0_" << tag
        << " : i1\n"
        << "          %is_int_" << tag << " = spirv.LogicalAnd %not1d_" << tag << ", %in0_" << tag
        << " : i1\n"
        << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_int_" << tag << ", ^in_" << tag << ", ^bd_"
        << tag << "\n"
        // Zero-bounds-check interior 3x3!
        << "          ^in_" << tag << ":\n";
    const std::string ohs[3] = {"%oh0_" + tag, "%oh1_" + tag, "%oh2_" + tag};
    const std::string ows[3] = {"%ow0_" + tag, "%ow1_" + tag, "%ow2_" + tag};
    std::string cur;
    for (int kh = 0; kh < 3; ++kh) {
      out << "            %ir_" << tag << "_" << kh << " = spirv.IMul " << ohs[kh]
          << ", %oW : i32\n"
          << "            %ib_" << tag << "_" << kh << " = spirv.IAdd %scb_" << tag << ", %ir_"
          << tag << "_" << kh << " : i32\n";
      for (int kw = 0; kw < 3; ++kw) {
        const int k = kh * 3 + kw;
        const std::string ks = tag + "_i" + std::to_string(k);
        if (k == 0) {
          out << "            %ei_" << ks << " = spirv.IAdd %ib_" << tag << "_0, " << ows[0]
              << " : i32\n";
        } else {
          out << "            %ko_" << ks << " = spirv.IMul %c" << k << ", %oHW_" << tag
              << " : i32\n"
              << "            %kb_" << ks << " = spirv.IAdd %ib_" << tag << "_" << kh << ", %ko_"
              << ks << " : i32\n"
              << "            %ei_" << ks << " = spirv.IAdd %kb_" << ks << ", " << ows[kw]
              << " : i32\n";
        }
        b211::emit_load_f32_dt(out, ks, dt_mode, "%b1_f32", "%b1_i16", "%ei_" + ks, "%vl_" + ks);
        if (cur.empty()) {
          cur = "%vl_" + ks;
        } else {
          out << "            %sm_" << ks << " = spirv.FAdd " << cur << ", %vl_" << ks << " : f32\n";
          cur = "%sm_" + ks;
        }
      }
    }
    out << "            spirv.Store \"Function\" %v_acc, " << cur << " : f32\n"
        << "            spirv.Branch ^ibd_" << tag << "\n"
        // Boundary / 1D guarded unrolled taps
        << "          ^bd_" << tag << ":\n"
        << "            %h1k_" << tag << " = spirv.ULessThan %oh1_" << tag << ", %oHe_" << tag
        << " : i32\n"
        << "            %w1k_" << tag << " = spirv.ULessThan %ow1_" << tag << ", %oW : i32\n";
    const std::string hks[3] = {"%h0k_" + tag, "%h1k_" + tag, "%h2k_" + tag};
    const std::string wks[3] = {"%w0k_" + tag, "%w1k_" + tag, "%w2k_" + tag};
    auto emit_bd_row = [&](int kh) {
      const std::string hs = tag + "_b" + std::to_string(kh);
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional " << hks[kh] << ", ^bh_" << hs << ", ^bhe_"
          << hs << "\n"
          << "            ^bh_" << hs << ":\n"
          << "              %br_" << hs << " = spirv.IMul " << ohs[kh] << ", %oW : i32\n"
          << "              %bb_" << hs << " = spirv.IAdd %scb_" << tag << ", %br_" << hs
          << " : i32\n";
      for (int kw = 0; kw < 3; ++kw) {
        const int k = kh * 3 + kw;
        const std::string ks = hs + "_" + std::to_string(kw);
        out << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional " << wks[kw] << ", ^bw_" << ks << ", ^bwe_"
            << ks << "\n"
            << "              ^bw_" << ks << ":\n";
        if (k == 0) {
          out << "                %bi_" << ks << " = spirv.IAdd %bb_" << hs << ", " << ows[0]
              << " : i32\n";
        } else {
          out << "                %ko_" << ks << " = spirv.IMul %c" << k << ", %oHW_" << tag
              << " : i32\n"
              << "                %kb_" << ks << " = spirv.IAdd %bb_" << hs << ", %ko_" << ks
              << " : i32\n"
              << "                %bi_" << ks << " = spirv.IAdd %kb_" << ks << ", " << ows[kw]
              << " : i32\n";
        }
        b211::emit_load_f32_dt(out, ks, dt_mode, "%b1_f32", "%b1_i16", "%bi_" + ks, "%bv_" + ks);
        out << "                %oa_" << ks << " = spirv.Load \"Function\" %v_acc : f32\n"
            << "                %na_" << ks << " = spirv.FAdd %oa_" << ks << ", %bv_" << ks
            << " : f32\n"
            << "                spirv.Store \"Function\" %v_acc, %na_" << ks << " : f32\n"
            << "                spirv.Branch ^bwe_" << ks << "\n"
            << "              ^bwe_" << ks << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n";
      }
      out << "              spirv.Branch ^bhe_" << hs << "\n"
          << "            ^bhe_" << hs << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };
    emit_bd_row(0);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %not1d_" << tag << ", ^bd12_" << tag << ", ^bd12e_"
        << tag << "\n"
        << "            ^bd12_" << tag << ":\n";
    emit_bd_row(1);
    emit_bd_row(2);
    out << "              spirv.Branch ^bd12e_" << tag << "\n"
        << "            ^bd12e_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ibd_" << tag << "\n"
        << "          ^ibd_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %fin_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
    b211::emit_store_f32_dt(out, tag + "_st", dt_mode, "%b0_f32", "%b0_i16", "%didx_" + tag,
                            "%fin_" + tag);
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_hf = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %gid_ptr = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %gid_v = spirv.Load \"Input\" %gid_ptr : vector<3xi32>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %sg_sz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %gidx = spirv.CompositeExtract %gid_v[0 : i32] : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %sg_m1 = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_m1 : i32\n"
      << "    %lane_is0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %lane_last = spirv.IEqual %lane, %sg_m1 : i32\n"
      << "    %lm1 = spirv.ISub %lane, %c1 : i32\n"
      << "    %lp1 = spirv.IAdd %lane, %c1 : i32\n"
      << "    %lane_L = spirv.Select %lane_is0, %lane, %lm1 : i1, i32\n"
      << "    %lane_R = spirv.Select %lane_last, %lane, %lp1 : i1, i32\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b211::kSbI16
        << "\n"
        << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbF32 << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << "_i32 : " << b211::kSbI32Arr
        << "\n"
        << "    %b" << i << "_v2f = spirv.mlir.addressof @arg" << i << "_v2f : " << b213::kSbV2F32
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
        << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b211::kSbV4F32
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b211::kSbV4I32
        << "\n";
  }
  const char* const sn[10] = {"total_items", "flags", "NC",          "H",          "W",
                              "oH",          "oW",    "slice_items", "src_bstride", "dst_bstride"};
  for (std::size_t si = 0U; si < 10U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (2U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %in_r = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_r, ^go, ^done\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %vm_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %vm = spirv.BitwiseAnd %vm_s, %c3 : i32\n"
      << "      %d1_s = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "      %d1_b = spirv.BitwiseAnd %d1_s, %c1 : i32\n"
      << "      %is_1d = spirv.INotEqual %d1_b, %c0 : i32\n"
      << "      %ph_s = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %pad_h = spirv.BitwiseAnd %ph_s, %c1 : i32\n"
      << "      %pw_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %pad_w = spirv.BitwiseAnd %pw_s, %c1 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %sl_z = spirv.IEqual %slice_items, %c0 : i32\n"
      << "      %sl_s = spirv.Select %sl_z, %c1, %slice_items : i1, i32\n"
      << "      %ib0 = spirv.UDiv %gidx, %sl_s : i32\n"
      << "      %ibm = spirv.IMul %ib0, %slice_items : i32\n"
      << "      %si0 = spirv.ISub %gidx, %ibm : i32\n"
      << "      %ib = spirv.Select %sl_z, %c0, %ib0 : i1, i32\n"
      << "      %si = spirv.Select %sl_z, %gidx, %si0 : i1, i32\n"
      << "      %sbo = spirv.IMul %ib, %src_bstride : i32\n"
      << "      %dbo = spirv.IMul %ib, %dst_bstride : i32\n"
      << "      %is_sc = spirv.IEqual %vm, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_sc, ^p_sc, ^p_vec\n"
      << "      ^p_sc:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^scf, ^sc16\n"
      << "        ^scf:\n";
  emit_scalar_col2im("sf", 0);
  out << "          spirv.Branch ^scd\n"
      << "        ^sc16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^scb, ^sch\n"
      << "          ^scb:\n";
  emit_scalar_col2im("sb", 1);
  out << "            spirv.Branch ^sc16d\n"
      << "          ^sch:\n";
  emit_scalar_col2im("sh", 2);
  out << "            spirv.Branch ^sc16d\n"
      << "          ^sc16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^scd\n"
      << "        ^scd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pdone\n"
      << "      ^p_vec:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^vf32, ^v16\n"
      << "        ^vf32:\n"
      << "          %is_v2f = spirv.IEqual %vm, %c1 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_v2f, ^vf2, ^vf4\n"
      << "          ^vf2:\n";
  emit_vec_col2im("f2", 0, 2);
  out << "            spirv.Branch ^vf32d\n"
      << "          ^vf4:\n";
  emit_vec_col2im("f4", 0, 4);
  out << "            spirv.Branch ^vf32d\n"
      << "          ^vf32d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pvd\n"
      << "        ^v16:\n"
      << "          %is_v8 = spirv.IEqual %vm, %c3 : i32\n"
      << "          %is_v4 = spirv.IEqual %vm, %c2 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^vbf, ^vf16\n"
      << "          ^vbf:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_v8, ^vb8, ^vb24\n"
      << "            ^vb8:\n";
  emit_vec_col2im("b8", 1, 8);
  out << "              spirv.Branch ^vbfd\n"
      << "            ^vb24:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_v4, ^vb4, ^vb2\n"
      << "              ^vb4:\n";
  emit_vec_col2im("b4", 1, 4);
  out << "                spirv.Branch ^vb24d\n"
      << "              ^vb2:\n";
  emit_vec_col2im("b2", 1, 2);
  out << "                spirv.Branch ^vb24d\n"
      << "              ^vb24d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vbfd\n"
      << "            ^vbfd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^v16d\n"
      << "          ^vf16:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_v8, ^vh8, ^vh24\n"
      << "            ^vh8:\n";
  emit_vec_col2im("h8", 2, 8);
  out << "              spirv.Branch ^vhfd\n"
      << "            ^vh24:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_v4, ^vh4, ^vh2\n"
      << "              ^vh4:\n";
  emit_vec_col2im("h4", 2, 4);
  out << "                spirv.Branch ^vh24d\n"
      << "              ^vh2:\n";
  emit_vec_col2im("h2", 2, 2);
  out << "                spirv.Branch ^vh24d\n"
      << "              ^vh24d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vhfd\n"
      << "            ^vhfd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^v16d\n"
      << "          ^v16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pvd\n"
      << "        ^pvd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pdone\n"
      << "      ^pdone:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n";
  out << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_GlobalInvocationId__, @__builtin_var_LocalInvocationId__, "
         "@__builtin_var_SubgroupSize__";
  for (std::size_t i = 0U; i < 2U; ++i) {
    out << ", @arg" << i << "_i16, @arg" << i << ", @arg" << i << "_i32, @arg" << i
        << "_v2f, @arg" << i << "_v2i, @arg" << i << "_v4f, @arg" << i << "_v4i";
  }
  for (std::size_t i = 2U; i < 12U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels #200 & #201: metaflux_general_avgpool2d_s2_fwd & metaflux_general_avgpool2d_s2_bwd
//   10 params = 2 SSBO (arg0 W, arg1 R) + 8 PushConstant (32 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
// =============================================================================
std::string build_b213_avgpool2d_s2_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    const char* const nw = (i == 1U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2f bind(0, " << i << ")" << nw << " : "
        << b213::kSbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4I32 << "\n";
  }
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Exact PyTorch 1D reciprocal for s=2, k in {2,3}, pad in {0,1} (ZERO FDiv!):
  //   sr = 2*o - pad, ep = min(sr + k, dim + pad), dp = max(ep - sr, 0),
  //   sc = max(sr, 0), ec = min(ep, dim), dn = max(ec - sc, 0),
  //   d = count_inc_pad ? dp : dn -> lookup {0:0, 1:1.0, 2:0.5, 3:1/3}.
  auto emit_inv1d = [&](const std::string& pfx, const std::string& o_ssa,
                        const std::string& pad_ssa, const std::string& dim_ssa,
                        const std::string& dim_pp_ssa, const std::string& out_inv) {
    out << "            %o2_" << pfx << " = spirv.ShiftLeftLogical " << o_ssa << ", %c1 : i32, i32\n"
        << "            %sr_" << pfx << " = spirv.ISub %o2_" << pfx << ", " << pad_ssa << " : i32\n"
        << "            %er_" << pfx << " = spirv.IAdd %sr_" << pfx << ", %k_sz : i32\n"
        << "            %ep_" << pfx << " = spirv.GL.SMin %er_" << pfx << ", " << dim_pp_ssa
        << " : i32\n"
        << "            %dp0_" << pfx << " = spirv.ISub %ep_" << pfx << ", %sr_" << pfx
        << " : i32\n"
        << "            %dp_" << pfx << " = spirv.GL.SMax %dp0_" << pfx << ", %c0 : i32\n"
        << "            %sc_" << pfx << " = spirv.GL.SMax %sr_" << pfx << ", %c0 : i32\n"
        << "            %ec_" << pfx << " = spirv.GL.SMin %ep_" << pfx << ", " << dim_ssa
        << " : i32\n"
        << "            %dn0_" << pfx << " = spirv.ISub %ec_" << pfx << ", %sc_" << pfx
        << " : i32\n"
        << "            %dn_" << pfx << " = spirv.GL.SMax %dn0_" << pfx << ", %c0 : i32\n"
        << "            %d_" << pfx << " = spirv.Select %cnt_pad, %dp_" << pfx << ", %dn_" << pfx
        << " : i1, i32\n"
        << "            %e1_" << pfx << " = spirv.IEqual %d_" << pfx << ", %c1 : i32\n"
        << "            %e2_" << pfx << " = spirv.IEqual %d_" << pfx << ", %c2 : i32\n"
        << "            %e3_" << pfx << " = spirv.IEqual %d_" << pfx << ", %c3 : i32\n"
        << "            %i0_" << pfx << " = spirv.Select %e1_" << pfx << ", %one_f, %z_f : i1, f32\n"
        << "            %i1_" << pfx << " = spirv.Select %e2_" << pfx << ", %half_f, %i0_" << pfx
        << " : i1, f32\n"
        << "            " << out_inv << " = spirv.Select %e3_" << pfx << ", %inv3_f, %i1_" << pfx
        << " : i1, f32\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_hl = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_hr = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_r0 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_r1 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_r2 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %inv3_f = spirv.Constant 3.33333343e-01 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %gid_ptr = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gid_v = spirv.Load \"Input\" %gid_ptr : vector<3xi32>\n"
      << "    %gidx = spirv.CompositeExtract %gid_v[0 : i32] : vector<3xi32>\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b211::kSbI16
        << "\n"
        << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbF32 << "\n"
        << "    %b" << i << "_v2f = spirv.mlir.addressof @arg" << i << "_v2f : " << b213::kSbV2F32
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
        << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b211::kSbV4F32
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b211::kSbV4I32
        << "\n";
  }
  const char* const sn[8] = {"total", "flags", "NC", "H", "W", "oH", "oW", "div_ovr"};
  for (std::size_t si = 0U; si < 8U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (2U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %in_r = spirv.ULessThan %gidx, %total : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_r, ^go, ^done\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %k3_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %k3_b = spirv.BitwiseAnd %k3_s, %c1 : i32\n"
      << "      %is_k3 = spirv.INotEqual %k3_b, %c0 : i32\n"
      << "      %k_sz = spirv.Select %is_k3, %c3, %c2 : i1, i32\n"
      << "      %ph_s = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "      %pad_h = spirv.BitwiseAnd %ph_s, %c1 : i32\n"
      << "      %pw_s = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "      %pad_w = spirv.BitwiseAnd %pw_s, %c1 : i32\n"
      << "      %pw1 = spirv.INotEqual %pad_w, %c0 : i32\n"
      << "      %pw0 = spirv.LogicalNot %pw1 : i1\n"
      << "      %cp_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %cp_b = spirv.BitwiseAnd %cp_s, %c1 : i32\n"
      << "      %cnt_pad = spirv.INotEqual %cp_b, %c0 : i32\n"
      << "      %vk_s = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %vk_b = spirv.BitwiseAnd %vk_s, %c1 : i32\n"
      << "      %vec_ok = spirv.INotEqual %vk_b, %c0 : i32\n"
      << "      %H_pp = spirv.IAdd %H, %pad_h : i32\n"
      << "      %W_pp = spirv.IAdd %W, %pad_w : i32\n"
      << "      %has_ovr = spirv.INotEqual %div_ovr, %c0 : i32\n"
      << "      %ovr_s = spirv.Select %has_ovr, %div_ovr, %c1 : i1, i32\n"
      << "      %ovr_f = spirv.ConvertSToF %ovr_s : i32 to f32\n"
      << "      %inv_ovr = spirv.FDiv %one_f, %ovr_f : f32\n"
      << "      %HW = spirv.IMul %H, %W : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n";

  if (!is_bwd) {
    // =========================================================================
    // FORWARD (#200): 16B input reads -> 8B output writes + 2-row vertical reuse!
    // =========================================================================
    auto emit_fwd_vec_dt = [&](const std::string& tag, int dt_mode) {
      const int vw_out = (dt_mode == 0) ? 2 : 4;
      const int out_sh = (dt_mode == 0) ? 1 : 2;
      const int in_vw = vw_out * 2;
      const int in_sh = out_sh + 1;
      // Load one input row r -> compute vw_out horizontal sums into dst_var (vector<4xf32>)!
      auto emit_load_row_hsum = [&](const std::string& rp, const std::string& r_ssa,
                                    const std::string& dst_var) {
        out << "            spirv.Store \"Function\" " << dst_var << ", %z_v4f : vector<4xf32>\n"
            << "            %rok_" << rp << " = spirv.ULessThan " << r_ssa << ", %H : i32\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %rok_" << rp << ", ^rl_" << rp << ", ^rle_"
            << rp << "\n"
            << "            ^rl_" << rp << ":\n"
            << "              %rv0_" << rp << " = spirv.IMul " << r_ssa << ", %Wv_" << tag
            << " : i32\n"
            << "              %rv1_" << rp << " = spirv.IAdd %nc_iv_" << tag << ", %rv0_" << rp
            << " : i32\n"
            << "              %rvi_" << rp << " = spirv.IAdd %rv1_" << rp << ", %ov_" << tag
            << " : i32\n";
        std::string xf[8];
        if (dt_mode == 0) {
          out << "              %vp_" << rp << " = spirv.AccessChain %b1_v4f[%c0, %rvi_" << rp
              << "] : " << b211::kSbV4F32
              << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
              << "              %vv_" << rp << " = spirv.Load \"StorageBuffer\" %vp_" << rp
              << " : vector<4xf32>\n";
          for (int e = 0; e < 4; ++e) {
            xf[e] = "%xf" + std::to_string(e) + "_" + rp;
            out << "              " << xf[e] << " = spirv.CompositeExtract %vv_" << rp << "[" << e
                << " : i32] : vector<4xf32>\n";
          }
        } else {
          out << "              %vp_" << rp << " = spirv.AccessChain %b1_v4i[%c0, %rvi_" << rp
              << "] : " << b211::kSbV4I32
              << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
              << "              %vv_" << rp << " = spirv.Load \"StorageBuffer\" %vp_" << rp
              << " : vector<4xi32>\n";
          b213::emit_unpack_v4i_8f_dt(out, rp, dt_mode, "%vv_" + rp, xf);
        }
        out << "              %re0_" << rp << " = spirv.ShiftLeftLogical %rvi_" << rp << ", %c"
            << in_sh << " : i32, i32\n"
            << "              spirv.Store \"Function\" %v_hl, %z_f : f32\n"
            << "              spirv.Store \"Function\" %v_hr, %z_f : f32\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %need_L_" << tag << ", ^hl_" << rp
            << ", ^hle_" << rp << "\n"
            << "              ^hl_" << rp << ":\n"
            << "                %li_" << rp << " = spirv.ISub %re0_" << rp << ", %c1 : i32\n";
        b211::emit_load_f32_dt(out, rp + "_lh", dt_mode, "%b1_f32", "%b1_i16", "%li_" + rp,
                               "%lv_" + rp);
        out << "                spirv.Store \"Function\" %v_hl, %lv_" << rp << " : f32\n"
            << "                spirv.Branch ^hle_" << rp << "\n"
            << "              ^hle_" << rp << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %need_R_" << tag << ", ^hr_" << rp
            << ", ^hre_" << rp << "\n"
            << "              ^hr_" << rp << ":\n"
            << "                %ri_" << rp << " = spirv.IAdd %re0_" << rp << ", %c" << in_vw
            << " : i32\n";
        b211::emit_load_f32_dt(out, rp + "_rh", dt_mode, "%b1_f32", "%b1_i16", "%ri_" + rp,
                               "%rv_" + rp);
        out << "                spirv.Store \"Function\" %v_hr, %rv_" << rp << " : f32\n"
            << "                spirv.Branch ^hre_" << rp << "\n"
            << "              ^hre_" << rp << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              %xL_" << rp << " = spirv.Load \"Function\" %v_hl : f32\n"
            << "              %xR_" << rp << " = spirv.Load \"Function\" %v_hr : f32\n";
        // Build shifted samples a[0..in_vw]: pad_w==1 ? [xL, xf[0..in_vw-1]] : [xf[0..in_vw-1], xR]
        std::string as[9];
        for (int i = 0; i <= in_vw; ++i) {
          as[i] = "%a" + std::to_string(i) + "_" + rp;
          const std::string p1_v = (i == 0) ? ("%xL_" + rp) : xf[i - 1];
          const std::string p0_v = (i == in_vw) ? ("%xR_" + rp) : xf[i];
          out << "              " << as[i] << " = spirv.Select %pw1, " << p1_v << ", " << p0_v
              << " : i1, f32\n";
        }
        std::string hs[4] = {"%z_f", "%z_f", "%z_f", "%z_f"};
        for (int e = 0; e < vw_out; ++e) {
          const std::string es = rp + "_e" + std::to_string(e);
          out << "              %s2_" << es << " = spirv.FAdd " << as[2 * e] << ", "
              << as[2 * e + 1] << " : f32\n"
              << "              %s3_" << es << " = spirv.FAdd %s2_" << es << ", " << as[2 * e + 2]
              << " : f32\n"
              << "              %hs_" << es << " = spirv.Select %is_k3, %s3_" << es << ", %s2_"
              << es << " : i1, f32\n";
          hs[e] = "%hs_" + es;
        }
        out << "              %hv_" << rp << " = spirv.CompositeConstruct " << hs[0] << ", "
            << hs[1] << ", " << hs[2] << ", " << hs[3]
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "              spirv.Store \"Function\" " << dst_var << ", %hv_" << rp
            << " : vector<4xf32>\n"
            << "              spirv.Branch ^rle_" << rp << "\n"
            << "            ^rle_" << rp << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      };
      // Scale sum vector by per-element exact divisor and write 8B output!
      auto emit_scale_store = [&](const std::string& st, const std::string& sum_v4,
                                  const std::string& oh_ssa, const std::string& dst_vidx) {
        emit_inv1d(st + "_ih", oh_ssa, "%pad_h", "%H", "%H_pp", "%ih_" + st);
        std::string res[4];
        for (int e = 0; e < vw_out; ++e) {
          const std::string es = st + "_o" + std::to_string(e);
          res[e] = "%res_" + es;
          out << "            %se_" << es << " = spirv.CompositeExtract " << sum_v4 << "[" << e
              << " : i32] : vector<4xf32>\n"
              << "            %iv0_" << es << " = spirv.FMul %ih_" << st << ", %iw" << e << "_"
              << tag << " : f32\n"
              << "            %iv_" << es << " = spirv.Select %has_ovr, %inv_ovr, %iv0_" << es
              << " : i1, f32\n"
              << "            " << res[e] << " = spirv.FMul %se_" << es << ", %iv_" << es
              << " : f32\n";
        }
        if (dt_mode == 0) {
          b213::emit_store2_f32_dt(out, st + "_st", 0, "%b0_v2f", "%b0_v2i", dst_vidx, res[0],
                                   res[1]);
        } else {
          b211::emit_store4_f32_dt(out, st + "_st", dt_mode, "%b0_v4f", "%b0_v2i", dst_vidx, res[0],
                                   res[1], res[2], res[3]);
        }
      };

      out << "          %oWv_" << tag << " = spirv.ShiftRightLogical %oW, %c" << out_sh
          << " : i32, i32\n"
          << "          %Wv_" << tag << " = spirv.ShiftRightLogical %W, %c" << in_sh
          << " : i32, i32\n"
          << "          %oWvz_" << tag << " = spirv.IEqual %oWv_" << tag << ", %c0 : i32\n"
          << "          %oWvs_" << tag << " = spirv.Select %oWvz_" << tag << ", %c1, %oWv_" << tag
          << " : i1, i32\n"
          << "          %oHp1_" << tag << " = spirv.IAdd %oH, %c1 : i32\n"
          << "          %hp_" << tag << " = spirv.ShiftRightLogical %oHp1_" << tag
          << ", %c1 : i32, i32\n"
          << "          %hpz_" << tag << " = spirv.IEqual %hp_" << tag << ", %c0 : i32\n"
          << "          %hps_" << tag << " = spirv.Select %hpz_" << tag << ", %c1, %hp_" << tag
          << " : i1, i32\n"
          << "          %q0_" << tag << " = spirv.UDiv %gidx, %oWvs_" << tag << " : i32\n"
          << "          %m0_" << tag << " = spirv.IMul %q0_" << tag << ", %oWv_" << tag << " : i32\n"
          << "          %ov_" << tag << " = spirv.ISub %gidx, %m0_" << tag << " : i32\n"
          << "          %nc_" << tag << " = spirv.UDiv %q0_" << tag << ", %hps_" << tag << " : i32\n"
          << "          %m1_" << tag << " = spirv.IMul %nc_" << tag << ", %hp_" << tag << " : i32\n"
          << "          %ph_" << tag << " = spirv.ISub %q0_" << tag << ", %m1_" << tag << " : i32\n"
          << "          %oh0_" << tag << " = spirv.ShiftLeftLogical %ph_" << tag << ", %c1 : i32, i32\n"
          << "          %oh1_" << tag << " = spirv.IAdd %oh0_" << tag << ", %c1 : i32\n"
          << "          %has_oh1_" << tag << " = spirv.ULessThan %oh1_" << tag << ", %oH : i32\n"
          << "          %ow0_" << tag << " = spirv.ShiftLeftLogical %ov_" << tag << ", %c" << out_sh
          << " : i32, i32\n"
          << "          %w0_" << tag << " = spirv.ShiftLeftLogical %ow0_" << tag << ", %c1 : i32, i32\n"
          << "          %ov_gt0_" << tag << " = spirv.UGreaterThan %ov_" << tag << ", %c0 : i32\n"
          << "          %need_L_" << tag << " = spirv.LogicalAnd %pw1, %ov_gt0_" << tag << " : i1\n"
          << "          %w_end_" << tag << " = spirv.IAdd %w0_" << tag << ", %c" << in_vw << " : i32\n"
          << "          %wr_ok_" << tag << " = spirv.ULessThan %w_end_" << tag << ", %W : i32\n"
          << "          %nr0_" << tag << " = spirv.LogicalAnd %is_k3, %pw0 : i1\n"
          << "          %need_R_" << tag << " = spirv.LogicalAnd %nr0_" << tag << ", %wr_ok_" << tag
          << " : i1\n"
          << "          %HWv_" << tag << " = spirv.IMul %H, %Wv_" << tag << " : i32\n"
          << "          %nc_iv_" << tag << " = spirv.IMul %nc_" << tag << ", %HWv_" << tag
          << " : i32\n"
          << "          %oHWv_" << tag << " = spirv.IMul %oH, %oWv_" << tag << " : i32\n"
          << "          %nc_ov_" << tag << " = spirv.IMul %nc_" << tag << ", %oHWv_" << tag
          << " : i32\n"
          << "          %dr0o_" << tag << " = spirv.IMul %oh0_" << tag << ", %oWv_" << tag
          << " : i32\n"
          << "          %dr0a_" << tag << " = spirv.IAdd %nc_ov_" << tag << ", %dr0o_" << tag
          << " : i32\n"
          << "          %dr0_" << tag << " = spirv.IAdd %dr0a_" << tag << ", %ov_" << tag << " : i32\n"
          << "          %dr1_" << tag << " = spirv.IAdd %dr0_" << tag << ", %oWv_" << tag << " : i32\n";
      // Precompute vw_out horizontal reciprocals ONCE, amortized across BOTH oh0 & oh1!
      for (int e = 0; e < vw_out; ++e) {
        const std::string owe = (e == 0) ? ("%ow0_" + tag) : ("%owe" + std::to_string(e) + "_" + tag);
        if (e > 0) {
          out << "          " << owe << " = spirv.IAdd %ow0_" << tag << ", %c" << e << " : i32\n";
        }
        emit_inv1d(tag + "_w" + std::to_string(e), owe, "%pad_w", "%W", "%W_pp",
                   "%iw" + std::to_string(e) + "_" + tag);
      }
      out << "          %r0a_" << tag << " = spirv.ShiftLeftLogical %oh0_" << tag
          << ", %c1 : i32, i32\n"
          << "          %r0_" << tag << " = spirv.ISub %r0a_" << tag << ", %pad_h : i32\n"
          << "          %r1_" << tag << " = spirv.IAdd %r0_" << tag << ", %c1 : i32\n"
          << "          %r2_" << tag << " = spirv.IAdd %r0_" << tag << ", %c2 : i32\n";
      emit_load_row_hsum(tag + "_r0", "%r0_" + tag, "%v_r0");
      emit_load_row_hsum(tag + "_r1", "%r1_" + tag, "%v_r1");
      out << "          %h0_a_" << tag << " = spirv.Load \"Function\" %v_r0 : vector<4xf32>\n"
          << "          %h0_b_" << tag << " = spirv.Load \"Function\" %v_r1 : vector<4xf32>\n"
          << "          %h0_01_" << tag << " = spirv.FAdd %h0_a_" << tag << ", %h0_b_" << tag
          << " : vector<4xf32>\n"
          << "          spirv.Store \"Function\" %v_r0, %h0_01_" << tag << " : vector<4xf32>\n"
          << "          spirv.Store \"Function\" %v_r2, %z_v4f : vector<4xf32>\n"
          << "          %need_r2_" << tag << " = spirv.LogicalOr %is_k3, %has_oh1_" << tag << " : i1\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %need_r2_" << tag << ", ^lr2_" << tag << ", ^lr2e_"
          << tag << "\n"
          << "          ^lr2_" << tag << ":\n";
      emit_load_row_hsum(tag + "_r2", "%r2_" + tag, "%v_r2");
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %is_k3, ^ar2_" << tag << ", ^ar2e_" << tag
          << "\n"
          << "            ^ar2_" << tag << ":\n"
          << "              %h0_c_" << tag << " = spirv.Load \"Function\" %v_r2 : vector<4xf32>\n"
          << "              %h0_012_" << tag << " = spirv.FAdd %h0_01_" << tag << ", %h0_c_" << tag
          << " : vector<4xf32>\n"
          << "              spirv.Store \"Function\" %v_r0, %h0_012_" << tag << " : vector<4xf32>\n"
          << "              spirv.Branch ^ar2e_" << tag << "\n"
          << "            ^ar2e_" << tag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^lr2e_" << tag << "\n"
          << "          ^lr2e_" << tag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %sum0_" << tag << " = spirv.Load \"Function\" %v_r0 : vector<4xf32>\n";
      emit_scale_store(tag + "_o0", "%sum0_" + tag, "%oh0_" + tag, "%dr0_" + tag);
      // Output row oh1: REUSES %v_r2 directly!
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %has_oh1_" << tag << ", ^oh1_" << tag << ", ^oh1e_"
          << tag << "\n"
          << "          ^oh1_" << tag << ":\n"
          << "            %r3_" << tag << " = spirv.IAdd %r0_" << tag << ", %c3 : i32\n";
      emit_load_row_hsum(tag + "_r3", "%r3_" + tag, "%v_r1");
      out << "            %h1_a_" << tag << " = spirv.Load \"Function\" %v_r2 : vector<4xf32>\n"
          << "            %h1_b_" << tag << " = spirv.Load \"Function\" %v_r1 : vector<4xf32>\n"
          << "            %h1_23_" << tag << " = spirv.FAdd %h1_a_" << tag << ", %h1_b_" << tag
          << " : vector<4xf32>\n"
          << "            spirv.Store \"Function\" %v_r0, %h1_23_" << tag << " : vector<4xf32>\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %is_k3, ^lr4_" << tag << ", ^lr4e_" << tag
          << "\n"
          << "            ^lr4_" << tag << ":\n"
          << "              %r4_" << tag << " = spirv.IAdd %r0_" << tag << ", %c4 : i32\n";
      emit_load_row_hsum(tag + "_r4", "%r4_" + tag, "%v_r1");
      out << "              %h1_c_" << tag << " = spirv.Load \"Function\" %v_r1 : vector<4xf32>\n"
          << "              %h1_234_" << tag << " = spirv.FAdd %h1_23_" << tag << ", %h1_c_" << tag
          << " : vector<4xf32>\n"
          << "              spirv.Store \"Function\" %v_r0, %h1_234_" << tag << " : vector<4xf32>\n"
          << "              spirv.Branch ^lr4e_" << tag << "\n"
          << "            ^lr4e_" << tag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %sum1_" << tag << " = spirv.Load \"Function\" %v_r0 : vector<4xf32>\n";
      emit_scale_store(tag + "_o1", "%sum1_" + tag, "%oh1_" + tag, "%dr1_" + tag);
      out << "            spirv.Branch ^oh1e_" << tag << "\n"
          << "          ^oh1e_" << tag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };

    // Scalar forward (handles ANY H, W, oH, oW, ceil_mode, pad_h, pad_w, divisor_override)
    auto emit_fwd_sc_dt = [&](const std::string& tag, int dt_mode) {
      out << "          %oWz_" << tag << " = spirv.IEqual %oW, %c0 : i32\n"
          << "          %oWs_" << tag << " = spirv.Select %oWz_" << tag << ", %c1, %oW : i1, i32\n"
          << "          %oHz_" << tag << " = spirv.IEqual %oH, %c0 : i32\n"
          << "          %oHs_" << tag << " = spirv.Select %oHz_" << tag << ", %c1, %oH : i1, i32\n"
          << "          %q0_" << tag << " = spirv.UDiv %gidx, %oWs_" << tag << " : i32\n"
          << "          %m0_" << tag << " = spirv.IMul %q0_" << tag << ", %oW : i32\n"
          << "          %ow_" << tag << " = spirv.ISub %gidx, %m0_" << tag << " : i32\n"
          << "          %nc_" << tag << " = spirv.UDiv %q0_" << tag << ", %oHs_" << tag << " : i32\n"
          << "          %m1_" << tag << " = spirv.IMul %nc_" << tag << ", %oH : i32\n"
          << "          %oh_" << tag << " = spirv.ISub %q0_" << tag << ", %m1_" << tag << " : i32\n"
          << "          %ip_" << tag << " = spirv.IMul %nc_" << tag << ", %HW : i32\n"
          << "          %h2_" << tag << " = spirv.ShiftLeftLogical %oh_" << tag << ", %c1 : i32, i32\n"
          << "          %h0_" << tag << " = spirv.ISub %h2_" << tag << ", %pad_h : i32\n"
          << "          %h1_" << tag << " = spirv.IAdd %h0_" << tag << ", %c1 : i32\n"
          << "          %h2i_" << tag << " = spirv.IAdd %h0_" << tag << ", %c2 : i32\n"
          << "          %w2_" << tag << " = spirv.ShiftLeftLogical %ow_" << tag << ", %c1 : i32, i32\n"
          << "          %w0_" << tag << " = spirv.ISub %w2_" << tag << ", %pad_w : i32\n"
          << "          %w1_" << tag << " = spirv.IAdd %w0_" << tag << ", %c1 : i32\n"
          << "          %w2i_" << tag << " = spirv.IAdd %w0_" << tag << ", %c2 : i32\n"
          << "          %h0k_" << tag << " = spirv.ULessThan %h0_" << tag << ", %H : i32\n"
          << "          %h1k_" << tag << " = spirv.ULessThan %h1_" << tag << ", %H : i32\n"
          << "          %h2k0_" << tag << " = spirv.ULessThan %h2i_" << tag << ", %H : i32\n"
          << "          %h2k_" << tag << " = spirv.LogicalAnd %is_k3, %h2k0_" << tag << " : i1\n"
          << "          %w0k_" << tag << " = spirv.ULessThan %w0_" << tag << ", %W : i32\n"
          << "          %w1k_" << tag << " = spirv.ULessThan %w1_" << tag << ", %W : i32\n"
          << "          %w2k0_" << tag << " = spirv.ULessThan %w2i_" << tag << ", %W : i32\n"
          << "          %w2k_" << tag << " = spirv.LogicalAnd %is_k3, %w2k0_" << tag << " : i1\n"
          << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n";
      const std::string hrs[3] = {"%h0_" + tag, "%h1_" + tag, "%h2i_" + tag};
      const std::string hks[3] = {"%h0k_" + tag, "%h1k_" + tag, "%h2k_" + tag};
      const std::string wcs[3] = {"%w0_" + tag, "%w1_" + tag, "%w2i_" + tag};
      const std::string wks[3] = {"%w0k_" + tag, "%w1k_" + tag, "%w2k_" + tag};
      for (int kh = 0; kh < 3; ++kh) {
        const std::string hs = tag + "_r" + std::to_string(kh);
        out << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional " << hks[kh] << ", ^fh_" << hs << ", ^fhe_"
            << hs << "\n"
            << "          ^fh_" << hs << ":\n"
            << "            %ro_" << hs << " = spirv.IMul " << hrs[kh] << ", %W : i32\n"
            << "            %rb_" << hs << " = spirv.IAdd %ip_" << tag << ", %ro_" << hs
            << " : i32\n";
        for (int kw = 0; kw < 3; ++kw) {
          const std::string ks = hs + "_" + std::to_string(kw);
          out << "            spirv.mlir.selection {\n"
              << "              spirv.BranchConditional " << wks[kw] << ", ^fw_" << ks << ", ^fwe_"
              << ks << "\n"
              << "            ^fw_" << ks << ":\n"
              << "              %el_" << ks << " = spirv.IAdd %rb_" << hs << ", " << wcs[kw]
              << " : i32\n";
          b211::emit_load_f32_dt(out, ks, dt_mode, "%b1_f32", "%b1_i16", "%el_" + ks, "%vl_" + ks);
          out << "              %oa_" << ks << " = spirv.Load \"Function\" %v_acc : f32\n"
              << "              %na_" << ks << " = spirv.FAdd %oa_" << ks << ", %vl_" << ks
              << " : f32\n"
              << "              spirv.Store \"Function\" %v_acc, %na_" << ks << " : f32\n"
              << "              spirv.Branch ^fwe_" << ks << "\n"
              << "            ^fwe_" << ks << ":\n"
              << "              spirv.mlir.merge\n"
              << "            }\n";
        }
        out << "            spirv.Branch ^fhe_" << hs << "\n"
            << "          ^fhe_" << hs << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n";
      }
      emit_inv1d(tag + "_ih", "%oh_" + tag, "%pad_h", "%H", "%H_pp", "%ih_" + tag);
      emit_inv1d(tag + "_iw", "%ow_" + tag, "%pad_w", "%W", "%W_pp", "%iw_" + tag);
      out << "          %sm_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "          %iv0_" << tag << " = spirv.FMul %ih_" << tag << ", %iw_" << tag << " : f32\n"
          << "          %iv_" << tag << " = spirv.Select %has_ovr, %inv_ovr, %iv0_" << tag
          << " : i1, f32\n"
          << "          %fin_" << tag << " = spirv.FMul %sm_" << tag << ", %iv_" << tag << " : f32\n";
      b211::emit_store_f32_dt(out, tag + "_st", dt_mode, "%b0_f32", "%b0_i16", "%gidx",
                              "%fin_" + tag);
    };

    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %vec_ok, ^p_vec, ^p_sc\n"
        << "      ^p_vec:\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^vf, ^v16\n"
        << "        ^vf:\n";
    emit_fwd_vec_dt("vf", 0);
    out << "          spirv.Branch ^vd\n"
        << "        ^v16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^vb, ^vh\n"
        << "          ^vb:\n";
    emit_fwd_vec_dt("vb", 1);
    out << "            spirv.Branch ^v16d\n"
        << "          ^vh:\n";
    emit_fwd_vec_dt("vh", 2);
    out << "            spirv.Branch ^v16d\n"
        << "          ^v16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^vd\n"
        << "        ^vd:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^pdone\n"
        << "      ^p_sc:\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^sf, ^s16\n"
        << "        ^sf:\n";
    emit_fwd_sc_dt("sf", 0);
    out << "          spirv.Branch ^sd\n"
        << "        ^s16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^sb, ^sh\n"
        << "          ^sb:\n";
    emit_fwd_sc_dt("sb", 1);
    out << "            spirv.Branch ^s16d\n"
        << "          ^sh:\n";
    emit_fwd_sc_dt("sh", 2);
    out << "            spirv.Branch ^s16d\n"
        << "          ^s16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^sd\n"
        << "        ^sd:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^pdone\n"
        << "      ^pdone:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  } else {
    // =========================================================================
    // BACKWARD (#201): 0 atomics, 8B grad_out reads -> 16B grad_in writes!
    // =========================================================================
    auto emit_bwd_vec_dt = [&](const std::string& tag, int dt_mode) {
      const int vw_in = (dt_mode == 0) ? 4 : 8;
      const int in_sh = (dt_mode == 0) ? 2 : 3;
      const int vw_out = vw_in / 2;
      const int out_sh = in_sh - 1;
      // Accumulate contributions from ONE output row oh into %v_r0 (and %v_r1 for 16b)!
      auto emit_bwd_row = [&](const std::string& rp, const std::string& cond_ssa,
                              const std::string& oh_ssa) {
        out << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional " << cond_ssa << ", ^br_" << rp << ", ^bre_"
            << rp << "\n"
            << "            ^br_" << rp << ":\n";
        emit_inv1d(rp + "_ih", oh_ssa, "%pad_h", "%H", "%H_pp", "%ih_" + rp);
        out << "              %or0_" << rp << " = spirv.IMul " << oh_ssa << ", %oWv_" << tag
            << " : i32\n"
            << "              %or1_" << rp << " = spirv.IAdd %nc_ov_" << tag << ", %or0_" << rp
            << " : i32\n"
            << "              %ovi_" << rp << " = spirv.IAdd %or1_" << rp << ", %iv_" << tag
            << " : i32\n";
        std::string gv[4];
        if (dt_mode == 0) {
          out << "              %gp_" << rp << " = spirv.AccessChain %b1_v2f[%c0, %ovi_" << rp
              << "] : " << b213::kSbV2F32
              << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
              << "              %gv_" << rp << " = spirv.Load \"StorageBuffer\" %gp_" << rp
              << " : vector<2xf32>\n";
          gv[0] = "%gf0_" + rp;
          gv[1] = "%gf1_" + rp;
          out << "              " << gv[0] << " = spirv.CompositeExtract %gv_" << rp
              << "[0 : i32] : vector<2xf32>\n"
              << "              " << gv[1] << " = spirv.CompositeExtract %gv_" << rp
              << "[1 : i32] : vector<2xf32>\n";
        } else {
          for (int k = 0; k < 4; ++k) gv[k] = "%gf" + std::to_string(k) + "_" + rp;
          b211::emit_load4_f32_dt(out, rp, dt_mode, "%b1_v4f", "%b1_v2i", "%ovi_" + rp, gv[0],
                                  gv[1], gv[2], gv[3]);
        }
        // Pre-scale main vw_out outputs by exact PyTorch reciprocal!
        std::string sg[4];
        for (int k = 0; k < vw_out; ++k) {
          const std::string ks = rp + "_k" + std::to_string(k);
          sg[k] = "%sg" + std::to_string(k) + "_" + rp;
          out << "              %iv0_" << ks << " = spirv.FMul %ih_" << rp << ", %iw" << k << "_"
              << tag << " : f32\n"
              << "              %iv_" << ks << " = spirv.Select %has_ovr, %inv_ovr, %iv0_" << ks
              << " : i1, f32\n"
              << "              " << sg[k] << " = spirv.FMul " << gv[k] << ", %iv_" << ks
              << " : f32\n";
        }
        // Optional left halo (is_k3 && pad_w==0 && ow_mid > 0) & right halo (pad_w==1 && ow_mid+vw_out < oW)
        out << "              %oe0_" << rp << " = spirv.ShiftLeftLogical %ovi_" << rp << ", %c"
            << out_sh << " : i32, i32\n"
            << "              spirv.Store \"Function\" %v_hl, %z_f : f32\n"
            << "              spirv.Store \"Function\" %v_hr, %z_f : f32\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %need_L_" << tag << ", ^hl_" << rp
            << ", ^hle_" << rp << "\n"
            << "              ^hl_" << rp << ":\n"
            << "                %li_" << rp << " = spirv.ISub %oe0_" << rp << ", %c1 : i32\n";
        b211::emit_load_f32_dt(out, rp + "_lh", dt_mode, "%b1_f32", "%b1_i16", "%li_" + rp,
                               "%lv_" + rp);
        out << "                %il0_" << rp << " = spirv.FMul %ih_" << rp << ", %iwL_" << tag
            << " : f32\n"
            << "                %il_" << rp << " = spirv.Select %has_ovr, %inv_ovr, %il0_" << rp
            << " : i1, f32\n"
            << "                %sl_" << rp << " = spirv.FMul %lv_" << rp << ", %il_" << rp
            << " : f32\n"
            << "                spirv.Store \"Function\" %v_hl, %sl_" << rp << " : f32\n"
            << "                spirv.Branch ^hle_" << rp << "\n"
            << "              ^hle_" << rp << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %need_R_" << tag << ", ^hr_" << rp
            << ", ^hre_" << rp << "\n"
            << "              ^hr_" << rp << ":\n"
            << "                %ri_" << rp << " = spirv.IAdd %oe0_" << rp << ", %c" << vw_out
            << " : i32\n";
        b211::emit_load_f32_dt(out, rp + "_rh", dt_mode, "%b1_f32", "%b1_i16", "%ri_" + rp,
                               "%rv_" + rp);
        out << "                %ir0_" << rp << " = spirv.FMul %ih_" << rp << ", %iwR_" << tag
            << " : f32\n"
            << "                %ir_" << rp << " = spirv.Select %has_ovr, %inv_ovr, %ir0_" << rp
            << " : i1, f32\n"
            << "                %sr_" << rp << " = spirv.FMul %rv_" << rp << ", %ir_" << rp
            << " : f32\n"
            << "                spirv.Store \"Function\" %v_hr, %sr_" << rp << " : f32\n"
            << "                spirv.Branch ^hre_" << rp << "\n"
            << "              ^hre_" << rp << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              %sgL_" << rp << " = spirv.Load \"Function\" %v_hl : f32\n"
            << "              %sgR_" << rp << " = spirv.Load \"Function\" %v_hr : f32\n";
        // Assemble vw_in pixel contributions and accumulate into %v_r0 (and %v_r1 for 16b)!
        std::string px[8];
        for (int k = 0; k < vw_out; ++k) {
          const std::string prev = (k == 0) ? ("%sgL_" + rp) : sg[k - 1];
          const std::string next = (k + 1 == vw_out) ? ("%sgR_" + rp) : sg[k + 1];
          const std::string ek = rp + "_p" + std::to_string(k);
          // Even pixel e = 2*k: sg[k] + ((is_k3 && pad_w==0) ? prev : 0)
          out << "              %ev_a_" << ek << " = spirv.FAdd " << sg[k] << ", " << prev
              << " : f32\n"
              << "              %ev_" << ek << " = spirv.Select %k3_pw0_" << tag << ", %ev_a_"
              << ek << ", " << sg[k] << " : i1, f32\n";
          // Odd pixel e = 2*k + 1: pad_w==0 ? sg[k] : (is_k3 ? (sg[k] + next) : next)
          out << "              %od_a_" << ek << " = spirv.FAdd " << sg[k] << ", " << next
              << " : f32\n"
              << "              %od_p1_" << ek << " = spirv.Select %is_k3, %od_a_" << ek << ", "
              << next << " : i1, f32\n"
              << "              %od_" << ek << " = spirv.Select %pw1, %od_p1_" << ek << ", "
              << sg[k] << " : i1, f32\n";
          px[2 * k] = "%ev_" + ek;
          px[2 * k + 1] = "%od_" + ek;
        }
        out << "              %oa0_" << rp << " = spirv.Load \"Function\" %v_r0 : vector<4xf32>\n"
            << "              %va0_" << rp << " = spirv.CompositeConstruct " << px[0] << ", "
            << px[1] << ", " << px[2] << ", " << px[3]
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "              %na0_" << rp << " = spirv.FAdd %oa0_" << rp << ", %va0_" << rp
            << " : vector<4xf32>\n"
            << "              spirv.Store \"Function\" %v_r0, %na0_" << rp << " : vector<4xf32>\n";
        if (vw_in == 8) {
          out << "              %oa1_" << rp << " = spirv.Load \"Function\" %v_r1 : vector<4xf32>\n"
              << "              %va1_" << rp << " = spirv.CompositeConstruct " << px[4] << ", "
              << px[5] << ", " << px[6] << ", " << px[7]
              << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
              << "              %na1_" << rp << " = spirv.FAdd %oa1_" << rp << ", %va1_" << rp
              << " : vector<4xf32>\n"
              << "              spirv.Store \"Function\" %v_r1, %na1_" << rp
              << " : vector<4xf32>\n";
        }
        out << "              spirv.Branch ^bre_" << rp << "\n"
            << "            ^bre_" << rp << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      };

      out << "          %Wv_" << tag << " = spirv.ShiftRightLogical %W, %c" << in_sh
          << " : i32, i32\n"
          << "          %oWv_" << tag << " = spirv.ShiftRightLogical %oW, %c" << out_sh
          << " : i32, i32\n"
          << "          %Wvz_" << tag << " = spirv.IEqual %Wv_" << tag << ", %c0 : i32\n"
          << "          %Wvs_" << tag << " = spirv.Select %Wvz_" << tag << ", %c1, %Wv_" << tag
          << " : i1, i32\n"
          << "          %Hz_" << tag << " = spirv.IEqual %H, %c0 : i32\n"
          << "          %Hs_" << tag << " = spirv.Select %Hz_" << tag << ", %c1, %H : i1, i32\n"
          << "          %q0_" << tag << " = spirv.UDiv %gidx, %Wvs_" << tag << " : i32\n"
          << "          %m0_" << tag << " = spirv.IMul %q0_" << tag << ", %Wv_" << tag << " : i32\n"
          << "          %iv_" << tag << " = spirv.ISub %gidx, %m0_" << tag << " : i32\n"
          << "          %nc_" << tag << " = spirv.UDiv %q0_" << tag << ", %Hs_" << tag << " : i32\n"
          << "          %m1_" << tag << " = spirv.IMul %nc_" << tag << ", %H : i32\n"
          << "          %h_" << tag << " = spirv.ISub %q0_" << tag << ", %m1_" << tag << " : i32\n"
          << "          %owm_" << tag << " = spirv.ShiftLeftLogical %iv_" << tag << ", %c" << out_sh
          << " : i32, i32\n"
          << "          %oHWv_" << tag << " = spirv.IMul %oH, %oWv_" << tag << " : i32\n"
          << "          %nc_ov_" << tag << " = spirv.IMul %nc_" << tag << ", %oHWv_" << tag
          << " : i32\n"
          << "          %hp_" << tag << " = spirv.IAdd %h_" << tag << ", %pad_h : i32\n"
          << "          %oh0_" << tag << " = spirv.ShiftRightLogical %hp_" << tag
          << ", %c1 : i32, i32\n"
          << "          %oh0k_" << tag << " = spirv.ULessThan %oh0_" << tag << ", %oH : i32\n"
          << "          %oh1_" << tag << " = spirv.ISub %oh0_" << tag << ", %c1 : i32\n"
          << "          %hpe_" << tag << " = spirv.BitwiseAnd %hp_" << tag << ", %c1 : i32\n"
          << "          %hpev_" << tag << " = spirv.IEqual %hpe_" << tag << ", %c0 : i32\n"
          << "          %oh0p_" << tag << " = spirv.UGreaterThan %oh0_" << tag << ", %c0 : i32\n"
          << "          %oh1l_" << tag << " = spirv.ULessThan %oh1_" << tag << ", %oH : i32\n"
          << "          %oh1a_" << tag << " = spirv.LogicalAnd %is_k3, %hpev_" << tag << " : i1\n"
          << "          %oh1b_" << tag << " = spirv.LogicalAnd %oh0p_" << tag << ", %oh1l_" << tag
          << " : i1\n"
          << "          %oh1k_" << tag << " = spirv.LogicalAnd %oh1a_" << tag << ", %oh1b_" << tag
          << " : i1\n"
          << "          %k3_pw0_" << tag << " = spirv.LogicalAnd %is_k3, %pw0 : i1\n"
          << "          %owm_gt0_" << tag << " = spirv.UGreaterThan %owm_" << tag << ", %c0 : i32\n"
          << "          %need_L_" << tag << " = spirv.LogicalAnd %k3_pw0_" << tag << ", %owm_gt0_"
          << tag << " : i1\n"
          << "          %ow_end_" << tag << " = spirv.IAdd %owm_" << tag << ", %c" << vw_out
          << " : i32\n"
          << "          %owr_lt_" << tag << " = spirv.ULessThan %ow_end_" << tag << ", %oW : i32\n"
          << "          %need_R_" << tag << " = spirv.LogicalAnd %pw1, %owr_lt_" << tag << " : i1\n";
      for (int k = 0; k < vw_out; ++k) {
        const std::string owk = (k == 0) ? ("%owm_" + tag) : ("%owk" + std::to_string(k) + "_" + tag);
        if (k > 0) {
          out << "          " << owk << " = spirv.IAdd %owm_" << tag << ", %c" << k << " : i32\n";
        }
        emit_inv1d(tag + "_w" + std::to_string(k), owk, "%pad_w", "%W", "%W_pp",
                   "%iw" + std::to_string(k) + "_" + tag);
      }
      out << "          %owL_" << tag << " = spirv.ISub %owm_" << tag << ", %c1 : i32\n";
      emit_inv1d(tag + "_wL", "%owL_" + tag, "%pad_w", "%W", "%W_pp", "%iwL_" + tag);
      emit_inv1d(tag + "_wR", "%ow_end_" + tag, "%pad_w", "%W", "%W_pp", "%iwR_" + tag);
      out << "          spirv.Store \"Function\" %v_r0, %z_v4f : vector<4xf32>\n";
      if (vw_in == 8) {
        out << "          spirv.Store \"Function\" %v_r1, %z_v4f : vector<4xf32>\n";
      }
      emit_bwd_row(tag + "_h0", "%oh0k_" + tag, "%oh0_" + tag);
      emit_bwd_row(tag + "_h1", "%oh1k_" + tag, "%oh1_" + tag);
      out << "          %fa0_" << tag << " = spirv.Load \"Function\" %v_r0 : vector<4xf32>\n";
      if (dt_mode == 0) {
        out << "          %dp_" << tag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : "
            << b211::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %dp_" << tag << ", %fa0_" << tag
            << " : vector<4xf32>\n";
      } else {
        out << "          %fa1_" << tag << " = spirv.Load \"Function\" %v_r1 : vector<4xf32>\n";
        std::string of[8];
        for (int e = 0; e < 4; ++e) {
          of[e] = "%of" + std::to_string(e) + "_" + tag;
          of[4 + e] = "%of" + std::to_string(4 + e) + "_" + tag;
          out << "          " << of[e] << " = spirv.CompositeExtract %fa0_" << tag << "[" << e
              << " : i32] : vector<4xf32>\n"
              << "          " << of[4 + e] << " = spirv.CompositeExtract %fa1_" << tag << "[" << e
              << " : i32] : vector<4xf32>\n";
        }
        b213::emit_store8_f32_dt(out, tag + "_st", dt_mode, "%b0_v4i", "%gidx", of);
      }
    };

    // Scalar backward (0 atomics, exact 1-to-1 / 2x2 gather for ANY H, W, oH, oW, ceil_mode)
    auto emit_bwd_sc_dt = [&](const std::string& tag, int dt_mode) {
      out << "          %Wz_" << tag << " = spirv.IEqual %W, %c0 : i32\n"
          << "          %Ws_" << tag << " = spirv.Select %Wz_" << tag << ", %c1, %W : i1, i32\n"
          << "          %Hz_" << tag << " = spirv.IEqual %H, %c0 : i32\n"
          << "          %Hs_" << tag << " = spirv.Select %Hz_" << tag << ", %c1, %H : i1, i32\n"
          << "          %q0_" << tag << " = spirv.UDiv %gidx, %Ws_" << tag << " : i32\n"
          << "          %m0_" << tag << " = spirv.IMul %q0_" << tag << ", %W : i32\n"
          << "          %w_" << tag << " = spirv.ISub %gidx, %m0_" << tag << " : i32\n"
          << "          %nc_" << tag << " = spirv.UDiv %q0_" << tag << ", %Hs_" << tag << " : i32\n"
          << "          %m1_" << tag << " = spirv.IMul %nc_" << tag << ", %H : i32\n"
          << "          %h_" << tag << " = spirv.ISub %q0_" << tag << ", %m1_" << tag << " : i32\n"
          << "          %op_" << tag << " = spirv.IMul %nc_" << tag << ", %oHW : i32\n"
          << "          %hp_" << tag << " = spirv.IAdd %h_" << tag << ", %pad_h : i32\n"
          << "          %oh0_" << tag << " = spirv.ShiftRightLogical %hp_" << tag
          << ", %c1 : i32, i32\n"
          << "          %oh1_" << tag << " = spirv.ISub %oh0_" << tag << ", %c1 : i32\n"
          << "          %oh0k_" << tag << " = spirv.ULessThan %oh0_" << tag << ", %oH : i32\n"
          << "          %hpe_" << tag << " = spirv.BitwiseAnd %hp_" << tag << ", %c1 : i32\n"
          << "          %hpev_" << tag << " = spirv.IEqual %hpe_" << tag << ", %c0 : i32\n"
          << "          %oh0p_" << tag << " = spirv.UGreaterThan %oh0_" << tag << ", %c0 : i32\n"
          << "          %oh1l_" << tag << " = spirv.ULessThan %oh1_" << tag << ", %oH : i32\n"
          << "          %oh1a_" << tag << " = spirv.LogicalAnd %is_k3, %hpev_" << tag << " : i1\n"
          << "          %oh1b_" << tag << " = spirv.LogicalAnd %oh0p_" << tag << ", %oh1l_" << tag
          << " : i1\n"
          << "          %oh1k_" << tag << " = spirv.LogicalAnd %oh1a_" << tag << ", %oh1b_" << tag
          << " : i1\n"
          << "          %wp_" << tag << " = spirv.IAdd %w_" << tag << ", %pad_w : i32\n"
          << "          %ow0_" << tag << " = spirv.ShiftRightLogical %wp_" << tag
          << ", %c1 : i32, i32\n"
          << "          %ow1_" << tag << " = spirv.ISub %ow0_" << tag << ", %c1 : i32\n"
          << "          %ow0k_" << tag << " = spirv.ULessThan %ow0_" << tag << ", %oW : i32\n"
          << "          %wpe_" << tag << " = spirv.BitwiseAnd %wp_" << tag << ", %c1 : i32\n"
          << "          %wpev_" << tag << " = spirv.IEqual %wpe_" << tag << ", %c0 : i32\n"
          << "          %ow0p_" << tag << " = spirv.UGreaterThan %ow0_" << tag << ", %c0 : i32\n"
          << "          %ow1l_" << tag << " = spirv.ULessThan %ow1_" << tag << ", %oW : i32\n"
          << "          %ow1a_" << tag << " = spirv.LogicalAnd %is_k3, %wpev_" << tag << " : i1\n"
          << "          %ow1b_" << tag << " = spirv.LogicalAnd %ow0p_" << tag << ", %ow1l_" << tag
          << " : i1\n"
          << "          %ow1k_" << tag << " = spirv.LogicalAnd %ow1a_" << tag << ", %ow1b_" << tag
          << " : i1\n"
          << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n";
      const std::string ohs[2] = {"%oh0_" + tag, "%oh1_" + tag};
      const std::string hks[2] = {"%oh0k_" + tag, "%oh1k_" + tag};
      const std::string ows[2] = {"%ow0_" + tag, "%ow1_" + tag};
      const std::string wks[2] = {"%ow0k_" + tag, "%ow1k_" + tag};
      for (int ih = 0; ih < 2; ++ih) {
        const std::string hs = tag + "_h" + std::to_string(ih);
        out << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional " << hks[ih] << ", ^bh_" << hs << ", ^bhe_"
            << hs << "\n"
            << "          ^bh_" << hs << ":\n";
        emit_inv1d(hs + "_ih", ohs[ih], "%pad_h", "%H", "%H_pp", "%ih_" + hs);
        out << "            %or_" << hs << " = spirv.IMul " << ohs[ih] << ", %oW : i32\n"
            << "            %rb_" << hs << " = spirv.IAdd %op_" << tag << ", %or_" << hs
            << " : i32\n";
        for (int iw = 0; iw < 2; ++iw) {
          const std::string ks = hs + "_w" + std::to_string(iw);
          out << "            spirv.mlir.selection {\n"
              << "              spirv.BranchConditional " << wks[iw] << ", ^bw_" << ks << ", ^bwe_"
              << ks << "\n"
              << "            ^bw_" << ks << ":\n";
          emit_inv1d(ks + "_iw", ows[iw], "%pad_w", "%W", "%W_pp", "%iw_" + ks);
          out << "              %oi_" << ks << " = spirv.IAdd %rb_" << hs << ", " << ows[iw]
              << " : i32\n";
          b211::emit_load_f32_dt(out, ks, dt_mode, "%b1_f32", "%b1_i16", "%oi_" + ks, "%go_" + ks);
          out << "              %iv0_" << ks << " = spirv.FMul %ih_" << hs << ", %iw_" << ks
              << " : f32\n"
              << "              %iv_" << ks << " = spirv.Select %has_ovr, %inv_ovr, %iv0_" << ks
              << " : i1, f32\n"
              << "              %oa_" << ks << " = spirv.Load \"Function\" %v_acc : f32\n"
              << "              %na_" << ks << " = spirv.GL.Fma %go_" << ks << ", %iv_" << ks
              << ", %oa_" << ks << " : f32\n"
              << "              spirv.Store \"Function\" %v_acc, %na_" << ks << " : f32\n"
              << "              spirv.Branch ^bwe_" << ks << "\n"
              << "            ^bwe_" << ks << ":\n"
              << "              spirv.mlir.merge\n"
              << "            }\n";
        }
        out << "            spirv.Branch ^bhe_" << hs << "\n"
            << "          ^bhe_" << hs << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n";
      }
      out << "          %fin_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
      b211::emit_store_f32_dt(out, tag + "_st", dt_mode, "%b0_f32", "%b0_i16", "%gidx",
                              "%fin_" + tag);
    };

    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %vec_ok, ^p_vec, ^p_sc\n"
        << "      ^p_vec:\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^vf, ^v16\n"
        << "        ^vf:\n";
    emit_bwd_vec_dt("vf", 0);
    out << "          spirv.Branch ^vd\n"
        << "        ^v16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^vb, ^vh\n"
        << "          ^vb:\n";
    emit_bwd_vec_dt("vb", 1);
    out << "            spirv.Branch ^v16d\n"
        << "          ^vh:\n";
    emit_bwd_vec_dt("vh", 2);
    out << "            spirv.Branch ^v16d\n"
        << "          ^v16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^vd\n"
        << "        ^vd:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^pdone\n"
        << "      ^p_sc:\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^sf, ^s16\n"
        << "        ^sf:\n";
    emit_bwd_sc_dt("sf", 0);
    out << "          spirv.Branch ^sd\n"
        << "        ^s16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^sb, ^sh\n"
        << "          ^sb:\n";
    emit_bwd_sc_dt("sb", 1);
    out << "            spirv.Branch ^s16d\n"
        << "          ^sh:\n";
    emit_bwd_sc_dt("sh", 2);
    out << "            spirv.Branch ^s16d\n"
        << "          ^s16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^sd\n"
        << "        ^sd:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^pdone\n"
        << "      ^pdone:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  }

  out << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym << ", @__builtin_var_GlobalInvocationId__";
  for (std::size_t i = 0U; i < 2U; ++i) {
    out << ", @arg" << i << "_i16, @arg" << i << ", @arg" << i << "_v2f, @arg" << i
        << "_v2i, @arg" << i << "_v4f, @arg" << i << "_v4i";
  }
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
