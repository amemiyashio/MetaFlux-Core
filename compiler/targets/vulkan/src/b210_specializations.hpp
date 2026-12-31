// Batch 210 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE WINS (100% ABI-Preserving):
// =============================================================================
//   A. build_b210_general_rng_spirv_mlir (replaces `metaflux_general_rng`):
//        16 params = 4 SSBO (arg0 W dst, arg1 W mask/noise, arg2 R src, arg3 R mask_in)
//                  + 12 PushConstant (48 B), 0 B LDS, 0 atomics, 0 Float64, 0 spills, 16 SG/SIMD.
//        - 100% bit-exact Philox4x32-10 across all modes 0..8 (uniform, normal, bernoulli,
//          dropout_fwd, dropout_bwd, randint_i64, exponential, multinomial, rrelu_with_noise).
//        - Full-4 fast path (`base + 4 <= total_elems`):
//            * Mode 4 (dropout_bwd): 1x 4B i32 packed mask load + 1x 16B v4f / 8B v2i load +
//              1x 16B v4f / 8B v2i store (12 -> 3 VMEM ops/thread, 0 per-elem dt branches!).
//            * Mode 3 (dropout_fwd): 1x 4B i32 packed mask store + 1x 16B v4f / 8B v2i load & store.
//            * Modes 0, 1, 2, 6, 8: coalesced 16B v4f / 8B v2i loads & stores + hoisted dt.
//            * Mode 5 (randint i64): 2x 16B v4i coalesced stores (was 8x 4B scalar stores).
//            * Mode 7 (multinomial): hoisted dt outside binary search loop + 8B v2i i64 store.
//        - Exact guarded scalar tail when `total_elems % 4 != 0` (0 OOB).
//
//   B. build_b210_general_cdist_spirv_mlir (replaces `metaflux_general_cdist`):
//        16 params = 4 SSBO (arg0 W, arg1..3 R) + 12 PushConstant (48 B),
//        0 B LDS, 0 atomics, 0 Float64, 0 spills, <=40 VGPRs, 16 SG/SIMD.
//        - Hoists dt (f32 / bf16 / f16) OUTSIDE inner k-loops and r-loops across fwd & bwd!
//        - 4x vectorized k-loop (`v4f` 16B / `v2i` 8B when `M % 4 == 0`, else 4x unrolled scalar
//          + tail) for L2 (dmode=0), L1 (dmode=1), Linf (dmode=2), L0 (dmode=3), Lp (dmode=4),
//          and L2 backward (dmode=5), plus hoisted-dt L1 backward (dmode=6).
//
// =============================================================================
// 6 NEW COMPACT SPLIT / LDS KERNELS FOR BATCH 211 W3 (`177 -> 183` SPIR-V):
// ALL 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, Wave32+Wave64 portable, 100% PushConstant!
// =============================================================================
//   1. build_b210_cdist_lds_spirv_mlir:
//      `metaflux_general_cdist_lds`
//      ABI: 9 params = 3 SSBO + 6 PushConstant (24 B), 6,528 B LDS (0 bank conflicts!),
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        SSBOs:
//          arg0 (W): out (`[B, P, R]` for cdist, `[P*(P-1)/2]` upper-tri for pdist when bit5=1)
//          arg1 (R): x1  (`[B, P, M]`, f32 / bf16 / f16)
//          arg2 (R): x2  (`[B, R, M]`, f32 / bf16 / f16; equals x1 for pdist)
//        PushConstants:
//          arg3: flags
//                  bits[1:0] = dt (0=f32, 1=bf16, 2=f16)
//                  bits[4:2] = dmode (0=L2, 1=L1, 2=Linf, 3=L0, 4=Lp)
//                  bit 5 (0x20) = is_pdist (upper-triangular 0 <= p < r < P, skips lower tiles!)
//          arg4: P (32-bit, arbitrary >= 0)
//          arg5: R (32-bit, arbitrary >= 0; equals P when is_pdist=1)
//          arg6: M (32-bit, arbitrary >= 0)
//          arg7: p_bits (IEEE-754 f32 bits of p; used for dmode=4)
//          arg8: inv_p_bits (IEEE-754 f32 bits of 1/p; 0 -> computes 1/p inside shader)
//        Launch Grid:
//          grid_x = ceil(R / 64), grid_y = ceil(P / 32), grid_z = B (B=1 for pdist).
//        Tile Design:
//          32x64 output tile per WG (16x8 threads x 4x4 reg tile), K_TILE=16, padded LDS
//          stride=17 (`shA[32*17] + shB[64*17] = 6,528 B <= 8,192 B`). Auto-enables 16B v4f /
//          8B v2i cooperative LDS loads when `(M & 3) == 0` (3 VMEM loads/thread/K-tile!).
//
//   2. build_b210_nonzero_lds_spirv_mlir:
//      `metaflux_general_nonzero_lds`
//      ABI: 8 params = 4 SSBO + 4 PushConstant (16 B), 32 B double-banked LDS,
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        SSBOs:
//          arg0 (W): out (`flat_i64` modes 0/3; `tile_counts_u32` mode 1; `tile_offsets_u32` mode 2;
//                         `nd_coords_i64` mode 4)
//          arg1 (W): num_selected (`i32` or `i64` in modes 0/2; dummy in modes 1/3/4)
//          arg2 (R): src (input tensor modes 0/1/3; `tile_counts_u32` mode 2; `flat_i64` mode 4)
//          arg3 (R): aux_in (`tile_offsets_u32` mode 3; `dims_u32[0..ndim-1]` mode 4; dummy 0/1/2)
//        PushConstants:
//          arg4: n_items (`N` modes 0/1/3; `num_tiles` mode 2; `nnz` mode 4)
//          arg5: flags
//                  bits[2:0]  = mode (0=single_wg_fused, 1=multi_wg_tile_count,
//                                     2=tile_prefix_and_total, 3=multi_wg_compact, 4=nd_unravel)
//                  bits[5:3]  = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                  bit 6 (0x40) = is_float (masks IEEE-754 sign bit so -0.0 == 0 for f16/bf16/f32/f64)
//                  bit 7 (0x80) = num_sel_i64 (1 -> 8B i64 to arg1; 0 -> 4B i32 to arg1)
//                  bits[11:8] = ndim (1..8, mode 4 only)
//          arg6: base_lo (low 32 bits of base index offset for modes 0/3)
//          arg7: base_hi (high 32 bits of base index offset for modes 0/3)
//        Launch Grid (TILE = 4096 elements):
//          mode 0: grid_x = 1 (0 scratch, writes both out & num_selected!)
//          mode 1: grid_x = ceil(N / 4096) (writes tile_counts[wg_id], 16B v4i loads!)
//          mode 2: grid_x = 1 (scans tile_counts -> exclusive tile_offsets + writes num_selected!)
//          mode 3: grid_x = ceil(N / 4096) (parallel compaction using tile_offsets, 8B v2i stores!)
//          mode 4: grid_x = ceil(nnz / 128) (parallel ND unravel using arg3 = dims_u32[0..ndim-1])
//
//   3. build_b210_masked_select_lds_spirv_mlir:
//      `metaflux_general_masked_select_lds`
//      ABI: 8 params = 5 SSBO + 3 PushConstant (12 B), 32 B double-banked LDS,
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        SSBOs:
//          arg0 (W): out (`selected_out` modes 0/3; `dst` R/W mode 4 masked_scatter_;
//                         `tile_counts_u32` mode 1; `tile_offsets_u32` mode 2)
//          arg1 (W): num_selected (`i32` or `i64` modes 0/2; dummy modes 1/3/4)
//          arg2 (R): src (`in` modes 0/3; `src` mode 4 masked_scatter_; `tile_counts_u32` mode 2)
//          arg3 (R): mask (`bool`/`u8` array modes 0/1/3/4; dummy mode 2)
//          arg4 (R): tile_offsets (`tile_offsets_u32` modes 3/4; dummy modes 0/1/2)
//        PushConstants:
//          arg5: n_items (`N` modes 0/1/3/4; `num_tiles` mode 2)
//          arg6: flags
//                  bits[2:0]    = mode (0=single_wg_select_fused, 1=multi_wg_tile_count,
//                                       2=tile_prefix_and_total, 3=multi_wg_select_compact,
//                                       4=multi_wg_masked_scatter)
//                  bits[5:3]    = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                  bit 7 (0x80) = num_sel_i64 (1 -> 8B i64 to arg1; 0 -> 4B i32 to arg1)
//          arg7: src_numel (bounds guard for mode 4 masked_scatter_; 0 in modes 0..3)
//        Launch Grid (TILE = 4096 elements):
//          mode 0: grid_x = 1 (0 scratch, writes both out & num_selected!)
//          mode 1: grid_x = ceil(N / 4096) (16B v4i mask loads -> 4B/tile scratch = 8192x smaller!)
//          mode 2: grid_x = 1 (exclusive tile_offsets + writes num_selected!)
//          mode 3/4: grid_x = ceil(N / 4096) (parallel masked_select / masked_scatter_!)
//
//   4. build_b210_searchsorted_spirv_mlir:
//      `metaflux_general_searchsorted`
//      ABI: 9 params = 4 SSBO + 5 PushConstant (20 B), 0 B LDS,
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        SSBOs:
//          arg0 (W): out_idx (`i64` v2i when bit5=0, `i32` when bit5=1)
//          arg1 (R): sorted_seq (`[outer_rows, seq_len]` or `[seq_len]` if bit4=1)
//          arg2 (R): values (`[outer_rows, val_row_len]`, f32/bf16/f16/i32/i64)
//          arg3 (R): sorter (`i64` permutation when bit6=1, else dummy)
//        PushConstants:
//          arg4: total_items (`outer_rows * val_row_len` when bit7=0;
//                             `(outer_rows * val_row_len) / 4` when bit7=1 vec4 fast path)
//          arg5: flags
//                  bits[2:0]    = dt (0=f32, 1=bf16, 2=f16, 3=i32, 4=i64)
//                  bit 3 (0x08) = right (0=left/lower_bound, 1=right/upper_bound)
//                  bit 4 (0x10) = seq_is_1d (1 -> sbase = 0)
//                  bit 5 (0x20) = out_is_i32 (1 -> i32 output, 0 -> i64 output)
//                  bit 6 (0x40) = has_sorter (1 -> indirect through arg3 i64 sorter)
//                  bit 7 (0x80) = vec4_fast (4 queries/thread coalesced 16B/8B load + 4x VMEM MLP
//                                 lockstep branchless uniform-length binary search + coalesced store!
//                                 Valid when !has_sorter && dt != 4(i64) &&
//                                 (seq_is_1d || (val_row_len & 3) == 0) && (total_elems & 3) == 0)
//          arg6: outer_rows
//          arg7: seq_len
//          arg8: val_row_len
//        Launch Grid:
//          grid_x = ceil(total_items / 128).
//
//   5 & 6. build_b210_maxpool1d_spirv_mlir:
//      `metaflux_general_maxpool1d_{fwd,bwd}`
//      ABI: 8 params = 3 SSBO + 5 PushConstant (20 B), 0 B LDS,
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        SSBOs (fwd):
//          arg0 (W): dst (`[NC, oL]`, f32/bf16/f16)
//          arg1 (W): indices (`[NC, oL]`, i64 v2i `[lo, 0]`)
//          arg2 (R): src (`[NC, L]`, f32/bf16/f16)
//        SSBOs (bwd):
//          arg0 (W): grad_in (`[NC, L]`, f32/bf16/f16)
//          arg1 (R): grad_out (`[NC, oL]`, f32/bf16/f16)
//          arg2 (R): indices (`[NC, oL]`, i64 v2i `[lo, hi]`, exact `hi==0 && lo==il` check!)
//        PushConstants:
//          arg3: flags
//                  bits[1:0]    = dt (0=f32, 1=bf16, 2=f16)
//                  bit 6 (0x40) = write_idx (fwd only: 1 -> write arg1 i64 indices)
//                  bit 7 (0x80) = fast_k2s2p0 (k=2, s=2, p=0, d=1, L == 2*oL, oL % 4 == 0;
//                                 4 output windows/thread, 0 loops, 16B v4f/v4i coalesced!)
//                  bit 8 (0x100)= fast_k3s1p1 (k=3, s=1, p=1, d=1, L == oL, L % 4 == 0;
//                                 4 elems/thread zero-LDS register sliding window!)
//          arg4: NC (32-bit, arbitrary N*C >= 0)
//          arg5: L  (32-bit input length, arbitrary >= 0, NO <1024 cap!)
//          arg6: oL (32-bit output length, arbitrary >= 0, NO <1024 cap!)
//          arg7: pack_kspd = (k & 0xFF) | ((s & 0xFF) << 8) | ((p & 0xFF) << 16) | ((d & 0xFF) << 24)
//        Launch Grid:
//          bit7=1 (fast_k2s2p0): grid_x = ceil(NC * (oL / 4) / 128) (both fwd & bwd!)
//          bit8=1 (fast_k3s1p1): grid_x = ceil(NC * (L / 4) / 128)  (both fwd & bwd!)
//          general (bit7=bit8=0): fwd grid_x = ceil(NC * oL / 128), bwd grid_x = ceil(NC * L / 128).

namespace b210 {

inline constexpr const char* kSbI8 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i8, stride=1> [0])>, StorageBuffer>";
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
inline constexpr const char* kPWgF32 = "!spirv.ptr<f32, Workgroup>";

inline void emit_load_f32_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                             const char* bf32, const char* bi16, const std::string& idx_ssa,
                             const std::string& out_f) {
  if (dt_mode == 0) {
    out << "            %lp_" << tag << " = spirv.AccessChain " << bf32 << "[%c0, " << idx_ssa
        << "] : " << kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            " << out_f << " = spirv.Load \"StorageBuffer\" %lp_" << tag << " : f32\n";
  } else if (dt_mode == 1) {
    out << "            %lp_" << tag << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %r16_" << tag << " = spirv.Load \"StorageBuffer\" %lp_" << tag << " : i16\n"
        << "            %u32_" << tag << " = spirv.UConvert %r16_" << tag << " : i16 to i32\n"
        << "            %sh_" << tag << " = spirv.ShiftLeftLogical %u32_" << tag
        << ", %c16 : i32, i32\n"
        << "            " << out_f << " = spirv.Bitcast %sh_" << tag << " : i32 to f32\n";
  } else {
    out << "            %lp_" << tag << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %r16_" << tag << " = spirv.Load \"StorageBuffer\" %lp_" << tag << " : i16\n"
        << "            %hf_" << tag << " = spirv.Bitcast %r16_" << tag << " : i16 to f16\n"
        << "            " << out_f << " = spirv.FConvert %hf_" << tag << " : f16 to f32\n";
  }
}

inline void emit_f32_to_i16_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                               const std::string& val_f, const std::string& out_i16) {
  if (dt_mode == 1) {
    out << "            %bn_" << tag << " = spirv.FUnordNotEqual " << val_f << ", " << val_f
        << " : f32\n"
        << "            %bi_" << tag << " = spirv.Bitcast " << val_f << " : f32 to i32\n"
        << "            %bs_" << tag << " = spirv.ShiftRightLogical %bi_" << tag
        << ", %c16 : i32, i32\n"
        << "            %bl_" << tag << " = spirv.BitwiseAnd %bs_" << tag << ", %c1 : i32\n"
        << "            %ba_" << tag << " = spirv.IAdd %bl_" << tag << ", %c_7fff : i32\n"
        << "            %bm_" << tag << " = spirv.IAdd %bi_" << tag << ", %ba_" << tag << " : i32\n"
        << "            %br_" << tag << " = spirv.ShiftRightLogical %bm_" << tag
        << ", %c16 : i32, i32\n"
        << "            %b16_" << tag << " = spirv.UConvert %br_" << tag << " : i32 to i16\n"
        << "            " << out_i16 << " = spirv.Select %bn_" << tag << ", %c_bfnan, %b16_" << tag
        << " : i1, i16\n";
  } else {
    out << "            %fh_" << tag << " = spirv.FConvert " << val_f << " : f32 to f16\n"
        << "            " << out_i16 << " = spirv.Bitcast %fh_" << tag << " : f16 to i16\n";
  }
}

inline void emit_store_f32_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                              const char* bf32, const char* bi16, const std::string& idx_ssa,
                              const std::string& val_f) {
  if (dt_mode == 0) {
    out << "            %sp_" << tag << " = spirv.AccessChain " << bf32 << "[%c0, " << idx_ssa
        << "] : " << kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << tag << ", " << val_f << " : f32\n";
  } else {
    emit_f32_to_i16_dt(out, tag, dt_mode, val_f, "%s16_" + tag);
    out << "            %sp_" << tag << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << tag << ", %s16_" << tag << " : i16\n";
  }
}

inline void emit_unpack_v2i_4f_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                                  const std::string& v2i_ssa, const std::string& o0,
                                  const std::string& o1, const std::string& o2,
                                  const std::string& o3) {
  out << "            %uw0_" << tag << " = spirv.CompositeExtract " << v2i_ssa
      << "[0 : i32] : vector<2xi32>\n"
      << "            %uw1_" << tag << " = spirv.CompositeExtract " << v2i_ssa
      << "[1 : i32] : vector<2xi32>\n";
  if (dt_mode == 1) {
    out << "            %ub0_" << tag << " = spirv.ShiftLeftLogical %uw0_" << tag
        << ", %c16 : i32, i32\n"
        << "            %ub1_" << tag << " = spirv.BitwiseAnd %uw0_" << tag << ", %c_hi16 : i32\n"
        << "            %ub2_" << tag << " = spirv.ShiftLeftLogical %uw1_" << tag
        << ", %c16 : i32, i32\n"
        << "            %ub3_" << tag << " = spirv.BitwiseAnd %uw1_" << tag << ", %c_hi16 : i32\n"
        << "            " << o0 << " = spirv.Bitcast %ub0_" << tag << " : i32 to f32\n"
        << "            " << o1 << " = spirv.Bitcast %ub1_" << tag << " : i32 to f32\n"
        << "            " << o2 << " = spirv.Bitcast %ub2_" << tag << " : i32 to f32\n"
        << "            " << o3 << " = spirv.Bitcast %ub3_" << tag << " : i32 to f32\n";
  } else {
    out << "            %uh0_" << tag << " = spirv.Bitcast %uw0_" << tag
        << " : i32 to vector<2xf16>\n"
        << "            %uf0_" << tag << " = spirv.FConvert %uh0_" << tag
        << " : vector<2xf16> to vector<2xf32>\n"
        << "            %uh1_" << tag << " = spirv.Bitcast %uw1_" << tag
        << " : i32 to vector<2xf16>\n"
        << "            %uf1_" << tag << " = spirv.FConvert %uh1_" << tag
        << " : vector<2xf16> to vector<2xf32>\n"
        << "            " << o0 << " = spirv.CompositeExtract %uf0_" << tag
        << "[0 : i32] : vector<2xf32>\n"
        << "            " << o1 << " = spirv.CompositeExtract %uf0_" << tag
        << "[1 : i32] : vector<2xf32>\n"
        << "            " << o2 << " = spirv.CompositeExtract %uf1_" << tag
        << "[0 : i32] : vector<2xf32>\n"
        << "            " << o3 << " = spirv.CompositeExtract %uf1_" << tag
        << "[1 : i32] : vector<2xf32>\n";
  }
}

inline void emit_pack2_16_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                             const std::string& f0, const std::string& f1,
                             const std::string& out_i32) {
  if (dt_mode == 1) {
    emit_f32_to_i16_dt(out, tag + "a", 1, f0, "%p0_" + tag);
    emit_f32_to_i16_dt(out, tag + "b", 1, f1, "%p1_" + tag);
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

inline void emit_load4_f32_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                              const char* bv4f, const char* bv2i, const std::string& idx4_ssa,
                              const std::string& o0, const std::string& o1, const std::string& o2,
                              const std::string& o3) {
  if (dt_mode == 0) {
    out << "            %vp_" << tag << " = spirv.AccessChain " << bv4f << "[%c0, " << idx4_ssa
        << "] : " << kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "            %vv_" << tag << " = spirv.Load \"StorageBuffer\" %vp_" << tag
        << " : vector<4xf32>\n"
        << "            " << o0 << " = spirv.CompositeExtract %vv_" << tag
        << "[0 : i32] : vector<4xf32>\n"
        << "            " << o1 << " = spirv.CompositeExtract %vv_" << tag
        << "[1 : i32] : vector<4xf32>\n"
        << "            " << o2 << " = spirv.CompositeExtract %vv_" << tag
        << "[2 : i32] : vector<4xf32>\n"
        << "            " << o3 << " = spirv.CompositeExtract %vv_" << tag
        << "[3 : i32] : vector<4xf32>\n";
  } else {
    out << "            %vp_" << tag << " = spirv.AccessChain " << bv2i << "[%c0, " << idx4_ssa
        << "] : " << kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %vv_" << tag << " = spirv.Load \"StorageBuffer\" %vp_" << tag
        << " : vector<2xi32>\n";
    emit_unpack_v2i_4f_dt(out, tag, dt_mode, "%vv_" + tag, o0, o1, o2, o3);
  }
}

inline void emit_store4_f32_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                               const char* bv4f, const char* bv2i, const std::string& idx4_ssa,
                               const std::string& f0, const std::string& f1, const std::string& f2,
                               const std::string& f3) {
  if (dt_mode == 0) {
    out << "            %sv_" << tag << " = spirv.CompositeConstruct " << f0 << ", " << f1 << ", "
        << f2 << ", " << f3 << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            %sp_" << tag << " = spirv.AccessChain " << bv4f << "[%c0, " << idx4_ssa
        << "] : " << kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << tag << ", %sv_" << tag
        << " : vector<4xf32>\n";
  } else {
    emit_pack2_16_dt(out, tag + "_01", dt_mode, f0, f1, "%pw0_" + tag);
    emit_pack2_16_dt(out, tag + "_23", dt_mode, f2, f3, "%pw1_" + tag);
    out << "            %sv_" << tag << " = spirv.CompositeConstruct %pw0_" << tag << ", %pw1_"
        << tag << " : (i32, i32) -> vector<2xi32>\n"
        << "            %sp_" << tag << " = spirv.AccessChain " << bv2i << "[%c0, " << idx4_ssa
        << "] : " << kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << tag << ", %sv_" << tag
        << " : vector<2xi32>\n";
  }
}

// Runtime-dt unpack of v2i -> 4 f32 (uses %dt_bf)
inline void emit_rt_unpack_v2i_4f(std::ostringstream& out, const std::string& tag,
                                  const std::string& v2i_ssa, const std::string& o0,
                                  const std::string& o1, const std::string& o2,
                                  const std::string& o3) {
  emit_unpack_v2i_4f_dt(out, tag + "_b", 1, v2i_ssa, "%rb0_" + tag, "%rb1_" + tag, "%rb2_" + tag,
                        "%rb3_" + tag);
  emit_unpack_v2i_4f_dt(out, tag + "_h", 2, v2i_ssa, "%rh0_" + tag, "%rh1_" + tag, "%rh2_" + tag,
                        "%rh3_" + tag);
  out << "            " << o0 << " = spirv.Select %dt_bf, %rb0_" << tag << ", %rh0_" << tag
      << " : i1, f32\n"
      << "            " << o1 << " = spirv.Select %dt_bf, %rb1_" << tag << ", %rh1_" << tag
      << " : i1, f32\n"
      << "            " << o2 << " = spirv.Select %dt_bf, %rb2_" << tag << ", %rh2_" << tag
      << " : i1, f32\n"
      << "            " << o3 << " = spirv.Select %dt_bf, %rb3_" << tag << ", %rh3_" << tag
      << " : i1, f32\n";
}

// Runtime-dt pack of 4 f32 -> v2i (uses %dt_bf)
inline void emit_rt_pack4_16(std::ostringstream& out, const std::string& tag,
                             const std::string& f0, const std::string& f1, const std::string& f2,
                             const std::string& f3, const std::string& out_v2i) {
  emit_pack2_16_dt(out, tag + "_b0", 1, f0, f1, "%pb0_" + tag);
  emit_pack2_16_dt(out, tag + "_b1", 1, f2, f3, "%pb1_" + tag);
  emit_pack2_16_dt(out, tag + "_h0", 2, f0, f1, "%ph0_" + tag);
  emit_pack2_16_dt(out, tag + "_h1", 2, f2, f3, "%ph1_" + tag);
  out << "            %pk0_" << tag << " = spirv.Select %dt_bf, %pb0_" << tag << ", %ph0_" << tag
      << " : i1, i32\n"
      << "            %pk1_" << tag << " = spirv.Select %dt_bf, %pb1_" << tag << ", %ph1_" << tag
      << " : i1, i32\n"
      << "            " << out_v2i << " = spirv.CompositeConstruct %pk0_" << tag << ", %pk1_" << tag
      << " : (i32, i32) -> vector<2xi32>\n";
}

// Wave32+Wave64 safe subgroup inclusive + exclusive prefix sum on i32
// Requires: %lane, %lane_gt0, %lane_m1, %is_sg64, %c0, %c32, %v_wtmp
inline void emit_wave_scan_i32(std::ostringstream& out, const std::string& pfx,
                               const std::string& in_v, const std::string& out_inc,
                               const std::string& out_excl) {
  std::string cur = in_v;
  const int steps[5] = {1, 2, 4, 8, 16};
  for (int st : steps) {
    const std::string sp = pfx + "_s" + std::to_string(st);
    out << "            %wd_" << sp << " = spirv.Constant " << st << " : i32\n"
        << "            %wsb_" << sp << " = spirv.ISub %lane, %wd_" << sp << " : i32\n"
        << "            %wok_" << sp << " = spirv.UGreaterThanEqual %lane, %wd_" << sp << " : i32\n"
        << "            %wsl_" << sp << " = spirv.Select %wok_" << sp << ", %wsb_" << sp
        << ", %c0 : i1, i32\n"
        << "            %wpv_" << sp << " = spirv.GroupNonUniformShuffle <Subgroup> " << cur
        << ", %wsl_" << sp << " : i32, i32\n"
        << "            %wad_" << sp << " = spirv.IAdd %wpv_" << sp << ", " << cur << " : i32\n"
        << "            %wnx_" << sp << " = spirv.Select %wok_" << sp << ", %wad_" << sp << ", "
        << cur << " : i1, i32\n";
    cur = "%wnx_" + sp;
  }
  out << "            spirv.Store \"Function\" %v_wtmp, " << cur << " : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_sg64, ^w64_" << pfx << ", ^w64d_" << pfx << "\n"
      << "            ^w64_" << pfx << ":\n"
      << "              %wsb64_" << pfx << " = spirv.ISub %lane, %c32 : i32\n"
      << "              %wok64_" << pfx << " = spirv.UGreaterThanEqual %lane, %c32 : i32\n"
      << "              %wsl64_" << pfx << " = spirv.Select %wok64_" << pfx << ", %wsb64_" << pfx
      << ", %c0 : i1, i32\n"
      << "              %wpv64_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << cur
      << ", %wsl64_" << pfx << " : i32, i32\n"
      << "              %wad64_" << pfx << " = spirv.IAdd %wpv64_" << pfx << ", " << cur
      << " : i32\n"
      << "              %wnx64_" << pfx << " = spirv.Select %wok64_" << pfx << ", %wad64_" << pfx
      << ", " << cur << " : i1, i32\n"
      << "              spirv.Store \"Function\" %v_wtmp, %wnx64_" << pfx << " : i32\n"
      << "              spirv.Branch ^w64d_" << pfx << "\n"
      << "            ^w64d_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << out_inc << " = spirv.Load \"Function\" %v_wtmp : i32\n";
  if (!out_excl.empty()) {
    out << "            " << out_excl << " = spirv.ISub " << out_inc << ", " << in_v << " : i32\n";
  }
}

// Wave32+Wave64 safe subgroup sum reduction on i32 (result broadcast to all lanes)
inline void emit_wave_reduce_i32(std::ostringstream& out, const std::string& pfx,
                                 const std::string& in_v, const std::string& out_sum) {
  std::string cur = in_v;
  const int masks[5] = {16, 8, 4, 2, 1};
  for (int m : masks) {
    const std::string sp = pfx + "_r" + std::to_string(m);
    out << "            %rm_" << sp << " = spirv.Constant " << m << " : i32\n"
        << "            %rs_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
        << ", %rm_" << sp << " : i32, i32\n"
        << "            %ra_" << sp << " = spirv.IAdd " << cur << ", %rs_" << sp << " : i32\n";
    cur = "%ra_" + sp;
  }
  out << "            spirv.Store \"Function\" %v_wtmp, " << cur << " : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_sg64, ^r64_" << pfx << ", ^r64d_" << pfx << "\n"
      << "            ^r64_" << pfx << ":\n"
      << "              %rs64_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
      << ", %c32 : i32, i32\n"
      << "              %ra64_" << pfx << " = spirv.IAdd " << cur << ", %rs64_" << pfx << " : i32\n"
      << "              spirv.Store \"Function\" %v_wtmp, %ra64_" << pfx << " : i32\n"
      << "              spirv.Branch ^r64d_" << pfx << "\n"
      << "            ^r64d_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << out_sum << " = spirv.Load \"Function\" %v_wtmp : i32\n";
}

// Double-banked 128-thread workgroup exclusive scan of wave totals in @shWave[8]:
//   Input: %wave_tot (value in lane == sg_last), %bank_off (0 or 4)
//   Outputs: out_wg_off (sum of waves < sg_id), out_wg_tot (total across all waves in WG)
inline void emit_wg_wave_prefix(std::ostringstream& out, const std::string& pfx,
                                const std::string& wave_tot, const std::string& bank_off,
                                const std::string& out_wg_off, const std::string& out_wg_tot) {
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_sg_last, ^ws_" << pfx << ", ^wsd_" << pfx << "\n"
      << "            ^ws_" << pfx << ":\n"
      << "              %wi_" << pfx << " = spirv.IAdd " << bank_off << ", %sg_id : i32\n"
      << "              %wp_" << pfx << " = spirv.AccessChain %sh_wave[%wi_" << pfx
      << "] : " << kWg8 << ", i32 -> " << kPWgI32 << "\n"
      << "              spirv.Store \"Workgroup\" %wp_" << pfx << ", " << wave_tot << " : i32\n"
      << "              spirv.Branch ^wsd_" << pfx << "\n"
      << "            ^wsd_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            %b1_" << pfx << " = spirv.IAdd " << bank_off << ", %c1 : i32\n"
      << "            %b2_" << pfx << " = spirv.IAdd " << bank_off << ", %widx2_off : i32\n"
      << "            %b3_" << pfx << " = spirv.IAdd " << bank_off << ", %widx3_off : i32\n"
      << "            %p0_" << pfx << " = spirv.AccessChain %sh_wave[" << bank_off << "] : " << kWg8
      << ", i32 -> " << kPWgI32 << "\n"
      << "            %p1_" << pfx << " = spirv.AccessChain %sh_wave[%b1_" << pfx << "] : " << kWg8
      << ", i32 -> " << kPWgI32 << "\n"
      << "            %p2_" << pfx << " = spirv.AccessChain %sh_wave[%b2_" << pfx << "] : " << kWg8
      << ", i32 -> " << kPWgI32 << "\n"
      << "            %p3_" << pfx << " = spirv.AccessChain %sh_wave[%b3_" << pfx << "] : " << kWg8
      << ", i32 -> " << kPWgI32 << "\n"
      << "            %v0_" << pfx << " = spirv.Load \"Workgroup\" %p0_" << pfx << " : i32\n"
      << "            %v1_" << pfx << " = spirv.Load \"Workgroup\" %p1_" << pfx << " : i32\n"
      << "            %v2r_" << pfx << " = spirv.Load \"Workgroup\" %p2_" << pfx << " : i32\n"
      << "            %v3r_" << pfx << " = spirv.Load \"Workgroup\" %p3_" << pfx << " : i32\n"
      << "            %v2_" << pfx << " = spirv.Select %is_sg64, %c0, %v2r_" << pfx << " : i1, i32\n"
      << "            %v3_" << pfx << " = spirv.Select %is_sg64, %c0, %v3r_" << pfx << " : i1, i32\n"
      << "            %s01_" << pfx << " = spirv.IAdd %v0_" << pfx << ", %v1_" << pfx << " : i32\n"
      << "            %s012_" << pfx << " = spirv.IAdd %s01_" << pfx << ", %v2_" << pfx << " : i32\n"
      << "            " << out_wg_tot << " = spirv.IAdd %s012_" << pfx << ", %v3_" << pfx
      << " : i32\n"
      << "            %o1_" << pfx << " = spirv.Select %sg_eq1, %v0_" << pfx << ", %s012_" << pfx
      << " : i1, i32\n"
      << "            %o2_" << pfx << " = spirv.Select %sg_eq2, %s01_" << pfx << ", %o1_" << pfx
      << " : i1, i32\n"
      << "            " << out_wg_off << " = spirv.Select %sg_eq0, %c0, %o2_" << pfx
      << " : i1, i32\n";
}

// Emit standard Wave32+Wave64 subgroup setup preamble (for 128-thread WG)
inline void emit_sg_setup(std::ostringstream& out) {
  out << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %sg_sz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %is_sg64 = spirv.IEqual %sg_sz, %c64 : i32\n"
      << "    %sg_last = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_last : i32\n"
      << "    %sg_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %sg_raw = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
      << "    %sg_id = spirv.GroupNonUniformShuffle <Subgroup> %sg_raw, %c0 : i32, i32\n"
      << "    %is_sg_last = spirv.IEqual %lane, %sg_last : i32\n"
      << "    %sg_eq0 = spirv.IEqual %sg_id, %c0 : i32\n"
      << "    %sg_eq1 = spirv.IEqual %sg_id, %c1 : i32\n"
      << "    %sg_eq2 = spirv.IEqual %sg_id, %c2 : i32\n"
      << "    %widx2_off = spirv.Select %is_sg64, %c0, %c2 : i1, i32\n"
      << "    %widx3_off = spirv.Select %is_sg64, %c0, %c3 : i1, i32\n"
      << "    %tid_eq0 = spirv.IEqual %tid, %c0 : i32\n";
}

}  // namespace b210

// =============================================================================
// IMMEDIATE WIN #1: Vectorized 16B/8B/4B `metaflux_general_rng` (0 Driver Changes!)
// =============================================================================
std::string build_b210_general_rng_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  auto f32_bits_s32 = [](float v) -> std::int32_t {
    std::uint32_t u = 0U;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<std::int32_t>(u);
  };

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, Int8, StorageBuffer16BitAccess, StorageBuffer8BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, SPV_KHR_8bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b210::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b210::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b210::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) : " << b210::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b210::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b210::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg3_i32 bind(0, 3) {non_writable} : " << b210::kSbI32Arr << "\n";
  for (std::size_t i = 4U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b210::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_olo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ohi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m7_lo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m7_hi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m7_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m7_c0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m7_c1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m7_c2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m7_c3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m7_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m7_k1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c_hi16 = spirv.Constant " << static_cast<std::int32_t>(0xFFFF0000U) << " : i32\n"
      << "    %c_b0 = spirv.Constant 255 : i32\n"
      << "    %c_b1 = spirv.Constant 65280 : i32\n"
      << "    %c_b2 = spirv.Constant 16711680 : i32\n"
      << "    %c_b3 = spirv.Constant " << static_cast<std::int32_t>(0xFF000000U) << " : i32\n"
      << "    %c_m1b = spirv.Constant 256 : i32\n"
      << "    %c_m2b = spirv.Constant 65536 : i32\n"
      << "    %c_m3b = spirv.Constant 16777216 : i32\n"
      << "    %c_mult_tag = spirv.Constant " << static_cast<std::int32_t>(0x4D554C54U) << " : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c0_i8 = spirv.Constant 0 : i8\n"
      << "    %c1_i8 = spirv.Constant 1 : i8\n"
      << "    %c_M0 = spirv.Constant " << static_cast<std::int32_t>(0xD2511F53U) << " : i32\n"
      << "    %c_M1 = spirv.Constant " << static_cast<std::int32_t>(0xCD9E8D57U) << " : i32\n"
      << "    %c_W0 = spirv.Constant " << static_cast<std::int32_t>(0x9E3779B9U) << " : i32\n"
      << "    %c_W1 = spirv.Constant " << static_cast<std::int32_t>(0xBB67AE85U) << " : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %neg2_f = spirv.Constant -2.000000e+00 : f32\n"
      << "    %neg_fltmax = spirv.Constant -3.40282347e+38 : f32\n"
      << "    %c_gmin_b = spirv.Constant " << f32_bits_s32(1.0e-7f) << " : i32\n"
      << "    %gmin_f = spirv.Bitcast %c_gmin_b : i32 to f32\n"
      << "    %c_gmax_b = spirv.Constant " << f32_bits_s32(1.0f - 1.0e-7f) << " : i32\n"
      << "    %gmax_f = spirv.Bitcast %c_gmax_b : i32 to f32\n"
      << "    %c_inv24_b = spirv.Constant " << f32_bits_s32(5.9604644775390625e-8f) << " : i32\n"
      << "    %inv24_f = spirv.Bitcast %c_inv24_b : i32 to f32\n"
      << "    %c_inv25_b = spirv.Constant " << f32_bits_s32(2.98023223876953125e-8f) << " : i32\n"
      << "    %inv25_f = spirv.Bitcast %c_inv25_b : i32 to f32\n"
      << "    %c_fmin_b = spirv.Constant " << f32_bits_s32(1.17549435e-38f) << " : i32\n"
      << "    %fmin_f = spirv.Bitcast %c_fmin_b : i32 to f32\n"
      << "    %c_eps23_b = spirv.Constant " << f32_bits_s32(1.1920929e-7f) << " : i32\n"
      << "    %eps23_f = spirv.Bitcast %c_eps23_b : i32 to f32\n"
      << "    %c_umax_b = spirv.Constant " << f32_bits_s32(1.0f - 5.9604644775390625e-8f) << " : i32\n"
      << "    %umax_f = spirv.Bitcast %c_umax_b : i32 to f32\n"
      << "    %c_2pi24_b = spirv.Constant "
      << f32_bits_s32(static_cast<float>(6.283185307179586476925286766559 / 16777216.0)) << " : i32\n"
      << "    %twopi24_f = spirv.Bitcast %c_2pi24_b : i32 to f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gid = spirv.IAdd %wbase, %tid : i32\n"
      << "    %base = spirv.ShiftLeftLogical %gid, %c2 : i32, i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b210::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << b210::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b210::kSbI32Arr << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b210::kSbV4F32 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b210::kSbV4I32 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1 : " << b210::kSbI8 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b210::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b210::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b210::kSbI32Arr << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b210::kSbV4F32 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b210::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2 : " << b210::kSbI16 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b210::kSbV4F32 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b3_i8 = spirv.mlir.addressof @arg3 : " << b210::kSbI8 << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3_i32 : " << b210::kSbI32Arr << "\n";
  const char* const s_names[12] = {"total_elems", "flags", "seed_lo", "seed_hi", "offset_lo",
                                   "offset_hi",   "domain", "p0",     "p1",      "p2",
                                   "p3",          "p4"};
  for (std::size_t si = 0U; si < 12U; ++si) {
    const std::size_t ai = 4U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << b210::kSbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b210::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  // Scalar runtime-dt src load (for tails and mode 7)
  auto emit_load_src_scalar = [&](const std::string& pfx, const std::string& idx_ssa,
                                  const std::string& out_ssa) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^ld32_" << pfx << ", ^ld16_" << pfx << "\n"
        << "          ^ld32_" << pfx << ":\n"
        << "            %lp32_" << pfx << " = spirv.AccessChain %b2_f32[%c0, " << idx_ssa
        << "] : " << b210::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %lv32_" << pfx << " = spirv.Load \"StorageBuffer\" %lp32_" << pfx
        << " : f32\n"
        << "            spirv.Store \"Function\" %v_ld, %lv32_" << pfx << " : f32\n"
        << "            spirv.Branch ^ldd_" << pfx << "\n"
        << "          ^ld16_" << pfx << ":\n"
        << "            %lp16_" << pfx << " = spirv.AccessChain %b2_i16[%c0, " << idx_ssa
        << "] : " << b210::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %lr16_" << pfx << " = spirv.Load \"StorageBuffer\" %lp16_" << pfx
        << " : i16\n"
        << "            %lu32_" << pfx << " = spirv.UConvert %lr16_" << pfx << " : i16 to i32\n"
        << "            %lbfi_" << pfx << " = spirv.ShiftLeftLogical %lu32_" << pfx
        << ", %c16 : i32, i32\n"
        << "            %lbff_" << pfx << " = spirv.Bitcast %lbfi_" << pfx << " : i32 to f32\n"
        << "            %lf16_" << pfx << " = spirv.Bitcast %lr16_" << pfx << " : i16 to f16\n"
        << "            %lf32_" << pfx << " = spirv.FConvert %lf16_" << pfx << " : f16 to f32\n"
        << "            %lsel_" << pfx << " = spirv.Select %dt_bf, %lbff_" << pfx << ", %lf32_"
        << pfx << " : i1, f32\n"
        << "            spirv.Store \"Function\" %v_ld, %lsel_" << pfx << " : f32\n"
        << "            spirv.Branch ^ldd_" << pfx << "\n"
        << "          ^ldd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          " << out_ssa << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  // Vectorized 4-elem load from %b2 (16B v4f / 8B v2i when %all4, guarded scalar tail otherwise)
  auto emit_load4_src = [&](const std::string& pfx, const std::string& o0, const std::string& o1,
                            const std::string& o2, const std::string& o3) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %all4, ^l4v_" << pfx << ", ^l4t_" << pfx << "\n"
        << "          ^l4v_" << pfx << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^l4f_" << pfx << ", ^l4h_" << pfx << "\n"
        << "            ^l4f_" << pfx << ":\n"
        << "              %l4fp_" << pfx << " = spirv.AccessChain %b2_v4f[%c0, %gid] : "
        << b210::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              %l4fv_" << pfx << " = spirv.Load \"StorageBuffer\" %l4fp_" << pfx
        << " : vector<4xf32>\n"
        << "              %l4f0_" << pfx << " = spirv.CompositeExtract %l4fv_" << pfx
        << "[0 : i32] : vector<4xf32>\n"
        << "              %l4f1_" << pfx << " = spirv.CompositeExtract %l4fv_" << pfx
        << "[1 : i32] : vector<4xf32>\n"
        << "              %l4f2_" << pfx << " = spirv.CompositeExtract %l4fv_" << pfx
        << "[2 : i32] : vector<4xf32>\n"
        << "              %l4f3_" << pfx << " = spirv.CompositeExtract %l4fv_" << pfx
        << "[3 : i32] : vector<4xf32>\n"
        << "              spirv.Store \"Function\" %v_s0, %l4f0_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_s1, %l4f1_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_s2, %l4f2_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_s3, %l4f3_" << pfx << " : f32\n"
        << "              spirv.Branch ^l4vd_" << pfx << "\n"
        << "            ^l4h_" << pfx << ":\n"
        << "              %l4hp_" << pfx << " = spirv.AccessChain %b2_v2i[%c0, %gid] : "
        << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %l4hv_" << pfx << " = spirv.Load \"StorageBuffer\" %l4hp_" << pfx
        << " : vector<2xi32>\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^l4hb_" << pfx << ", ^l4hh_" << pfx
        << "\n"
        << "              ^l4hb_" << pfx << ":\n";
    b210::emit_unpack_v2i_4f_dt(out, pfx + "_ub", 1, "%l4hv_" + pfx, "%l4b0_" + pfx,
                                "%l4b1_" + pfx, "%l4b2_" + pfx, "%l4b3_" + pfx);
    out << "                spirv.Store \"Function\" %v_s0, %l4b0_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_s1, %l4b1_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_s2, %l4b2_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_s3, %l4b3_" << pfx << " : f32\n"
        << "                spirv.Branch ^l4hd_" << pfx << "\n"
        << "              ^l4hh_" << pfx << ":\n";
    b210::emit_unpack_v2i_4f_dt(out, pfx + "_uh", 2, "%l4hv_" + pfx, "%l4h0_" + pfx,
                                "%l4h1_" + pfx, "%l4h2_" + pfx, "%l4h3_" + pfx);
    out << "                spirv.Store \"Function\" %v_s0, %l4h0_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_s1, %l4h1_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_s2, %l4h2_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_s3, %l4h3_" << pfx << " : f32\n"
        << "                spirv.Branch ^l4hd_" << pfx << "\n"
        << "              ^l4hd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^l4vd_" << pfx << "\n"
        << "            ^l4vd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^l4d_" << pfx << "\n"
        << "          ^l4t_" << pfx << ":\n"
        << "            spirv.Store \"Function\" %v_s1, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_s2, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_s3, %z_f : f32\n";
    emit_load_src_scalar(pfx + "_t0", "%base", "%lt0_" + pfx);
    out << "            spirv.Store \"Function\" %v_s0, %lt0_" << pfx << " : f32\n";
    for (int k = 1; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ok" << k << ", ^ltg_" << pfx << "_" << k
          << ", ^ltd_" << pfx << "_" << k << "\n"
          << "            ^ltg_" << pfx << "_" << k << ":\n";
      emit_load_src_scalar(pfx + "_t" + ks, "%idx" + ks, "%lt" + ks + "_" + pfx);
      out << "              spirv.Store \"Function\" %v_s" << k << ", %lt" << ks << "_" << pfx
          << " : f32\n"
          << "              spirv.Branch ^ltd_" << pfx << "_" << k << "\n"
          << "            ^ltd_" << pfx << "_" << k << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    }
    out << "            spirv.Branch ^l4d_" << pfx << "\n"
        << "          ^l4d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          " << o0 << " = spirv.Load \"Function\" %v_s0 : f32\n"
        << "          " << o1 << " = spirv.Load \"Function\" %v_s1 : f32\n"
        << "          " << o2 << " = spirv.Load \"Function\" %v_s2 : f32\n"
        << "          " << o3 << " = spirv.Load \"Function\" %v_s3 : f32\n";
  };

  // Vectorized 4-elem store to dst/noise buffer (16B v4f / 8B v2i when %all4, guarded tail otherwise)
  auto emit_store4_buf = [&](const std::string& pfx, const char* bf32, const char* bi16,
                             const char* bv4f, const char* bv2i, const std::string& v0,
                             const std::string& v1, const std::string& v2, const std::string& v3) {
    const std::string vs[4] = {v0, v1, v2, v3};
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %all4, ^s4v_" << pfx << ", ^s4t_" << pfx << "\n"
        << "          ^s4v_" << pfx << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^s4f_" << pfx << ", ^s4h_" << pfx << "\n"
        << "            ^s4f_" << pfx << ":\n"
        << "              %s4fv_" << pfx << " = spirv.CompositeConstruct " << v0 << ", " << v1
        << ", " << v2 << ", " << v3 << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "              %s4fp_" << pfx << " = spirv.AccessChain " << bv4f << "[%c0, %gid] : "
        << b210::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %s4fp_" << pfx << ", %s4fv_" << pfx
        << " : vector<4xf32>\n"
        << "              spirv.Branch ^s4vd_" << pfx << "\n"
        << "            ^s4h_" << pfx << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^s4hb_" << pfx << ", ^s4hh_" << pfx
        << "\n"
        << "              ^s4hb_" << pfx << ":\n";
    b210::emit_store4_f32_dt(out, pfx + "_pb", 1, bv4f, bv2i, "%gid", v0, v1, v2, v3);
    out << "                spirv.Branch ^s4hd_" << pfx << "\n"
        << "              ^s4hh_" << pfx << ":\n";
    b210::emit_store4_f32_dt(out, pfx + "_ph", 2, bv4f, bv2i, "%gid", v0, v1, v2, v3);
    out << "                spirv.Branch ^s4hd_" << pfx << "\n"
        << "              ^s4hd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^s4vd_" << pfx << "\n"
        << "            ^s4vd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^s4d_" << pfx << "\n"
        << "          ^s4t_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      const std::string idx = (k == 0) ? "%base" : ("%idx" + ks);
      const std::string kt = pfx + "_t" + ks;
      if (k > 0) {
        out << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %ok" << k << ", ^stg_" << kt << ", ^std_"
            << kt << "\n"
            << "            ^stg_" << kt << ":\n";
      }
      out << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %dt_f32, ^st32_" << kt << ", ^st16_" << kt
          << "\n"
          << "              ^st32_" << kt << ":\n"
          << "                %sp32_" << kt << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
          << "] : " << b210::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %sp32_" << kt << ", " << vs[k]
          << " : f32\n"
          << "                spirv.Branch ^stdd_" << kt << "\n"
          << "              ^st16_" << kt << ":\n";
      b210::emit_f32_to_i16_dt(out, kt + "b", 1, vs[k], "%sbf_" + kt);
      b210::emit_f32_to_i16_dt(out, kt + "h", 2, vs[k], "%sf16_" + kt);
      out << "                %so16_" << kt << " = spirv.Select %dt_bf, %sbf_" << kt << ", %sf16_"
          << kt << " : i1, i16\n"
          << "                %sp16_" << kt << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
          << "] : " << b210::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %sp16_" << kt << ", %so16_" << kt
          << " : i16\n"
          << "                spirv.Branch ^stdd_" << kt << "\n"
          << "              ^stdd_" << kt << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
      if (k > 0) {
        out << "              spirv.Branch ^std_" << kt << "\n"
            << "            ^std_" << kt << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n";
      }
    }
    out << "            spirv.Branch ^s4d_" << pfx << "\n"
        << "          ^s4d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %md_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %mode = spirv.BitwiseAnd %md_sh, %c7 : i32\n"
      << "    %tp_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %tp_b = spirv.BitwiseAnd %tp_sh, %c1 : i32\n"
      << "    %tensor_p = spirv.INotEqual %tp_b, %c0 : i32\n"
      << "    %rep_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %rep_b = spirv.BitwiseAnd %rep_sh, %c1 : i32\n"
      << "    %is_rep = spirv.INotEqual %rep_b, %c0 : i32\n"
      << "    %rr_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %rr_b = spirv.BitwiseAnd %rr_sh, %c1 : i32\n"
      << "    %is_rrelu = spirv.INotEqual %rr_b, %c0 : i32\n"
      << "    %is_m7 = spirv.IEqual %mode, %c7 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_m7, ^mode7_entry, ^modes06_entry\n"
      // Mode 7: multinomial (hoisted dt outside binary search loop + 8B v2i store)
      << "    ^mode7_entry:\n"
      << "      %m7_ok = spirv.ULessThan %gid, %total_elems : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %m7_ok, ^m7_go, ^m7_done\n"
      << "      ^m7_go:\n"
      << "        %m7_c0_0 = spirv.IAdd %offset_lo, %gid : i32\n"
      << "        %m7_ovf = spirv.ULessThan %m7_c0_0, %offset_lo : i32\n"
      << "        %m7_car = spirv.Select %m7_ovf, %c1, %c0 : i1, i32\n"
      << "        %m7_c1_0 = spirv.IAdd %offset_hi, %m7_car : i32\n"
      << "        spirv.Store \"Function\" %v_m7_c0, %m7_c0_0 : i32\n"
      << "        spirv.Store \"Function\" %v_m7_c1, %m7_c1_0 : i32\n"
      << "        spirv.Store \"Function\" %v_m7_c2, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_m7_c3, %c_mult_tag : i32\n"
      << "        spirv.Store \"Function\" %v_m7_k0, %seed_lo : i32\n"
      << "        spirv.Store \"Function\" %v_m7_k1, %seed_hi : i32\n"
      << "        spirv.Store \"Function\" %v_m7_r, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^m7_pr_h\n"
      << "        ^m7_pr_h:\n"
      << "          %m7r = spirv.Load \"Function\" %v_m7_r : i32\n"
      << "          %m7r_lt = spirv.ULessThan %m7r, %c10 : i32\n"
      << "          spirv.BranchConditional %m7r_lt, ^m7_pr_b, ^m7_pr_e\n"
      << "        ^m7_pr_b:\n"
      << "          %m7c0 = spirv.Load \"Function\" %v_m7_c0 : i32\n"
      << "          %m7c1 = spirv.Load \"Function\" %v_m7_c1 : i32\n"
      << "          %m7c2 = spirv.Load \"Function\" %v_m7_c2 : i32\n"
      << "          %m7c3 = spirv.Load \"Function\" %v_m7_c3 : i32\n"
      << "          %m7k0 = spirv.Load \"Function\" %v_m7_k0 : i32\n"
      << "          %m7k1 = spirv.Load \"Function\" %v_m7_k1 : i32\n"
      << "          %m7m0 = spirv.UMulExtended %m7c0, %c_M0 : !spirv.struct<(i32, i32)>\n"
      << "          %m7lo0 = spirv.CompositeExtract %m7m0[0 : i32] : !spirv.struct<(i32, i32)>\n"
      << "          %m7hi0 = spirv.CompositeExtract %m7m0[1 : i32] : !spirv.struct<(i32, i32)>\n"
      << "          %m7m1 = spirv.UMulExtended %m7c2, %c_M1 : !spirv.struct<(i32, i32)>\n"
      << "          %m7lo1 = spirv.CompositeExtract %m7m1[0 : i32] : !spirv.struct<(i32, i32)>\n"
      << "          %m7hi1 = spirv.CompositeExtract %m7m1[1 : i32] : !spirv.struct<(i32, i32)>\n"
      << "          %m7x0 = spirv.BitwiseXor %m7hi1, %m7c1 : i32\n"
      << "          %m7n0 = spirv.BitwiseXor %m7x0, %m7k0 : i32\n"
      << "          %m7x2 = spirv.BitwiseXor %m7hi0, %m7c3 : i32\n"
      << "          %m7n2 = spirv.BitwiseXor %m7x2, %m7k1 : i32\n"
      << "          %m7nk0 = spirv.IAdd %m7k0, %c_W0 : i32\n"
      << "          %m7nk1 = spirv.IAdd %m7k1, %c_W1 : i32\n"
      << "          spirv.Store \"Function\" %v_m7_c0, %m7n0 : i32\n"
      << "          spirv.Store \"Function\" %v_m7_c1, %m7lo1 : i32\n"
      << "          spirv.Store \"Function\" %v_m7_c2, %m7n2 : i32\n"
      << "          spirv.Store \"Function\" %v_m7_c3, %m7lo0 : i32\n"
      << "          spirv.Store \"Function\" %v_m7_k0, %m7nk0 : i32\n"
      << "          spirv.Store \"Function\" %v_m7_k1, %m7nk1 : i32\n"
      << "          spirv.Branch ^m7_pr_c\n"
      << "        ^m7_pr_c:\n"
      << "          %m7rn = spirv.IAdd %m7r, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_m7_r, %m7rn : i32\n"
      << "          spirv.Branch ^m7_pr_h\n"
      << "        ^m7_pr_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %m7_r0 = spirv.Load \"Function\" %v_m7_c0 : i32\n"
      << "        %m7_sh = spirv.ShiftRightLogical %m7_r0, %c8 : i32, i32\n"
      << "        %m7_uf = spirv.ConvertUToF %m7_sh : i32 to f32\n"
      << "        %m7_u = spirv.GL.Fma %m7_uf, %inv24_f, %inv25_f : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_rep, ^m7_rep, ^m7_norep\n"
      << "        ^m7_rep:\n"
      << "          %m7_row = spirv.UDiv %gid, %p0 : i32\n"
      << "          %m7_rbase = spirv.IMul %m7_row, %domain : i32\n"
      << "          %m7_cm1 = spirv.ISub %domain, %c1 : i32\n"
      << "          %m7_last = spirv.IAdd %m7_rbase, %m7_cm1 : i32\n";
  emit_load_src_scalar("m7_tot", "%m7_last", "%m7_tot");
  out << "          %m7_t0 = spirv.FMul %m7_u, %m7_tot : f32\n"
      << "          %m7_t = spirv.GL.FMax %m7_t0, %fmin_f : f32\n"
      << "          spirv.Store \"Function\" %v_m7_lo, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_m7_hi, %m7_cm1 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^m7_bsf, ^m7_bs16\n";
  auto emit_m7_bsearch = [&](const std::string& bt, int dt_mode) {
    out << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^m7b_h_" << bt << "\n"
        << "            ^m7b_h_" << bt << ":\n"
        << "              %m7l_" << bt << " = spirv.Load \"Function\" %v_m7_lo : i32\n"
        << "              %m7h_" << bt << " = spirv.Load \"Function\" %v_m7_hi : i32\n"
        << "              %m7c_" << bt << " = spirv.ULessThan %m7l_" << bt << ", %m7h_" << bt
        << " : i32\n"
        << "              spirv.BranchConditional %m7c_" << bt << ", ^m7b_b_" << bt << ", ^m7b_e_"
        << bt << "\n"
        << "            ^m7b_b_" << bt << ":\n"
        << "              %m7s_" << bt << " = spirv.IAdd %m7l_" << bt << ", %m7h_" << bt << " : i32\n"
        << "              %m7m_" << bt << " = spirv.ShiftRightLogical %m7s_" << bt
        << ", %c1 : i32, i32\n"
        << "              %m7i_" << bt << " = spirv.IAdd %m7_rbase, %m7m_" << bt << " : i32\n";
    if (dt_mode == 0) {
      b210::emit_load_f32_dt(out, "m7_" + bt, 0, "%b2_f32", "%b2_i16", "%m7i_" + bt, "%m7v_" + bt);
    } else {
      b210::emit_load_f32_dt(out, "m7b_" + bt, 1, "%b2_f32", "%b2_i16", "%m7i_" + bt,
                             "%m7vb_" + bt);
      b210::emit_load_f32_dt(out, "m7h_" + bt, 2, "%b2_f32", "%b2_i16", "%m7i_" + bt,
                             "%m7vh_" + bt);
      out << "              %m7v_" << bt << " = spirv.Select %dt_bf, %m7vb_" << bt << ", %m7vh_"
          << bt << " : i1, f32\n";
    }
    out << "              %m7g_" << bt << " = spirv.FOrdGreaterThanEqual %m7v_" << bt
        << ", %m7_t : f32\n"
        << "              %m7p_" << bt << " = spirv.IAdd %m7m_" << bt << ", %c1 : i32\n"
        << "              %m7nl_" << bt << " = spirv.Select %m7g_" << bt << ", %m7l_" << bt
        << ", %m7p_" << bt << " : i1, i32\n"
        << "              %m7nh_" << bt << " = spirv.Select %m7g_" << bt << ", %m7m_" << bt
        << ", %m7h_" << bt << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_m7_lo, %m7nl_" << bt << " : i32\n"
        << "              spirv.Store \"Function\" %v_m7_hi, %m7nh_" << bt << " : i32\n"
        << "              spirv.Branch ^m7b_h_" << bt << "\n"
        << "            ^m7b_e_" << bt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  out << "          ^m7_bsf:\n";
  emit_m7_bsearch("f32", 0);
  out << "            spirv.Branch ^m7_bsd\n"
      << "          ^m7_bs16:\n";
  emit_m7_bsearch("16", 1);
  out << "            spirv.Branch ^m7_bsd\n"
      << "          ^m7_bsd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m7_ans = spirv.Load \"Function\" %v_m7_lo : i32\n"
      << "          %m7_v2 = spirv.CompositeConstruct %m7_ans, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "          %m7_pv2 = spirv.AccessChain %b0_v2i[%c0, %gid] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %m7_pv2, %m7_v2 : vector<2xi32>\n"
      << "          spirv.Branch ^m7_kind_d\n"
      << "        ^m7_norep:\n"
      << "          %m7_uc0 = spirv.GL.FMax %m7_u, %gmin_f : f32\n"
      << "          %m7_uc = spirv.GL.FMin %m7_uc0, %gmax_f : f32\n";
  emit_load_src_scalar("m7_p", "%gid", "%m7_pv");
  out << "          %m7_pos = spirv.FOrdGreaterThan %m7_pv, %z_f : f32\n"
      << "          %m7_psafe = spirv.Select %m7_pos, %m7_pv, %one_f : i1, f32\n"
      << "          %m7_lp = spirv.GL.Log %m7_psafe : f32\n"
      << "          %m7_lu = spirv.GL.Log %m7_uc : f32\n"
      << "          %m7_nlu = spirv.FNegate %m7_lu : f32\n"
      << "          %m7_lnlu = spirv.GL.Log %m7_nlu : f32\n"
      << "          %m7_gkey = spirv.FSub %m7_lp, %m7_lnlu : f32\n"
      << "          %m7_outk = spirv.Select %m7_pos, %m7_gkey, %neg_fltmax : i1, f32\n"
      << "          %m7_kp = spirv.AccessChain %b0_f32[%c0, %gid] : " << b210::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %m7_kp, %m7_outk : f32\n"
      << "          spirv.Branch ^m7_kind_d\n"
      << "        ^m7_kind_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m7_done\n"
      << "      ^m7_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_rng_done\n"
      << "    ^modes06_entry:\n"
      << "    %base_ok = spirv.ULessThan %base, %total_elems : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %base_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %idx1 = spirv.IAdd %base, %c1 : i32\n"
      << "      %idx2 = spirv.IAdd %base, %c2 : i32\n"
      << "      %idx3 = spirv.IAdd %base, %c3 : i32\n"
      << "      %idx4 = spirv.IAdd %base, %c4 : i32\n"
      << "      %ok1 = spirv.ULessThan %idx1, %total_elems : i32\n"
      << "      %ok2 = spirv.ULessThan %idx2, %total_elems : i32\n"
      << "      %ok3 = spirv.ULessThan %idx3, %total_elems : i32\n"
      << "      %all4 = spirv.ULessThanEqual %idx4, %total_elems : i32\n"
      << "      %is_m4 = spirv.IEqual %mode, %c4 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_m4, ^mode4, ^philox_modes\n"
      // Mode 4: dropout_bwd (1x i32 packed mask + 1x v4f/v2i load + 1x v4f/v2i store!)
      << "      ^mode4:\n"
      << "        %m4_invk = spirv.Bitcast %p1 : i32 to f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %all4, ^m4_v4, ^m4_tail\n"
      << "        ^m4_v4:\n"
      << "          %m4_mpk_p = spirv.AccessChain %b3_i32[%c0, %gid] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %m4_mpk = spirv.Load \"StorageBuffer\" %m4_mpk_p : i32\n"
      << "          %m4_b0 = spirv.BitwiseAnd %m4_mpk, %c_b0 : i32\n"
      << "          %m4_b1 = spirv.BitwiseAnd %m4_mpk, %c_b1 : i32\n"
      << "          %m4_b2 = spirv.BitwiseAnd %m4_mpk, %c_b2 : i32\n"
      << "          %m4_b3 = spirv.BitwiseAnd %m4_mpk, %c_b3 : i32\n"
      << "          %m4_k0 = spirv.INotEqual %m4_b0, %c0 : i32\n"
      << "          %m4_k1 = spirv.INotEqual %m4_b1, %c0 : i32\n"
      << "          %m4_k2 = spirv.INotEqual %m4_b2, %c0 : i32\n"
      << "          %m4_k3 = spirv.INotEqual %m4_b3, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^m4_v4f, ^m4_v4h\n"
      << "          ^m4_v4f:\n"
      << "            %m4_gp = spirv.AccessChain %b2_v4f[%c0, %gid] : " << b210::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %m4_gv = spirv.Load \"StorageBuffer\" %m4_gp : vector<4xf32>\n"
      << "            %m4_g0 = spirv.CompositeExtract %m4_gv[0 : i32] : vector<4xf32>\n"
      << "            %m4_g1 = spirv.CompositeExtract %m4_gv[1 : i32] : vector<4xf32>\n"
      << "            %m4_g2 = spirv.CompositeExtract %m4_gv[2 : i32] : vector<4xf32>\n"
      << "            %m4_g3 = spirv.CompositeExtract %m4_gv[3 : i32] : vector<4xf32>\n"
      << "            %m4_s0 = spirv.FMul %m4_g0, %m4_invk : f32\n"
      << "            %m4_s1 = spirv.FMul %m4_g1, %m4_invk : f32\n"
      << "            %m4_s2 = spirv.FMul %m4_g2, %m4_invk : f32\n"
      << "            %m4_s3 = spirv.FMul %m4_g3, %m4_invk : f32\n"
      << "            %m4_o0 = spirv.Select %m4_k0, %m4_s0, %z_f : i1, f32\n"
      << "            %m4_o1 = spirv.Select %m4_k1, %m4_s1, %z_f : i1, f32\n"
      << "            %m4_o2 = spirv.Select %m4_k2, %m4_s2, %z_f : i1, f32\n"
      << "            %m4_o3 = spirv.Select %m4_k3, %m4_s3, %z_f : i1, f32\n"
      << "            %m4_ov = spirv.CompositeConstruct %m4_o0, %m4_o1, %m4_o2, %m4_o3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %m4_dp = spirv.AccessChain %b0_v4f[%c0, %gid] : " << b210::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m4_dp, %m4_ov : vector<4xf32>\n"
      << "            spirv.Branch ^m4_v4d\n"
      << "          ^m4_v4h:\n"
      << "            %m4_hp = spirv.AccessChain %b2_v2i[%c0, %gid] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            %m4_hv = spirv.Load \"StorageBuffer\" %m4_hp : vector<2xi32>\n";
  b210::emit_rt_unpack_v2i_4f(out, "m4h", "%m4_hv", "%m4h_g0", "%m4h_g1", "%m4h_g2", "%m4h_g3");
  out << "            %m4h_s0 = spirv.FMul %m4h_g0, %m4_invk : f32\n"
      << "            %m4h_s1 = spirv.FMul %m4h_g1, %m4_invk : f32\n"
      << "            %m4h_s2 = spirv.FMul %m4h_g2, %m4_invk : f32\n"
      << "            %m4h_s3 = spirv.FMul %m4h_g3, %m4_invk : f32\n"
      << "            %m4h_o0 = spirv.Select %m4_k0, %m4h_s0, %z_f : i1, f32\n"
      << "            %m4h_o1 = spirv.Select %m4_k1, %m4h_s1, %z_f : i1, f32\n"
      << "            %m4h_o2 = spirv.Select %m4_k2, %m4h_s2, %z_f : i1, f32\n"
      << "            %m4h_o3 = spirv.Select %m4_k3, %m4h_s3, %z_f : i1, f32\n";
  b210::emit_rt_pack4_16(out, "m4h_p", "%m4h_o0", "%m4h_o1", "%m4h_o2", "%m4h_o3", "%m4h_ov");
  out << "            %m4h_dp = spirv.AccessChain %b0_v2i[%c0, %gid] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m4h_dp, %m4h_ov : vector<2xi32>\n"
      << "            spirv.Branch ^m4_v4d\n"
      << "          ^m4_v4d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m4_done\n"
      << "        ^m4_tail:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    const std::string idx = (k == 0) ? "%base" : ("%idx" + ks);
    if (k > 0) {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %ok" << k << ", ^m4t_go" << k << ", ^m4t_e" << k
          << "\n"
          << "          ^m4t_go" << k << ":\n";
    }
    out << "            %m4t_mp" << k << " = spirv.AccessChain %b3_i8[%c0, " << idx
        << "] : " << b210::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "            %m4t_mv" << k << " = spirv.Load \"StorageBuffer\" %m4t_mp" << k << " : i8\n"
        << "            %m4t_kp" << k << " = spirv.INotEqual %m4t_mv" << k << ", %c0_i8 : i8\n";
    emit_load_src_scalar("m4t_" + ks, idx, "%m4t_g" + ks);
    out << "            %m4t_sc" << k << " = spirv.FMul %m4t_g" << k << ", %m4_invk : f32\n"
        << "            %m4t_ov" << k << " = spirv.Select %m4t_kp" << k << ", %m4t_sc" << k
        << ", %z_f : i1, f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^m4ts32_" << k << ", ^m4ts16_" << k
        << "\n"
        << "            ^m4ts32_" << k << ":\n"
        << "              %m4tp32_" << k << " = spirv.AccessChain %b0_f32[%c0, " << idx
        << "] : " << b210::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %m4tp32_" << k << ", %m4t_ov" << k
        << " : f32\n"
        << "              spirv.Branch ^m4tsd_" << k << "\n"
        << "            ^m4ts16_" << k << ":\n";
    b210::emit_f32_to_i16_dt(out, "m4tb_" + ks, 1, "%m4t_ov" + ks, "%m4tbf_" + ks);
    b210::emit_f32_to_i16_dt(out, "m4th_" + ks, 2, "%m4t_ov" + ks, "%m4tfh_" + ks);
    out << "              %m4t16_" << k << " = spirv.Select %dt_bf, %m4tbf_" << k << ", %m4tfh_"
        << k << " : i1, i16\n"
        << "              %m4tp16_" << k << " = spirv.AccessChain %b0_i16[%c0, " << idx
        << "] : " << b210::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %m4tp16_" << k << ", %m4t16_" << k
        << " : i16\n"
        << "              spirv.Branch ^m4tsd_" << k << "\n"
        << "            ^m4tsd_" << k << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
    if (k > 0) {
      out << "            spirv.Branch ^m4t_e" << k << "\n"
          << "          ^m4t_e" << k << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    }
  }
  out << "          spirv.Branch ^m4_done\n"
      << "        ^m4_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^modes_done\n"
      // Exact Philox4x32-10 PRNG via spirv.UMulExtended (10 rounds, bit-identical)
      << "      ^philox_modes:\n"
      << "        %pc0_0 = spirv.IAdd %offset_lo, %gid : i32\n"
      << "        %pc0_ovf = spirv.ULessThan %pc0_0, %offset_lo : i32\n"
      << "        %pc0_car = spirv.Select %pc0_ovf, %c1, %c0 : i1, i32\n"
      << "        %pc1_0 = spirv.IAdd %offset_hi, %pc0_car : i32\n";
  for (int r = 0; r < 10; ++r) {
    const std::string c0_s = "%pc0_" + std::to_string(r);
    const std::string c1_s = (r == 0) ? "%pc1_0" : ("%plo1_" + std::to_string(r - 1));
    const std::string c2_s = (r == 0) ? "%c0" : ("%pc2_" + std::to_string(r));
    const std::string c3_s = (r == 0) ? "%domain" : ("%plo0_" + std::to_string(r - 1));
    const std::string k0_s = (r == 0) ? "%seed_lo" : ("%pk0_" + std::to_string(r));
    const std::string k1_s = (r == 0) ? "%seed_hi" : ("%pk1_" + std::to_string(r));
    out << "        %pm0_" << r << " = spirv.UMulExtended " << c0_s
        << ", %c_M0 : !spirv.struct<(i32, i32)>\n"
        << "        %plo0_" << r << " = spirv.CompositeExtract %pm0_" << r
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "        %phi0_" << r << " = spirv.CompositeExtract %pm0_" << r
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "        %pm1_" << r << " = spirv.UMulExtended " << c2_s
        << ", %c_M1 : !spirv.struct<(i32, i32)>\n"
        << "        %plo1_" << r << " = spirv.CompositeExtract %pm1_" << r
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "        %phi1_" << r << " = spirv.CompositeExtract %pm1_" << r
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "        %px0_" << r << " = spirv.BitwiseXor %phi1_" << r << ", " << c1_s << " : i32\n"
        << "        %pc0_" << (r + 1) << " = spirv.BitwiseXor %px0_" << r << ", " << k0_s
        << " : i32\n"
        << "        %px2_" << r << " = spirv.BitwiseXor %phi0_" << r << ", " << c3_s << " : i32\n"
        << "        %pc2_" << (r + 1) << " = spirv.BitwiseXor %px2_" << r << ", " << k1_s
        << " : i32\n";
    if (r < 9) {
      out << "        %pk0_" << (r + 1) << " = spirv.IAdd " << k0_s << ", %c_W0 : i32\n"
          << "        %pk1_" << (r + 1) << " = spirv.IAdd " << k1_s << ", %c_W1 : i32\n";
    }
  }
  const std::string rw[4] = {"%pc0_10", "%plo1_9", "%pc2_10", "%plo0_9"};
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_rrelu, ^mode8_rrelu, ^modes06_philox\n"
      // Mode 8: rrelu_with_noise (vectorized 16B/8B load + 2x vectorized 16B/8B stores!)
      << "        ^mode8_rrelu:\n"
      << "          %m8_lo = spirv.Bitcast %p0 : i32 to f32\n"
      << "          %m8_hi = spirv.Bitcast %p1 : i32 to f32\n"
      << "          %m8_sp = spirv.FSub %m8_hi, %m8_lo : f32\n";
  emit_load4_src("m8", "%m8_x0", "%m8_x1", "%m8_x2", "%m8_x3");
  for (int k = 0; k < 4; ++k) {
    out << "          %m8_sh" << k << " = spirv.ShiftRightLogical " << rw[k] << ", %c8 : i32, i32\n"
        << "          %m8_uf" << k << " = spirv.ConvertUToF %m8_sh" << k << " : i32 to f32\n"
        << "          %m8_u" << k << " = spirv.FMul %m8_uf" << k << ", %inv24_f : f32\n"
        << "          %m8_r" << k << " = spirv.GL.Fma %m8_u" << k << ", %m8_sp, %m8_lo : f32\n"
        << "          %m8_lt" << k << " = spirv.FOrdLessThan %m8_x" << k << ", %z_f : f32\n"
        << "          %m8_xr" << k << " = spirv.FMul %m8_x" << k << ", %m8_r" << k << " : f32\n"
        << "          %m8_ov" << k << " = spirv.Select %m8_lt" << k << ", %m8_xr" << k << ", %m8_x"
        << k << " : i1, f32\n"
        << "          %m8_nv" << k << " = spirv.Select %m8_lt" << k << ", %m8_r" << k
        << ", %one_f : i1, f32\n";
  }
  emit_store4_buf("m8o", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%m8_ov0", "%m8_ov1",
                  "%m8_ov2", "%m8_ov3");
  emit_store4_buf("m8n", "%b1_f32", "%b1_i16", "%b1_v4f", "%b1_v2i", "%m8_nv0", "%m8_nv1",
                  "%m8_nv2", "%m8_nv3");
  out << "          spirv.Branch ^rrelu_done\n"
      << "        ^modes06_philox:\n"
      << "        %mode_lt2 = spirv.ULessThan %mode, %c2 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %mode_lt2, ^m01, ^m235\n"
      << "        ^m01:\n"
      << "          %is_m0 = spirv.IEqual %mode, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_m0, ^mode0, ^mode1\n"
      // Mode 0: uniform [a, b) (16B v4f / 8B v2i coalesced store!)
      << "          ^mode0:\n"
      << "            %m0_a = spirv.Bitcast %p0 : i32 to f32\n"
      << "            %m0_sp = spirv.Bitcast %p1 : i32 to f32\n";
  for (int k = 0; k < 4; ++k) {
    out << "            %m0_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "            %m0_uf" << k << " = spirv.ConvertUToF %m0_sh" << k << " : i32 to f32\n"
        << "            %m0_u" << k << " = spirv.FMul %m0_uf" << k << ", %inv24_f : f32\n"
        << "            %m0_ov" << k << " = spirv.GL.Fma %m0_u" << k << ", %m0_sp, %m0_a : f32\n";
  }
  emit_store4_buf("m0", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%m0_ov0", "%m0_ov1", "%m0_ov2",
                  "%m0_ov3");
  out << "            spirv.Branch ^m01_d\n"
      // Mode 1: normal(mean, std) Box-Muller (branchless 2-pair + 16B v4f / 8B v2i store!)
      << "          ^mode1:\n"
      << "            %m1_mu = spirv.Bitcast %p0 : i32 to f32\n"
      << "            %m1_sd = spirv.Bitcast %p1 : i32 to f32\n";
  for (int p = 0; p < 2; ++p) {
    const int k0 = p * 2;
    const int k1 = p * 2 + 1;
    out << "            %m1_sa" << p << " = spirv.ShiftRightLogical " << rw[k0]
        << ", %c8 : i32, i32\n"
        << "            %m1_sb" << p << " = spirv.ShiftRightLogical " << rw[k1]
        << ", %c8 : i32, i32\n"
        << "            %m1_fa" << p << " = spirv.ConvertUToF %m1_sa" << p << " : i32 to f32\n"
        << "            %m1_fb" << p << " = spirv.ConvertUToF %m1_sb" << p << " : i32 to f32\n"
        << "            %m1_u1r" << p << " = spirv.GL.Fma %m1_fa" << p
        << ", %inv24_f, %inv25_f : f32\n"
        << "            %m1_u1" << p << " = spirv.GL.FMax %m1_u1r" << p << ", %fmin_f : f32\n"
        << "            %m1_th" << p << " = spirv.FMul %m1_fb" << p << ", %twopi24_f : f32\n"
        << "            %m1_lg" << p << " = spirv.GL.Log %m1_u1" << p << " : f32\n"
        << "            %m1_nl" << p << " = spirv.FMul %neg2_f, %m1_lg" << p << " : f32\n"
        << "            %m1_rd" << p << " = spirv.GL.Sqrt %m1_nl" << p << " : f32\n"
        << "            %m1_cs" << p << " = spirv.GL.Cos %m1_th" << p << " : f32\n"
        << "            %m1_sn" << p << " = spirv.GL.Sin %m1_th" << p << " : f32\n"
        << "            %m1_rc" << p << " = spirv.FMul %m1_rd" << p << ", %m1_cs" << p << " : f32\n"
        << "            %m1_rs" << p << " = spirv.FMul %m1_rd" << p << ", %m1_sn" << p << " : f32\n"
        << "            %m1_za" << p << " = spirv.GL.Fma %m1_rc" << p
        << ", %m1_sd, %m1_mu : f32\n"
        << "            %m1_zb" << p << " = spirv.GL.Fma %m1_rs" << p
        << ", %m1_sd, %m1_mu : f32\n";
  }
  emit_store4_buf("m1", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%m1_za0", "%m1_zb0", "%m1_za1",
                  "%m1_zb1");
  out << "            spirv.Branch ^m01_d\n"
      << "          ^m01_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p_done\n"
      << "        ^m235:\n"
      << "          %is_m56 = spirv.UGreaterThanEqual %mode, %c5 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_m56, ^m56, ^m23\n"
      << "          ^m56:\n"
      << "            %is_m5 = spirv.IEqual %mode, %c5 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_m5, ^mode5, ^mode6\n"
      // Mode 5: randint_i64 [low, high) (2x 16B v4i coalesced stores when %all4!)
      << "            ^mode5:\n"
      << "              %m5_hinz = spirv.INotEqual %p3, %c0 : i32\n";
  for (int k = 0; k < 4; ++k) {
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %m5_hinz, ^m5_hi" << k << ", ^m5_lo" << k
        << "\n"
        << "              ^m5_lo" << k << ":\n"
        << "                %m5_fm" << k << " = spirv.UMulExtended " << rw[k]
        << ", %p2 : !spirv.struct<(i32, i32)>\n"
        << "                %m5_fo" << k << " = spirv.CompositeExtract %m5_fm" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                spirv.Store \"Function\" %v_olo, %m5_fo" << k << " : i32\n"
        << "                spirv.Store \"Function\" %v_ohi, %c0 : i32\n"
        << "                spirv.Branch ^m5_od" << k << "\n"
        << "              ^m5_hi" << k << ":\n"
        << "                %m5_00_" << k << " = spirv.UMulExtended " << rw[k]
        << ", %p2 : !spirv.struct<(i32, i32)>\n"
        << "                %m5_00h_" << k << " = spirv.CompositeExtract %m5_00_" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                %m5_01_" << k << " = spirv.UMulExtended " << rw[k]
        << ", %p3 : !spirv.struct<(i32, i32)>\n"
        << "                %m5_01l_" << k << " = spirv.CompositeExtract %m5_01_" << k
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                %m5_01h_" << k << " = spirv.CompositeExtract %m5_01_" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                %m5_10_" << k << " = spirv.UMulExtended " << rw[k ^ 1]
        << ", %p2 : !spirv.struct<(i32, i32)>\n"
        << "                %m5_10l_" << k << " = spirv.CompositeExtract %m5_10_" << k
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                %m5_10h_" << k << " = spirv.CompositeExtract %m5_10_" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                %m5_11_" << k << " = spirv.UMulExtended " << rw[k ^ 1]
        << ", %p3 : !spirv.struct<(i32, i32)>\n"
        << "                %m5_11l_" << k << " = spirv.CompositeExtract %m5_11_" << k
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                %m5_11h_" << k << " = spirv.CompositeExtract %m5_11_" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                %m5_md0_" << k << " = spirv.IAdd %m5_00h_" << k << ", %m5_01l_" << k
        << " : i32\n"
        << "                %m5_mc0_" << k << " = spirv.ULessThan %m5_md0_" << k << ", %m5_00h_"
        << k << " : i32\n"
        << "                %m5_mu0_" << k << " = spirv.Select %m5_mc0_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                %m5_md1_" << k << " = spirv.IAdd %m5_md0_" << k << ", %m5_10l_" << k
        << " : i32\n"
        << "                %m5_mc1_" << k << " = spirv.ULessThan %m5_md1_" << k << ", %m5_md0_"
        << k << " : i32\n"
        << "                %m5_mu1_" << k << " = spirv.Select %m5_mc1_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                %m5_c64_" << k << " = spirv.IAdd %m5_mu0_" << k << ", %m5_mu1_" << k
        << " : i32\n"
        << "                %m5_s0_" << k << " = spirv.IAdd %m5_01h_" << k << ", %m5_10h_" << k
        << " : i32\n"
        << "                %m5_sc0_" << k << " = spirv.ULessThan %m5_s0_" << k << ", %m5_01h_" << k
        << " : i32\n"
        << "                %m5_su0_" << k << " = spirv.Select %m5_sc0_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                %m5_s1_" << k << " = spirv.IAdd %m5_s0_" << k << ", %m5_11l_" << k
        << " : i32\n"
        << "                %m5_sc1_" << k << " = spirv.ULessThan %m5_s1_" << k << ", %m5_s0_" << k
        << " : i32\n"
        << "                %m5_su1_" << k << " = spirv.Select %m5_sc1_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                %m5_ol_" << k << " = spirv.IAdd %m5_s1_" << k << ", %m5_c64_" << k
        << " : i32\n"
        << "                %m5_sc2_" << k << " = spirv.ULessThan %m5_ol_" << k << ", %m5_s1_" << k
        << " : i32\n"
        << "                %m5_su2_" << k << " = spirv.Select %m5_sc2_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                %m5_oh0_" << k << " = spirv.IAdd %m5_11h_" << k << ", %m5_su0_" << k
        << " : i32\n"
        << "                %m5_oh1_" << k << " = spirv.IAdd %m5_oh0_" << k << ", %m5_su1_" << k
        << " : i32\n"
        << "                %m5_oh_" << k << " = spirv.IAdd %m5_oh1_" << k << ", %m5_su2_" << k
        << " : i32\n"
        << "                spirv.Store \"Function\" %v_olo, %m5_ol_" << k << " : i32\n"
        << "                spirv.Store \"Function\" %v_ohi, %m5_oh_" << k << " : i32\n"
        << "                spirv.Branch ^m5_od" << k << "\n"
        << "              ^m5_od" << k << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %m5_olo" << k << " = spirv.Load \"Function\" %v_olo : i32\n"
        << "              %m5_ohi" << k << " = spirv.Load \"Function\" %v_ohi : i32\n"
        << "              %m5_rlo" << k << " = spirv.IAdd %p0, %m5_olo" << k << " : i32\n"
        << "              %m5_ac" << k << " = spirv.ULessThan %m5_rlo" << k << ", %p0 : i32\n"
        << "              %m5_acu" << k << " = spirv.Select %m5_ac" << k << ", %c1, %c0 : i1, i32\n"
        << "              %m5_rh0" << k << " = spirv.IAdd %p1, %m5_ohi" << k << " : i32\n"
        << "              %m5_rhi" << k << " = spirv.IAdd %m5_rh0" << k << ", %m5_acu" << k
        << " : i32\n";
  }
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %all4, ^m5_v4, ^m5_tail\n"
      << "              ^m5_v4:\n"
      << "                %m5_g2 = spirv.ShiftLeftLogical %gid, %c1 : i32, i32\n"
      << "                %m5_g2p = spirv.IAdd %m5_g2, %c1 : i32\n"
      << "                %m5_va = spirv.CompositeConstruct %m5_rlo0, %m5_rhi0, %m5_rlo1, %m5_rhi1 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %m5_vb = spirv.CompositeConstruct %m5_rlo2, %m5_rhi2, %m5_rlo3, %m5_rhi3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %m5_pa = spirv.AccessChain %b0_v4i[%c0, %m5_g2] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %m5_pb = spirv.AccessChain %b0_v4i[%c0, %m5_g2p] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %m5_pa, %m5_va : vector<4xi32>\n"
      << "                spirv.Store \"StorageBuffer\" %m5_pb, %m5_vb : vector<4xi32>\n"
      << "                spirv.Branch ^m5_sd\n"
      << "              ^m5_tail:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    const std::string idx = (k == 0) ? "%base" : ("%idx" + ks);
    if (k > 0) {
      out << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok" << k << ", ^m5t_g" << k << ", ^m5t_d"
          << k << "\n"
          << "                ^m5t_g" << k << ":\n";
    }
    out << "                  %m5t_v" << k << " = spirv.CompositeConstruct %m5_rlo" << k
        << ", %m5_rhi" << k << " : (i32, i32) -> vector<2xi32>\n"
        << "                  %m5t_p" << k << " = spirv.AccessChain %b0_v2i[%c0, " << idx
        << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %m5t_p" << k << ", %m5t_v" << k
        << " : vector<2xi32>\n";
    if (k > 0) {
      out << "                  spirv.Branch ^m5t_d" << k << "\n"
          << "                ^m5t_d" << k << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
  }
  out << "                spirv.Branch ^m5_sd\n"
      << "              ^m5_sd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m56_d\n"
      // Mode 6: exponential(lambd=p0) (16B v4f / 8B v2i coalesced store!)
      << "            ^mode6:\n"
      << "              %m6_lam = spirv.Bitcast %p0 : i32 to f32\n";
  for (int k = 0; k < 4; ++k) {
    out << "              %m6_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "              %m6_uf" << k << " = spirv.ConvertUToF %m6_sh" << k << " : i32 to f32\n"
        << "              %m6_u" << k << " = spirv.FMul %m6_uf" << k << ", %inv24_f : f32\n"
        << "              %m6_omu" << k << " = spirv.FSub %one_f, %m6_u" << k << " : f32\n"
        << "              %m6_up0_" << k << " = spirv.GL.FMax %m6_omu" << k << ", %eps23_f : f32\n"
        << "              %m6_up" << k << " = spirv.GL.FMin %m6_up0_" << k << ", %umax_f : f32\n"
        << "              %m6_lg" << k << " = spirv.GL.Log %m6_up" << k << " : f32\n"
        << "              %m6_nlg" << k << " = spirv.FNegate %m6_lg" << k << " : f32\n"
        << "              %m6_ov" << k << " = spirv.FDiv %m6_nlg" << k << ", %m6_lam : f32\n";
  }
  emit_store4_buf("m6", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%m6_ov0", "%m6_ov1", "%m6_ov2",
                  "%m6_ov3");
  out << "              spirv.Branch ^m56_d\n"
      << "            ^m56_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m235_d\n"
      << "          ^m23:\n"
      << "            %is_m2 = spirv.IEqual %mode, %c2 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_m2, ^mode2, ^mode3\n"
      // Mode 2: bernoulli(p) (scalar or vectorized tensor_p + 16B v4f / 8B v2i store!)
      << "            ^mode2:\n"
      << "              %m2_psc = spirv.Bitcast %p0 : i32 to f32\n"
      << "              spirv.Store \"Function\" %v_s0, %m2_psc : f32\n"
      << "              spirv.Store \"Function\" %v_s1, %m2_psc : f32\n"
      << "              spirv.Store \"Function\" %v_s2, %m2_psc : f32\n"
      << "              spirv.Store \"Function\" %v_s3, %m2_psc : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %tensor_p, ^m2_tp, ^m2_tpe\n"
      << "              ^m2_tp:\n";
  emit_load4_src("m2p", "%m2_pt0", "%m2_pt1", "%m2_pt2", "%m2_pt3");
  out << "                spirv.Store \"Function\" %v_s0, %m2_pt0 : f32\n"
      << "                spirv.Store \"Function\" %v_s1, %m2_pt1 : f32\n"
      << "                spirv.Store \"Function\" %v_s2, %m2_pt2 : f32\n"
      << "                spirv.Store \"Function\" %v_s3, %m2_pt3 : f32\n"
      << "                spirv.Branch ^m2_tpe\n"
      << "              ^m2_tpe:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n";
  for (int k = 0; k < 4; ++k) {
    out << "              %m2_pv" << k << " = spirv.Load \"Function\" %v_s" << k << " : f32\n"
        << "              %m2_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "              %m2_uf" << k << " = spirv.ConvertUToF %m2_sh" << k << " : i32 to f32\n"
        << "              %m2_u" << k << " = spirv.FMul %m2_uf" << k << ", %inv24_f : f32\n"
        << "              %m2_ht" << k << " = spirv.FOrdLessThan %m2_u" << k << ", %m2_pv" << k
        << " : f32\n"
        << "              %m2_ov" << k << " = spirv.Select %m2_ht" << k
        << ", %one_f, %z_f : i1, f32\n";
  }
  emit_store4_buf("m2", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%m2_ov0", "%m2_ov1", "%m2_ov2",
                  "%m2_ov3");
  out << "              spirv.Branch ^m23_d\n"
      // Mode 3: dropout_fwd (1x i32 packed mask store + 1x v4f/v2i load + 1x v4f/v2i store!)
      << "            ^mode3:\n"
      << "              %m3_pd = spirv.Bitcast %p0 : i32 to f32\n"
      << "              %m3_ik = spirv.Bitcast %p1 : i32 to f32\n"
      << "              %m3_pz = spirv.FOrdLessThanEqual %m3_pd, %z_f : f32\n"
      << "              %m3_pl1 = spirv.FOrdLessThan %m3_pd, %one_f : f32\n";
  for (int k = 0; k < 4; ++k) {
    out << "              %m3_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "              %m3_uf" << k << " = spirv.ConvertUToF %m3_sh" << k << " : i32 to f32\n"
        << "              %m3_u" << k << " = spirv.FMul %m3_uf" << k << ", %inv24_f : f32\n"
        << "              %m3_ge" << k << " = spirv.FOrdGreaterThanEqual %m3_u" << k
        << ", %m3_pd : f32\n"
        << "              %m3_km" << k << " = spirv.LogicalAnd %m3_pl1, %m3_ge" << k << " : i1\n"
        << "              %m3_kp" << k << " = spirv.LogicalOr %m3_pz, %m3_km" << k << " : i1\n";
  }
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %all4, ^m3_mk4, ^m3_mkt\n"
      << "              ^m3_mk4:\n"
      << "                %m3_p0 = spirv.Select %m3_kp0, %c1, %c0 : i1, i32\n"
      << "                %m3_p1 = spirv.Select %m3_kp1, %c_m1b, %c0 : i1, i32\n"
      << "                %m3_p2 = spirv.Select %m3_kp2, %c_m2b, %c0 : i1, i32\n"
      << "                %m3_p3 = spirv.Select %m3_kp3, %c_m3b, %c0 : i1, i32\n"
      << "                %m3_o01 = spirv.BitwiseOr %m3_p0, %m3_p1 : i32\n"
      << "                %m3_o23 = spirv.BitwiseOr %m3_p2, %m3_p3 : i32\n"
      << "                %m3_mpk = spirv.BitwiseOr %m3_o01, %m3_o23 : i32\n"
      << "                %m3_mp4 = spirv.AccessChain %b1_i32[%c0, %gid] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %m3_mp4, %m3_mpk : i32\n"
      << "                spirv.Branch ^m3_mkd\n"
      << "              ^m3_mkt:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string idx = (k == 0) ? "%base" : ("%idx" + std::to_string(k));
    if (k > 0) {
      out << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok" << k << ", ^m3mt_g" << k
          << ", ^m3mt_d" << k << "\n"
          << "                ^m3mt_g" << k << ":\n";
    }
    out << "                  %m3_m8_" << k << " = spirv.Select %m3_kp" << k
        << ", %c1_i8, %c0_i8 : i1, i8\n"
        << "                  %m3_mp" << k << " = spirv.AccessChain %b1_i8[%c0, " << idx
        << "] : " << b210::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %m3_mp" << k << ", %m3_m8_" << k
        << " : i8\n";
    if (k > 0) {
      out << "                  spirv.Branch ^m3mt_d" << k << "\n"
          << "                ^m3mt_d" << k << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
  }
  out << "                spirv.Branch ^m3_mkd\n"
      << "              ^m3_mkd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n";
  emit_load4_src("m3", "%m3_x0", "%m3_x1", "%m3_x2", "%m3_x3");
  for (int k = 0; k < 4; ++k) {
    out << "              %m3_sc" << k << " = spirv.FMul %m3_x" << k << ", %m3_ik : f32\n"
        << "              %m3_ov" << k << " = spirv.Select %m3_kp" << k << ", %m3_sc" << k
        << ", %z_f : i1, f32\n";
  }
  emit_store4_buf("m3", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%m3_ov0", "%m3_ov1", "%m3_ov2",
                  "%m3_ov3");
  out << "              spirv.Branch ^m23_d\n"
      << "            ^m23_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m235_d\n"
      << "          ^m235_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p_done\n"
      << "        ^p_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^rrelu_done\n"
      << "        ^rrelu_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^modes_done\n"
      << "      ^modes_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "      spirv.Branch ^all_rng_done\n"
      << "    ^all_rng_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i32, @arg0_v4f, @arg0_v2i, @arg0_v4i, "
      << "@arg1_f32, @arg1_i16, @arg1_i32, @arg1_v4f, @arg1_v2i, "
      << "@arg2_f32, @arg2_v4f, @arg2_v2i, @arg3_i32";
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// IMMEDIATE WIN #2: Hoisted-dt + Vec4-Unrolled `metaflux_general_cdist`
//                   (0 Driver Changes, <=40 VGPRs, 0 B LDS, 16 SG/SIMD!)
// =============================================================================
std::string build_b210_general_cdist_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b210::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b210::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg3_f32 bind(0, 3) {non_writable} : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b210::kSbI16 << "\n";
  for (std::size_t i = 4U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b210::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pd_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pd_b1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pd_b2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_res = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_hi16 = spirv.Constant " << static_cast<std::int32_t>(0xFFFF0000U) << " : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_qnan_bits = spirv.Constant 2143289344 : i32\n"
      << "    %qnan_f = spirv.Bitcast %c_qnan_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %eight_f = spirv.Constant 8.000000e+00 : f32\n"
      << "    %neg_one_f = spirv.Constant -1.000000e+00 : f32\n"
      << "    %huge_f = spirv.Constant 1.000000e+38 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b210::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << b210::kSbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b210::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1 : " << b210::kSbI16 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b210::kSbV4F32 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b210::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2 : " << b210::kSbI16 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b210::kSbV4F32 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b3_f32 = spirv.mlir.addressof @arg3_f32 : " << b210::kSbF32 << "\n"
      << "    %b3_i16 = spirv.mlir.addressof @arg3 : " << b210::kSbI16 << "\n";
  const char* const s_names[7] = {"total", "flags", "P", "R", "M", "p_bits", "inv_p_bits"};
  for (std::size_t si = 0U; si < 7U; ++si) {
    const std::size_t ai = 4U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << b210::kSbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b210::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_load_rt = [&](const std::string& pfx, const char* bf32, const char* bi16,
                          const std::string& idx_ssa, const std::string& out_ssa) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^ld32_" << pfx << ", ^ld16_" << pfx
        << "\n"
        << "            ^ld32_" << pfx << ":\n"
        << "              %lp32_" << pfx << " = spirv.AccessChain " << bf32 << "[%c0, " << idx_ssa
        << "] : " << b210::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << pfx << " = spirv.Load \"StorageBuffer\" %lp32_" << pfx
        << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << pfx << " : f32\n"
        << "              spirv.Branch ^ldd_" << pfx << "\n"
        << "            ^ld16_" << pfx << ":\n"
        << "              %lp16_" << pfx << " = spirv.AccessChain " << bi16 << "[%c0, " << idx_ssa
        << "] : " << b210::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lr16_" << pfx << " = spirv.Load \"StorageBuffer\" %lp16_" << pfx
        << " : i16\n"
        << "              %lu32_" << pfx << " = spirv.UConvert %lr16_" << pfx << " : i16 to i32\n"
        << "              %lbfi_" << pfx << " = spirv.ShiftLeftLogical %lu32_" << pfx
        << ", %c16 : i32, i32\n"
        << "              %lbff_" << pfx << " = spirv.Bitcast %lbfi_" << pfx << " : i32 to f32\n"
        << "              %lf16_" << pfx << " = spirv.Bitcast %lr16_" << pfx << " : i16 to f16\n"
        << "              %lf32_" << pfx << " = spirv.FConvert %lf16_" << pfx << " : f16 to f32\n"
        << "              %lsel_" << pfx << " = spirv.Select %dt_bf, %lbff_" << pfx << ", %lf32_"
        << pfx << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << pfx << " : f32\n"
        << "              spirv.Branch ^ldd_" << pfx << "\n"
        << "            ^ldd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_ssa << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  // Emit hoisted-dt 4x vectorized (when M%4==0) + scalar fallback L2/L1 inner k-loop into %v_acc
  // mode_l2_l1: 0 = L2-only (for bwd), 1 = L2-or-L1 (select via %is_l2)
  auto emit_fast_k_l2_l1 = [&](const std::string& pfx, const std::string& b1_ssa,
                               const std::string& b2_ssa, bool allow_l1) {
    auto emit_body = [&](const std::string& dp, int dt_mode) {
      out << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %m_al4, ^v4g_" << dp << ", ^scg_" << dp << "\n"
          // Vectorized 16B v4f / 8B v2i loop (M % 4 == 0 -> b1 and b2 are multiples of 4!)
          << "            ^v4g_" << dp << ":\n"
          << "              %b1v_" << dp << " = spirv.ShiftRightLogical " << b1_ssa
          << ", %c2 : i32, i32\n"
          << "              %b2v_" << dp << " = spirv.ShiftRightLogical " << b2_ssa
          << ", %c2 : i32, i32\n"
          << "              spirv.Store \"Function\" %v_k, %c0 : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^v4h_" << dp << "\n"
          << "              ^v4h_" << dp << ":\n"
          << "                %kv_" << dp << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                %kc_" << dp << " = spirv.ULessThan %kv_" << dp << ", %m_q4 : i32\n"
          << "                spirv.BranchConditional %kc_" << dp << ", ^v4b_" << dp << ", ^v4e_"
          << dp << "\n"
          << "              ^v4b_" << dp << ":\n"
          << "                %i1v_" << dp << " = spirv.IAdd %b1v_" << dp << ", %kv_" << dp
          << " : i32\n"
          << "                %i2v_" << dp << " = spirv.IAdd %b2v_" << dp << ", %kv_" << dp
          << " : i32\n";
      if (dt_mode == 0) {
        b210::emit_load4_f32_dt(out, dp + "_1", 0, "%b1_v4f", "%b1_v2i", "%i1v_" + dp,
                                "%a0_" + dp, "%a1_" + dp, "%a2_" + dp, "%a3_" + dp);
        b210::emit_load4_f32_dt(out, dp + "_2", 0, "%b2_v4f", "%b2_v2i", "%i2v_" + dp,
                                "%b0_" + dp, "%b1_" + dp, "%b2_" + dp, "%b3_" + dp);
      } else {
        out << "                %vp1_" << dp << " = spirv.AccessChain %b1_v2i[%c0, %i1v_" << dp
            << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                %vv1_" << dp << " = spirv.Load \"StorageBuffer\" %vp1_" << dp
            << " : vector<2xi32>\n"
            << "                %vp2_" << dp << " = spirv.AccessChain %b2_v2i[%c0, %i2v_" << dp
            << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                %vv2_" << dp << " = spirv.Load \"StorageBuffer\" %vp2_" << dp
            << " : vector<2xi32>\n";
        b210::emit_rt_unpack_v2i_4f(out, dp + "_1", "%vv1_" + dp, "%a0_" + dp, "%a1_" + dp,
                                    "%a2_" + dp, "%a3_" + dp);
        b210::emit_rt_unpack_v2i_4f(out, dp + "_2", "%vv2_" + dp, "%b0_" + dp, "%b1_" + dp,
                                    "%b2_" + dp, "%b3_" + dp);
      }
      out << "                %ac0_" << dp << " = spirv.Load \"Function\" %v_acc : f32\n";
      std::string acc_cur = "%ac0_" + dp;
      for (int q = 0; q < 4; ++q) {
        const std::string qs = dp + "_" + std::to_string(q);
        out << "                %df_" << qs << " = spirv.FSub %a" << q << "_" << dp << ", %b" << q
            << "_" << dp << " : f32\n";
        if (allow_l1) {
          out << "                %ad_" << qs << " = spirv.GL.FAbs %df_" << qs << " : f32\n"
              << "                %sq_" << qs << " = spirv.FMul %df_" << qs << ", %df_" << qs
              << " : f32\n"
              << "                %tm_" << qs << " = spirv.Select %is_l2, %sq_" << qs << ", %ad_"
              << qs << " : i1, f32\n"
              << "                %na_" << qs << " = spirv.FAdd " << acc_cur << ", %tm_" << qs
              << " : f32\n";
        } else {
          out << "                %na_" << qs << " = spirv.GL.Fma %df_" << qs << ", %df_" << qs
              << ", " << acc_cur << " : f32\n";
        }
        acc_cur = "%na_" + qs;
      }
      out << "                spirv.Store \"Function\" %v_acc, " << acc_cur << " : f32\n"
          << "                %kvn_" << dp << " = spirv.IAdd %kv_" << dp << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_k, %kvn_" << dp << " : i32\n"
          << "                spirv.Branch ^v4h_" << dp << "\n"
          << "              ^v4e_" << dp << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^kd_" << dp << "\n"
          // General scalar loop (hoisted dt, 0 per-iteration dt branches!)
          << "            ^scg_" << dp << ":\n"
          << "              spirv.Store \"Function\" %v_k, %c0 : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^sch_" << dp << "\n"
          << "              ^sch_" << dp << ":\n"
          << "                %ks_" << dp << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                %ksc_" << dp << " = spirv.ULessThan %ks_" << dp << ", %M : i32\n"
          << "                spirv.BranchConditional %ksc_" << dp << ", ^scb_" << dp << ", ^sce_"
          << dp << "\n"
          << "              ^scb_" << dp << ":\n"
          << "                %i1s_" << dp << " = spirv.IAdd " << b1_ssa << ", %ks_" << dp
          << " : i32\n"
          << "                %i2s_" << dp << " = spirv.IAdd " << b2_ssa << ", %ks_" << dp
          << " : i32\n";
      if (dt_mode == 0) {
        b210::emit_load_f32_dt(out, dp + "_s1", 0, "%b1_f32", "%b1_i16", "%i1s_" + dp, "%sa_" + dp);
        b210::emit_load_f32_dt(out, dp + "_s2", 0, "%b2_f32", "%b2_i16", "%i2s_" + dp, "%sb_" + dp);
      } else {
        b210::emit_load_f32_dt(out, dp + "_sb1", 1, "%b1_f32", "%b1_i16", "%i1s_" + dp,
                               "%sab_" + dp);
        b210::emit_load_f32_dt(out, dp + "_sh1", 2, "%b1_f32", "%b1_i16", "%i1s_" + dp,
                               "%sah_" + dp);
        out << "                %sa_" << dp << " = spirv.Select %dt_bf, %sab_" << dp << ", %sah_"
            << dp << " : i1, f32\n";
        b210::emit_load_f32_dt(out, dp + "_sb2", 1, "%b2_f32", "%b2_i16", "%i2s_" + dp,
                               "%sbb_" + dp);
        b210::emit_load_f32_dt(out, dp + "_sh2", 2, "%b2_f32", "%b2_i16", "%i2s_" + dp,
                               "%sbh_" + dp);
        out << "                %sb_" << dp << " = spirv.Select %dt_bf, %sbb_" << dp << ", %sbh_"
            << dp << " : i1, f32\n";
      }
      out << "                %sdf_" << dp << " = spirv.FSub %sa_" << dp << ", %sb_" << dp
          << " : f32\n"
          << "                %sac_" << dp << " = spirv.Load \"Function\" %v_acc : f32\n";
      if (allow_l1) {
        out << "                %sad_" << dp << " = spirv.GL.FAbs %sdf_" << dp << " : f32\n"
            << "                %ssq_" << dp << " = spirv.FMul %sdf_" << dp << ", %sdf_" << dp
            << " : f32\n"
            << "                %stm_" << dp << " = spirv.Select %is_l2, %ssq_" << dp << ", %sad_"
            << dp << " : i1, f32\n"
            << "                %san_" << dp << " = spirv.FAdd %sac_" << dp << ", %stm_" << dp
            << " : f32\n";
      } else {
        out << "                %san_" << dp << " = spirv.GL.Fma %sdf_" << dp << ", %sdf_" << dp
            << ", %sac_" << dp << " : f32\n";
      }
      out << "                spirv.Store \"Function\" %v_acc, %san_" << dp << " : f32\n"
          << "                %ksn_" << dp << " = spirv.IAdd %ks_" << dp << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_k, %ksn_" << dp << " : i32\n"
          << "                spirv.Branch ^sch_" << dp << "\n"
          << "              ^sce_" << dp << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^kd_" << dp << "\n"
          << "            ^kd_" << dp << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^kdf_" << pfx << ", ^kdh_" << pfx << "\n"
        << "          ^kdf_" << pfx << ":\n";
    emit_body(pfx + "_f", 0);
    out << "            spirv.Branch ^kdd_" << pfx << "\n"
        << "          ^kdh_" << pfx << ":\n";
    emit_body(pfx + "_h", 1);
    out << "            spirv.Branch ^kdd_" << pfx << "\n"
        << "          ^kdd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    %gidx_ok = spirv.ULessThan %gidx, %total : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %gidx_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %dm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %dmode = spirv.BitwiseAnd %dm_sh, %c7 : i32\n"
      << "      %pd_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %pd_b = spirv.BitwiseAnd %pd_sh, %c1 : i32\n"
      << "      %is_pdist = spirv.INotEqual %pd_b, %c0 : i32\n"
      << "      %m_rem = spirv.BitwiseAnd %M, %c3 : i32\n"
      << "      %m_al4 = spirv.IEqual %m_rem, %c0 : i32\n"
      << "      %m_q4 = spirv.ShiftRightLogical %M, %c2 : i32, i32\n"
      << "      %Pz = spirv.IEqual %P, %c0 : i32\n"
      << "      %P_safe = spirv.Select %Pz, %c1, %P : i1, i32\n"
      << "      %p_f = spirv.Bitcast %p_bits : i32 to f32\n"
      << "      %invp_z = spirv.IEqual %inv_p_bits, %c0 : i32\n"
      << "      %invp_raw = spirv.Bitcast %inv_p_bits : i32 to f32\n"
      << "      %invp_fb = spirv.FDiv %one_f, %p_f : f32\n"
      << "      %invp_f = spirv.Select %invp_z, %invp_fb, %invp_raw : i1, f32\n"
      << "      %is_bwd = spirv.UGreaterThanEqual %dmode, %c5 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_bwd, ^bwd_path, ^fwd_path\n"
      << "      ^fwd_path:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_pdist, ^fwd_pdist, ^fwd_cdist\n"
      << "      ^fwd_pdist:\n"
      << "        %pd_2n = spirv.ShiftLeftLogical %P, %c1 : i32, i32\n"
      << "        %pd_2nm1 = spirv.ISub %pd_2n, %c1 : i32\n"
      << "        %pd_nf = spirv.ConvertUToF %pd_2nm1 : i32 to f32\n"
      << "        %pd_kf = spirv.ConvertUToF %gidx : i32 to f32\n"
      << "        %pd_n2 = spirv.FMul %pd_nf, %pd_nf : f32\n"
      << "        %pd_8k = spirv.FMul %eight_f, %pd_kf : f32\n"
      << "        %pd_dr = spirv.FSub %pd_n2, %pd_8k : f32\n"
      << "        %pd_dp = spirv.FOrdGreaterThan %pd_dr, %z_f : f32\n"
      << "        %pd_ds = spirv.Select %pd_dp, %pd_dr, %z_f : i1, f32\n"
      << "        %pd_sq = spirv.GL.Sqrt %pd_ds : f32\n"
      << "        %pd_num = spirv.FSub %pd_nf, %pd_sq : f32\n"
      << "        %pd_hf = spirv.FMul %half_f, %pd_num : f32\n"
      << "        %pd_fl = spirv.GL.Floor %pd_hf : f32\n"
      << "        %pd_i0r = spirv.ConvertFToS %pd_fl : f32 to i32\n"
      << "        %pd_ilt0 = spirv.SLessThan %pd_i0r, %c0 : i32\n"
      << "        %pd_i0a = spirv.Select %pd_ilt0, %c0, %pd_i0r : i1, i32\n"
      << "        %pd_nm2r = spirv.ISub %P, %c2 : i32\n"
      << "        %pd_nge2 = spirv.UGreaterThanEqual %P, %c2 : i32\n"
      << "        %pd_max_i = spirv.Select %pd_nge2, %pd_nm2r, %c0 : i1, i32\n"
      << "        %pd_igtm = spirv.UGreaterThan %pd_i0a, %pd_max_i : i32\n"
      << "        %pd_i0 = spirv.Select %pd_igtm, %pd_max_i, %pd_i0a : i1, i32\n"
      << "        spirv.Store \"Function\" %v_pd_i, %pd_i0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^pd_dnh\n"
      << "        ^pd_dnh:\n"
      << "          %pd_ic1 = spirv.Load \"Function\" %v_pd_i : i32\n"
      << "          %pd_ip1a = spirv.IAdd %pd_ic1, %c1 : i32\n"
      << "          %pd_tri1 = spirv.IMul %pd_ic1, %pd_ip1a : i32\n"
      << "          %pd_th1 = spirv.ShiftRightLogical %pd_tri1, %c1 : i32, i32\n"
      << "          %pd_in1 = spirv.IMul %pd_ic1, %P : i32\n"
      << "          %pd_st1 = spirv.ISub %pd_in1, %pd_th1 : i32\n"
      << "          %pd_gt0 = spirv.UGreaterThan %pd_ic1, %c0 : i32\n"
      << "          %pd_stk = spirv.UGreaterThan %pd_st1, %gidx : i32\n"
      << "          %pd_dn = spirv.LogicalAnd %pd_gt0, %pd_stk : i1\n"
      << "          spirv.BranchConditional %pd_dn, ^pd_dnb, ^pd_dne\n"
      << "        ^pd_dnb:\n"
      << "          %pd_im1 = spirv.ISub %pd_ic1, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_pd_i, %pd_im1 : i32\n"
      << "          spirv.Branch ^pd_dnh\n"
      << "        ^pd_dne:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^pd_uph\n"
      << "        ^pd_uph:\n"
      << "          %pd_ic2 = spirv.Load \"Function\" %v_pd_i : i32\n"
      << "          %pd_ip1b = spirv.IAdd %pd_ic2, %c1 : i32\n"
      << "          %pd_ip2b = spirv.IAdd %pd_ic2, %c2 : i32\n"
      << "          %pd_tri2 = spirv.IMul %pd_ip1b, %pd_ip2b : i32\n"
      << "          %pd_th2 = spirv.ShiftRightLogical %pd_tri2, %c1 : i32, i32\n"
      << "          %pd_in2 = spirv.IMul %pd_ip1b, %P : i32\n"
      << "          %pd_st2 = spirv.ISub %pd_in2, %pd_th2 : i32\n"
      << "          %pd_ltn = spirv.ULessThan %pd_ip1b, %P : i32\n"
      << "          %pd_lek = spirv.ULessThanEqual %pd_st2, %gidx : i32\n"
      << "          %pd_up = spirv.LogicalAnd %pd_ltn, %pd_lek : i1\n"
      << "          spirv.BranchConditional %pd_up, ^pd_upb, ^pd_upe\n"
      << "        ^pd_upb:\n"
      << "          spirv.Store \"Function\" %v_pd_i, %pd_ip1b : i32\n"
      << "          spirv.Branch ^pd_uph\n"
      << "        ^pd_upe:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %pd_i = spirv.Load \"Function\" %v_pd_i : i32\n"
      << "        %pd_ip1f = spirv.IAdd %pd_i, %c1 : i32\n"
      << "        %pd_trif = spirv.IMul %pd_i, %pd_ip1f : i32\n"
      << "        %pd_thf = spirv.ShiftRightLogical %pd_trif, %c1 : i32, i32\n"
      << "        %pd_inf = spirv.IMul %pd_i, %P : i32\n"
      << "        %pd_stf = spirv.ISub %pd_inf, %pd_thf : i32\n"
      << "        %pd_rem = spirv.ISub %gidx, %pd_stf : i32\n"
      << "        %pd_j = spirv.IAdd %pd_rem, %pd_ip1f : i32\n"
      << "        %pd_b1 = spirv.IMul %pd_i, %M : i32\n"
      << "        %pd_b2 = spirv.IMul %pd_j, %M : i32\n"
      << "        spirv.Store \"Function\" %v_pd_b1, %pd_b1 : i32\n"
      << "        spirv.Store \"Function\" %v_pd_b2, %pd_b2 : i32\n"
      << "        spirv.Branch ^fwd_idx_d\n"
      << "      ^fwd_cdist:\n"
      << "        %Rz = spirv.IEqual %R, %c0 : i32\n"
      << "        %R_safe = spirv.Select %Rz, %c1, %R : i1, i32\n"
      << "        %r_i = spirv.UMod %gidx, %R_safe : i32\n"
      << "        %t0 = spirv.UDiv %gidx, %R_safe : i32\n"
      << "        %p_i = spirv.UMod %t0, %P_safe : i32\n"
      << "        %b_i = spirv.UDiv %t0, %P_safe : i32\n"
      << "        %bp = spirv.IMul %b_i, %P : i32\n"
      << "        %row1 = spirv.IAdd %bp, %p_i : i32\n"
      << "        %cd_b1 = spirv.IMul %row1, %M : i32\n"
      << "        %br = spirv.IMul %b_i, %R : i32\n"
      << "        %row2 = spirv.IAdd %br, %r_i : i32\n"
      << "        %cd_b2 = spirv.IMul %row2, %M : i32\n"
      << "        spirv.Store \"Function\" %v_pd_b1, %cd_b1 : i32\n"
      << "        spirv.Store \"Function\" %v_pd_b2, %cd_b2 : i32\n"
      << "        spirv.Branch ^fwd_idx_d\n"
      << "      ^fwd_idx_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %base1 = spirv.Load \"Function\" %v_pd_b1 : i32\n"
      << "      %base2 = spirv.Load \"Function\" %v_pd_b2 : i32\n"
      << "      spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "      %dm_lt2 = spirv.ULessThan %dmode, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %dm_lt2, ^dm01, ^dm24\n"
      << "      ^dm01:\n"
      << "        %is_l2 = spirv.IEqual %dmode, %c0 : i32\n";
  emit_fast_k_l2_l1("f01", "%base1", "%base2", true);
  out << "        %s01 = spirv.Load \"Function\" %v_acc : f32\n"
      << "        %sq_s01 = spirv.GL.Sqrt %s01 : f32\n"
      << "        %r01 = spirv.Select %is_l2, %sq_s01, %s01 : i1, f32\n"
      << "        spirv.Store \"Function\" %v_res, %r01 : f32\n"
      << "        spirv.Branch ^dm_d\n"
      << "      ^dm24:\n"
      << "        %is_linf = spirv.IEqual %dmode, %c2 : i32\n"
      << "        %is_l0 = spirv.IEqual %dmode, %c3 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_linf, ^dm_inf, ^dm_0p\n"
      << "        ^dm_inf:\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^li_h\n"
      << "          ^li_h:\n"
      << "            %ki = spirv.Load \"Function\" %v_k : i32\n"
      << "            %ci = spirv.ULessThan %ki, %M : i32\n"
      << "            spirv.BranchConditional %ci, ^li_b, ^li_e\n"
      << "          ^li_b:\n"
      << "            %i1i = spirv.IAdd %base1, %ki : i32\n"
      << "            %i2i = spirv.IAdd %base2, %ki : i32\n";
  emit_load_rt("ci_1", "%b1_f32", "%b1_i16", "%i1i", "%ai");
  emit_load_rt("ci_2", "%b2_f32", "%b2_i16", "%i2i", "%bi");
  out << "            %dfi = spirv.FSub %ai, %bi : f32\n"
      << "            %adi = spirv.GL.FAbs %dfi : f32\n"
      << "            %aci = spirv.Load \"Function\" %v_acc : f32\n"
      << "            %dnani = spirv.FUnordNotEqual %adi, %adi : f32\n"
      << "            %anani = spirv.FUnordNotEqual %aci, %aci : f32\n"
      << "            %anyni = spirv.LogicalOr %dnani, %anani : i1\n"
      << "            %gti = spirv.FOrdGreaterThan %adi, %aci : f32\n"
      << "            %mxi = spirv.Select %gti, %adi, %aci : i1, f32\n"
      << "            %ani = spirv.Select %anyni, %qnan_f, %mxi : i1, f32\n"
      << "            spirv.Store \"Function\" %v_acc, %ani : f32\n"
      << "            %kin = spirv.IAdd %ki, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %kin : i32\n"
      << "            spirv.Branch ^li_h\n"
      << "          ^li_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %ri = spirv.Load \"Function\" %v_acc : f32\n"
      << "          spirv.Store \"Function\" %v_res, %ri : f32\n"
      << "          spirv.Branch ^dm24_d\n"
      << "        ^dm_0p:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_l0, ^dm_l0, ^dm_gp\n"
      << "          ^dm_l0:\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^l0_h\n"
      << "            ^l0_h:\n"
      << "              %k0 = spirv.Load \"Function\" %v_k : i32\n"
      << "              %c0c = spirv.ULessThan %k0, %M : i32\n"
      << "              spirv.BranchConditional %c0c, ^l0_b, ^l0_e\n"
      << "            ^l0_b:\n"
      << "              %i10 = spirv.IAdd %base1, %k0 : i32\n"
      << "              %i20 = spirv.IAdd %base2, %k0 : i32\n";
  emit_load_rt("c0_1", "%b1_f32", "%b1_i16", "%i10", "%a0");
  emit_load_rt("c0_2", "%b2_f32", "%b2_i16", "%i20", "%b0");
  out << "              %neq0 = spirv.FUnordNotEqual %a0, %b0 : f32\n"
      << "              %inc0 = spirv.Select %neq0, %one_f, %z_f : i1, f32\n"
      << "              %ac0 = spirv.Load \"Function\" %v_acc : f32\n"
      << "              %an0 = spirv.FAdd %ac0, %inc0 : f32\n"
      << "              spirv.Store \"Function\" %v_acc, %an0 : f32\n"
      << "              %k0n = spirv.IAdd %k0, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %k0n : i32\n"
      << "              spirv.Branch ^l0_h\n"
      << "            ^l0_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %r0 = spirv.Load \"Function\" %v_acc : f32\n"
      << "            spirv.Store \"Function\" %v_res, %r0 : f32\n"
      << "            spirv.Branch ^dm0p_d\n"
      << "          ^dm_gp:\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^lp_h\n"
      << "            ^lp_h:\n"
      << "              %kp = spirv.Load \"Function\" %v_k : i32\n"
      << "              %cp = spirv.ULessThan %kp, %M : i32\n"
      << "              spirv.BranchConditional %cp, ^lp_b, ^lp_e\n"
      << "            ^lp_b:\n"
      << "              %i1p = spirv.IAdd %base1, %kp : i32\n"
      << "              %i2p = spirv.IAdd %base2, %kp : i32\n";
  emit_load_rt("cp_1", "%b1_f32", "%b1_i16", "%i1p", "%ap");
  emit_load_rt("cp_2", "%b2_f32", "%b2_i16", "%i2p", "%bp_v");
  out << "              %dfp = spirv.FSub %ap, %bp_v : f32\n"
      << "              %adp = spirv.GL.FAbs %dfp : f32\n"
      << "              %pgt0 = spirv.FOrdGreaterThan %adp, %z_f : f32\n"
      << "              %dsf = spirv.Select %pgt0, %adp, %one_f : i1, f32\n"
      << "              %pw = spirv.GL.Pow %dsf, %p_f : f32\n"
      << "              %tm0 = spirv.Select %pgt0, %pw, %z_f : i1, f32\n"
      << "              %dnp = spirv.FUnordNotEqual %adp, %adp : f32\n"
      << "              %tmp = spirv.Select %dnp, %adp, %tm0 : i1, f32\n"
      << "              %acp = spirv.Load \"Function\" %v_acc : f32\n"
      << "              %anp = spirv.FAdd %acp, %tmp : f32\n"
      << "              spirv.Store \"Function\" %v_acc, %anp : f32\n"
      << "              %kpn = spirv.IAdd %kp, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %kpn : i32\n"
      << "              spirv.Branch ^lp_h\n"
      << "            ^lp_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sp = spirv.Load \"Function\" %v_acc : f32\n"
      << "            %sgt0 = spirv.FOrdGreaterThan %sp, %z_f : f32\n"
      << "            %ssf = spirv.Select %sgt0, %sp, %one_f : i1, f32\n"
      << "            %rp0 = spirv.GL.Pow %ssf, %invp_f : f32\n"
      << "            %rp1 = spirv.Select %sgt0, %rp0, %z_f : i1, f32\n"
      << "            %snp = spirv.FUnordNotEqual %sp, %sp : f32\n"
      << "            %rp = spirv.Select %snp, %sp, %rp1 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_res, %rp : f32\n"
      << "            spirv.Branch ^dm0p_d\n"
      << "          ^dm0p_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^dm24_d\n"
      << "        ^dm24_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^dm_d\n"
      << "      ^dm_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "        spirv.Branch ^fb_done\n"
      // Backward modes: dmode 5 (L2 bwd), 6 (L1 bwd), 7 (Lp bwd) + pdist bwd
      << "      ^bwd_path:\n"
      << "        %Mz = spirv.IEqual %M, %c0 : i32\n"
      << "        %M_safe = spirv.Select %Mz, %c1, %M : i1, i32\n"
      << "        %bm_i = spirv.UMod %gidx, %M_safe : i32\n"
      << "        %bt0 = spirv.UDiv %gidx, %M_safe : i32\n";
  emit_load_rt("bx1m", "%b1_f32", "%b1_i16", "%gidx", "%bx1_m");
  out << "        spirv.Store \"Function\" %v_res, %z_f : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_pdist, ^bwd_pdist, ^bwd_cdist\n"
      << "        ^bwd_pdist:\n"
      << "          %pdb_l1 = spirv.IEqual %dmode, %c6 : i32\n"
      << "          %pdb_l2 = spirv.IEqual %dmode, %c5 : i32\n"
      << "          %pdb_p0 = spirv.FOrdEqual %p_f, %z_f : f32\n"
      << "          %pdb_inf = spirv.FOrdGreaterThan %p_f, %huge_f : f32\n"
      << "          %pdb_pm1 = spirv.FSub %p_f, %one_f : f32\n"
      << "          spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^pdb_jh\n"
      << "          ^pdb_jh:\n"
      << "            %pdb_j = spirv.Load \"Function\" %v_r : i32\n"
      << "            %pdb_jlt = spirv.ULessThan %pdb_j, %P : i32\n"
      << "            spirv.BranchConditional %pdb_jlt, ^pdb_jb, ^pdb_je\n"
      << "          ^pdb_jb:\n"
      << "            %pdb_neq = spirv.INotEqual %pdb_j, %bt0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %pdb_neq, ^pdb_go, ^pdb_sk\n"
      << "            ^pdb_go:\n"
      << "              %pdb_ilt = spirv.ULessThan %bt0, %pdb_j : i32\n"
      << "              %pdb_a = spirv.Select %pdb_ilt, %bt0, %pdb_j : i1, i32\n"
      << "              %pdb_b = spirv.Select %pdb_ilt, %pdb_j, %bt0 : i1, i32\n"
      << "              %pdb_ap1 = spirv.IAdd %pdb_a, %c1 : i32\n"
      << "              %pdb_tri = spirv.IMul %pdb_a, %pdb_ap1 : i32\n"
      << "              %pdb_th = spirv.ShiftRightLogical %pdb_tri, %c1 : i32, i32\n"
      << "              %pdb_an = spirv.IMul %pdb_a, %P : i32\n"
      << "              %pdb_st = spirv.ISub %pdb_an, %pdb_th : i32\n"
      << "              %pdb_ba = spirv.ISub %pdb_b, %pdb_ap1 : i32\n"
      << "              %pdb_k = spirv.IAdd %pdb_st, %pdb_ba : i32\n"
      << "              %pdb_jm = spirv.IMul %pdb_j, %M : i32\n"
      << "              %pdb_xi = spirv.IAdd %pdb_jm, %bm_i : i32\n";
  emit_load_rt("pdb_gd", "%b3_f32", "%b3_i16", "%pdb_k", "%pdb_gd");
  emit_load_rt("pdb_d", "%b2_f32", "%b2_i16", "%pdb_k", "%pdb_dist");
  emit_load_rt("pdb_xj", "%b1_f32", "%b1_i16", "%pdb_xi", "%pdb_xjm");
  out << "              %pdb_df = spirv.FSub %bx1_m, %pdb_xjm : f32\n"
      << "              %pdb_ad = spirv.GL.FAbs %pdb_df : f32\n"
      << "              %pdb_gt0 = spirv.FOrdGreaterThan %pdb_df, %z_f : f32\n"
      << "              %pdb_lt0 = spirv.FOrdLessThan %pdb_df, %z_f : f32\n"
      << "              %pdb_eq0 = spirv.FOrdEqual %pdb_df, %z_f : f32\n"
      << "              %pdb_s0 = spirv.Select %pdb_eq0, %z_f, %pdb_df : i1, f32\n"
      << "              %pdb_s1 = spirv.Select %pdb_lt0, %neg_one_f, %pdb_s0 : i1, f32\n"
      << "              %pdb_sg = spirv.Select %pdb_gt0, %one_f, %pdb_s1 : i1, f32\n"
      << "              %pdb_gds = spirv.FMul %pdb_gd, %pdb_sg : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %pdb_l1, ^pdb_m1, ^pdb_m2p\n"
      << "              ^pdb_m1:\n"
      << "                %pdb_a1 = spirv.Load \"Function\" %v_res : f32\n"
      << "                %pdb_n1 = spirv.FAdd %pdb_a1, %pdb_gds : f32\n"
      << "                spirv.Store \"Function\" %v_res, %pdb_n1 : f32\n"
      << "                spirv.Branch ^pdb_md\n"
      << "              ^pdb_m2p:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %pdb_l2, ^pdb_m2, ^pdb_mp\n"
      << "                ^pdb_m2:\n"
      << "                  %pdb_dp2 = spirv.FOrdGreaterThan %pdb_dist, %z_f : f32\n"
      << "                  %pdb_ds2 = spirv.Select %pdb_dp2, %pdb_dist, %one_f : i1, f32\n"
      << "                  %pdb_nm2 = spirv.FMul %pdb_gd, %pdb_df : f32\n"
      << "                  %pdb_q2 = spirv.FDiv %pdb_nm2, %pdb_ds2 : f32\n"
      << "                  %pdb_t20 = spirv.Select %pdb_dp2, %pdb_q2, %z_f : i1, f32\n"
      << "                  %pdb_dn2 = spirv.FUnordNotEqual %pdb_dist, %pdb_dist : f32\n"
      << "                  %pdb_t2 = spirv.Select %pdb_dn2, %pdb_dist, %pdb_t20 : i1, f32\n"
      << "                  %pdb_a2 = spirv.Load \"Function\" %v_res : f32\n"
      << "                  %pdb_n2 = spirv.FAdd %pdb_a2, %pdb_t2 : f32\n"
      << "                  spirv.Store \"Function\" %v_res, %pdb_n2 : f32\n"
      << "                  spirv.Branch ^pdb_m2pd\n"
      << "                ^pdb_mp:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %pdb_p0, ^pdb_mpd, ^pdb_mpnz\n"
      << "                  ^pdb_mpnz:\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %pdb_inf, ^pdb_mpi, ^pdb_mpg\n"
      << "                    ^pdb_mpi:\n"
      << "                      %pdb_ih = spirv.FOrdEqual %pdb_ad, %pdb_dist : f32\n"
      << "                      %pdb_it0 = spirv.Select %pdb_ih, %pdb_gds, %z_f : i1, f32\n"
      << "                      %pdb_in = spirv.FUnordNotEqual %pdb_dist, %pdb_dist : f32\n"
      << "                      %pdb_it = spirv.Select %pdb_in, %qnan_f, %pdb_it0 : i1, f32\n"
      << "                      %pdb_ai = spirv.Load \"Function\" %v_res : f32\n"
      << "                      %pdb_ni = spirv.FAdd %pdb_ai, %pdb_it : f32\n"
      << "                      spirv.Store \"Function\" %v_res, %pdb_ni : f32\n"
      << "                      spirv.Branch ^pdb_mpig\n"
      << "                    ^pdb_mpg:\n"
      << "                      %pdb_dpg = spirv.FOrdGreaterThan %pdb_dist, %z_f : f32\n"
      << "                      %pdb_apg = spirv.FOrdGreaterThan %pdb_ad, %z_f : f32\n"
      << "                      %pdb_okg = spirv.LogicalAnd %pdb_dpg, %pdb_apg : i1\n"
      << "                      %pdb_dsg = spirv.Select %pdb_okg, %pdb_dist, %one_f : i1, f32\n"
      << "                      %pdb_asg = spirv.Select %pdb_okg, %pdb_ad, %one_f : i1, f32\n"
      << "                      %pdb_rat = spirv.FDiv %pdb_asg, %pdb_dsg : f32\n"
      << "                      %pdb_rp = spirv.GL.Pow %pdb_rat, %pdb_pm1 : f32\n"
      << "                      %pdb_vg = spirv.FMul %pdb_gds, %pdb_rp : f32\n"
      << "                      %pdb_vg0 = spirv.Select %pdb_okg, %pdb_vg, %z_f : i1, f32\n"
      << "                      %pdb_dng = spirv.FUnordNotEqual %pdb_dist, %pdb_dist : f32\n"
      << "                      %pdb_tg = spirv.Select %pdb_dng, %pdb_dist, %pdb_vg0 : i1, f32\n"
      << "                      %pdb_ag = spirv.Load \"Function\" %v_res : f32\n"
      << "                      %pdb_ng = spirv.FAdd %pdb_ag, %pdb_tg : f32\n"
      << "                      spirv.Store \"Function\" %v_res, %pdb_ng : f32\n"
      << "                      spirv.Branch ^pdb_mpig\n"
      << "                    ^pdb_mpig:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^pdb_mpd\n"
      << "                  ^pdb_mpd:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^pdb_m2pd\n"
      << "                ^pdb_m2pd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^pdb_md\n"
      << "              ^pdb_md:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^pdb_sk\n"
      << "            ^pdb_sk:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %pdb_jn = spirv.IAdd %pdb_j, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_r, %pdb_jn : i32\n"
      << "            spirv.Branch ^pdb_jh\n"
      << "          ^pdb_je:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^bwd_pc_d\n"
      << "        ^bwd_cdist:\n"
      << "        %bp_i = spirv.UMod %bt0, %P_safe : i32\n"
      << "        %bb_i = spirv.UDiv %bt0, %P_safe : i32\n"
      << "        %bbp = spirv.IMul %bb_i, %P : i32\n"
      << "        %brow1 = spirv.IAdd %bbp, %bp_i : i32\n"
      << "        %bbase1 = spirv.IMul %brow1, %M : i32\n"
      << "        %bgd_b = spirv.IMul %brow1, %R : i32\n"
      << "        %bbr = spirv.IMul %bb_i, %R : i32\n"
      << "        %bx2_b = spirv.IMul %bbr, %M : i32\n"
      << "        %is_b1 = spirv.IEqual %dmode, %c6 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_b1, ^bwd_l1, ^bwd_2p\n"
      // dmode == 6: L1 backward (hoisted dt outside r-loop!)
      << "        ^bwd_l1:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^b1_f32, ^b1_16\n";
  auto emit_bwd_l1 = [&](const std::string& bt, int dt_mode) {
    out << "            spirv.Store \"Function\" %v_r, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^b1h_" << bt << "\n"
        << "            ^b1h_" << bt << ":\n"
        << "              %b1r_" << bt << " = spirv.Load \"Function\" %v_r : i32\n"
        << "              %b1lt_" << bt << " = spirv.ULessThan %b1r_" << bt << ", %R : i32\n"
        << "              spirv.BranchConditional %b1lt_" << bt << ", ^b1b_" << bt << ", ^b1e_"
        << bt << "\n"
        << "            ^b1b_" << bt << ":\n"
        << "              %b1gi_" << bt << " = spirv.IAdd %bgd_b, %b1r_" << bt << " : i32\n"
        << "              %b1rm_" << bt << " = spirv.IMul %b1r_" << bt << ", %M : i32\n"
        << "              %b1xr_" << bt << " = spirv.IAdd %bx2_b, %b1rm_" << bt << " : i32\n"
        << "              %b1xi_" << bt << " = spirv.IAdd %b1xr_" << bt << ", %bm_i : i32\n";
    if (dt_mode == 0) {
      b210::emit_load_f32_dt(out, "b1gd_" + bt, 0, "%b3_f32", "%b3_i16", "%b1gi_" + bt,
                             "%b1gd_" + bt);
      b210::emit_load_f32_dt(out, "b1x2_" + bt, 0, "%b2_f32", "%b2_i16", "%b1xi_" + bt,
                             "%b1x2_" + bt);
    } else {
      b210::emit_load_f32_dt(out, "b1gdb_" + bt, 1, "%b3_f32", "%b3_i16", "%b1gi_" + bt,
                             "%b1gdb_" + bt);
      b210::emit_load_f32_dt(out, "b1gdh_" + bt, 2, "%b3_f32", "%b3_i16", "%b1gi_" + bt,
                             "%b1gdh_" + bt);
      out << "              %b1gd_" << bt << " = spirv.Select %dt_bf, %b1gdb_" << bt << ", %b1gdh_"
          << bt << " : i1, f32\n";
      b210::emit_load_f32_dt(out, "b1x2b_" + bt, 1, "%b2_f32", "%b2_i16", "%b1xi_" + bt,
                             "%b1x2b_" + bt);
      b210::emit_load_f32_dt(out, "b1x2h_" + bt, 2, "%b2_f32", "%b2_i16", "%b1xi_" + bt,
                             "%b1x2h_" + bt);
      out << "              %b1x2_" << bt << " = spirv.Select %dt_bf, %b1x2b_" << bt << ", %b1x2h_"
          << bt << " : i1, f32\n";
    }
    out << "              %b1df_" << bt << " = spirv.FSub %bx1_m, %b1x2_" << bt << " : f32\n"
        << "              %b1gt_" << bt << " = spirv.FOrdGreaterThan %b1df_" << bt << ", %z_f : f32\n"
        << "              %b1l0_" << bt << " = spirv.FOrdLessThan %b1df_" << bt << ", %z_f : f32\n"
        << "              %b1e0_" << bt << " = spirv.FOrdEqual %b1df_" << bt << ", %z_f : f32\n"
        << "              %b1s0_" << bt << " = spirv.Select %b1e0_" << bt << ", %z_f, %b1df_" << bt
        << " : i1, f32\n"
        << "              %b1s1_" << bt << " = spirv.Select %b1l0_" << bt << ", %neg_one_f, %b1s0_"
        << bt << " : i1, f32\n"
        << "              %b1sg_" << bt << " = spirv.Select %b1gt_" << bt << ", %one_f, %b1s1_"
        << bt << " : i1, f32\n"
        << "              %b1ac_" << bt << " = spirv.Load \"Function\" %v_res : f32\n"
        << "              %b1an_" << bt << " = spirv.GL.Fma %b1gd_" << bt << ", %b1sg_" << bt
        << ", %b1ac_" << bt << " : f32\n"
        << "              spirv.Store \"Function\" %v_res, %b1an_" << bt << " : f32\n"
        << "              %b1rn_" << bt << " = spirv.IAdd %b1r_" << bt << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_r, %b1rn_" << bt << " : i32\n"
        << "              spirv.Branch ^b1h_" << bt << "\n"
        << "            ^b1e_" << bt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  out << "          ^b1_f32:\n";
  emit_bwd_l1("f", 0);
  out << "            spirv.Branch ^b1_dt_d\n"
      << "          ^b1_16:\n";
  emit_bwd_l1("h", 1);
  out << "            spirv.Branch ^b1_dt_d\n"
      << "          ^b1_dt_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^bwd_dm_d\n"
      // dmode == 5 (L2 bwd: vectorized 4x k-loop!) or dmode == 7 (Lp bwd)
      << "        ^bwd_2p:\n"
      << "          %is_b2 = spirv.IEqual %dmode, %c5 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_b2, ^bwd_l2, ^bwd_lp\n"
      << "          ^bwd_l2:\n"
      << "            spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^b2_rh\n"
      << "            ^b2_rh:\n"
      << "              %b2_r = spirv.Load \"Function\" %v_r : i32\n"
      << "              %b2_rlt = spirv.ULessThan %b2_r, %R : i32\n"
      << "              spirv.BranchConditional %b2_rlt, ^b2_rb, ^b2_re\n"
      << "            ^b2_rb:\n"
      << "              %b2_rm = spirv.IMul %b2_r, %M : i32\n"
      << "              %b2_b2 = spirv.IAdd %bx2_b, %b2_rm : i32\n";
  emit_fast_k_l2_l1("b2k", "%bbase1", "%b2_b2", false);
  out << "              %b2_sq = spirv.Load \"Function\" %v_acc : f32\n"
      << "              %b2_dist = spirv.GL.Sqrt %b2_sq : f32\n"
      << "              %b2_gdi = spirv.IAdd %bgd_b, %b2_r : i32\n"
      << "              %b2_x2i = spirv.IAdd %b2_b2, %bm_i : i32\n";
  emit_load_rt("b2gd", "%b3_f32", "%b3_i16", "%b2_gdi", "%b2_gd");
  emit_load_rt("b2x2", "%b2_f32", "%b2_i16", "%b2_x2i", "%b2_x2m");
  out << "              %b2_dm = spirv.FSub %bx1_m, %b2_x2m : f32\n"
      << "              %b2_dpos = spirv.FOrdGreaterThan %b2_dist, %z_f : f32\n"
      << "              %b2_dsf = spirv.Select %b2_dpos, %b2_dist, %one_f : i1, f32\n"
      << "              %b2_num = spirv.FMul %b2_gd, %b2_dm : f32\n"
      << "              %b2_q = spirv.FDiv %b2_num, %b2_dsf : f32\n"
      << "              %b2_t0 = spirv.Select %b2_dpos, %b2_q, %z_f : i1, f32\n"
      << "              %b2_dn = spirv.FUnordNotEqual %b2_dist, %b2_dist : f32\n"
      << "              %b2_tm = spirv.Select %b2_dn, %b2_dist, %b2_t0 : i1, f32\n"
      << "              %b2_oa = spirv.Load \"Function\" %v_res : f32\n"
      << "              %b2_na = spirv.FAdd %b2_oa, %b2_tm : f32\n"
      << "              spirv.Store \"Function\" %v_res, %b2_na : f32\n"
      << "              %b2_rn = spirv.IAdd %b2_r, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_r, %b2_rn : i32\n"
      << "              spirv.Branch ^b2_rh\n"
      << "            ^b2_re:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^bwd_2p_d\n"
      // dmode == 7: general Lp backward (p==0, p==inf, 0<p<inf)
      << "          ^bwd_lp:\n"
      << "            %bp_is0 = spirv.FOrdEqual %p_f, %z_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %bp_is0, ^bp_done, ^bp_nz\n"
      << "            ^bp_nz:\n"
      << "              %bp_isinf = spirv.FOrdGreaterThan %p_f, %huge_f : f32\n"
      << "              %bp_pm1 = spirv.FSub %p_f, %one_f : f32\n"
      << "              spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^bp_rh\n"
      << "              ^bp_rh:\n"
      << "                %bp_r = spirv.Load \"Function\" %v_r : i32\n"
      << "                %bp_rlt = spirv.ULessThan %bp_r, %R : i32\n"
      << "                spirv.BranchConditional %bp_rlt, ^bp_rb, ^bp_re\n"
      << "              ^bp_rb:\n"
      << "                %bp_rm = spirv.IMul %bp_r, %M : i32\n"
      << "                %bp_b2 = spirv.IAdd %bx2_b, %bp_rm : i32\n"
      << "                %bp_gdi = spirv.IAdd %bgd_b, %bp_r : i32\n"
      << "                %bp_x2i = spirv.IAdd %bp_b2, %bm_i : i32\n";
  emit_load_rt("bpgd", "%b3_f32", "%b3_i16", "%bp_gdi", "%bp_gd");
  emit_load_rt("bpx2", "%b2_f32", "%b2_i16", "%bp_x2i", "%bp_x2m");
  out << "                %bp_dm = spirv.FSub %bx1_m, %bp_x2m : f32\n"
      << "                %bp_adm = spirv.GL.FAbs %bp_dm : f32\n"
      << "                %bp_gt = spirv.FOrdGreaterThan %bp_dm, %z_f : f32\n"
      << "                %bp_lt0 = spirv.FOrdLessThan %bp_dm, %z_f : f32\n"
      << "                %bp_s1 = spirv.Select %bp_lt0, %neg_one_f, %z_f : i1, f32\n"
      << "                %bp_sg = spirv.Select %bp_gt, %one_f, %bp_s1 : i1, f32\n"
      << "                spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %bp_isinf, ^bp_inf, ^bp_gen\n"
      << "                ^bp_inf:\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^bpi_kh\n"
      << "                  ^bpi_kh:\n"
      << "                    %bpi_k = spirv.Load \"Function\" %v_k : i32\n"
      << "                    %bpi_klt = spirv.ULessThan %bpi_k, %M : i32\n"
      << "                    spirv.BranchConditional %bpi_klt, ^bpi_kb, ^bpi_ke\n"
      << "                  ^bpi_kb:\n"
      << "                    %bpi_i1 = spirv.IAdd %bbase1, %bpi_k : i32\n"
      << "                    %bpi_i2 = spirv.IAdd %bp_b2, %bpi_k : i32\n";
  emit_load_rt("bpik1", "%b1_f32", "%b1_i16", "%bpi_i1", "%bpi_a");
  emit_load_rt("bpik2", "%b2_f32", "%b2_i16", "%bpi_i2", "%bpi_b");
  out << "                    %bpi_df = spirv.FSub %bpi_a, %bpi_b : f32\n"
      << "                    %bpi_ad = spirv.GL.FAbs %bpi_df : f32\n"
      << "                    %bpi_ac = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    %bpi_dn = spirv.FUnordNotEqual %bpi_ad, %bpi_ad : f32\n"
      << "                    %bpi_an = spirv.FUnordNotEqual %bpi_ac, %bpi_ac : f32\n"
      << "                    %bpi_anyn = spirv.LogicalOr %bpi_dn, %bpi_an : i1\n"
      << "                    %bpi_gt = spirv.FOrdGreaterThan %bpi_ad, %bpi_ac : f32\n"
      << "                    %bpi_mx = spirv.Select %bpi_gt, %bpi_ad, %bpi_ac : i1, f32\n"
      << "                    %bpi_nv = spirv.Select %bpi_anyn, %qnan_f, %bpi_mx : i1, f32\n"
      << "                    spirv.Store \"Function\" %v_acc, %bpi_nv : f32\n"
      << "                    %bpi_kn = spirv.IAdd %bpi_k, %c1 : i32\n"
      << "                    spirv.Store \"Function\" %v_k, %bpi_kn : i32\n"
      << "                    spirv.Branch ^bpi_kh\n"
      << "                  ^bpi_ke:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %bpi_md = spirv.Load \"Function\" %v_acc : f32\n"
      << "                  %bpi_hit = spirv.FOrdEqual %bp_adm, %bpi_md : f32\n"
      << "                  %bpi_gds = spirv.FMul %bp_gd, %bp_sg : f32\n"
      << "                  %bpi_t0 = spirv.Select %bpi_hit, %bpi_gds, %z_f : i1, f32\n"
      << "                  %bpi_mn = spirv.FUnordNotEqual %bpi_md, %bpi_md : f32\n"
      << "                  %bpi_tm = spirv.Select %bpi_mn, %qnan_f, %bpi_t0 : i1, f32\n"
      << "                  %bpi_oa = spirv.Load \"Function\" %v_res : f32\n"
      << "                  %bpi_na = spirv.FAdd %bpi_oa, %bpi_tm : f32\n"
      << "                  spirv.Store \"Function\" %v_res, %bpi_na : f32\n"
      << "                  spirv.Branch ^bp_ig_d\n"
      << "                ^bp_gen:\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^bpg_kh\n"
      << "                  ^bpg_kh:\n"
      << "                    %bpg_k = spirv.Load \"Function\" %v_k : i32\n"
      << "                    %bpg_klt = spirv.ULessThan %bpg_k, %M : i32\n"
      << "                    spirv.BranchConditional %bpg_klt, ^bpg_kb, ^bpg_ke\n"
      << "                  ^bpg_kb:\n"
      << "                    %bpg_i1 = spirv.IAdd %bbase1, %bpg_k : i32\n"
      << "                    %bpg_i2 = spirv.IAdd %bp_b2, %bpg_k : i32\n";
  emit_load_rt("bpgk1", "%b1_f32", "%b1_i16", "%bpg_i1", "%bpg_a");
  emit_load_rt("bpgk2", "%b2_f32", "%b2_i16", "%bpg_i2", "%bpg_b");
  out << "                    %bpg_df = spirv.FSub %bpg_a, %bpg_b : f32\n"
      << "                    %bpg_ad = spirv.GL.FAbs %bpg_df : f32\n"
      << "                    %bpg_gt = spirv.FOrdGreaterThan %bpg_ad, %z_f : f32\n"
      << "                    %bpg_dsf = spirv.Select %bpg_gt, %bpg_ad, %one_f : i1, f32\n"
      << "                    %bpg_pw = spirv.GL.Pow %bpg_dsf, %p_f : f32\n"
      << "                    %bpg_t0 = spirv.Select %bpg_gt, %bpg_pw, %z_f : i1, f32\n"
      << "                    %bpg_dn = spirv.FUnordNotEqual %bpg_ad, %bpg_ad : f32\n"
      << "                    %bpg_tm = spirv.Select %bpg_dn, %bpg_ad, %bpg_t0 : i1, f32\n"
      << "                    %bpg_ac = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    %bpg_an = spirv.FAdd %bpg_ac, %bpg_tm : f32\n"
      << "                    spirv.Store \"Function\" %v_acc, %bpg_an : f32\n"
      << "                    %bpg_kn = spirv.IAdd %bpg_k, %c1 : i32\n"
      << "                    spirv.Store \"Function\" %v_k, %bpg_kn : i32\n"
      << "                    spirv.Branch ^bpg_kh\n"
      << "                  ^bpg_ke:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %bpg_sp = spirv.Load \"Function\" %v_acc : f32\n"
      << "                  %bpg_spos = spirv.FOrdGreaterThan %bpg_sp, %z_f : f32\n"
      << "                  %bpg_ssf = spirv.Select %bpg_spos, %bpg_sp, %one_f : i1, f32\n"
      << "                  %bpg_dist0 = spirv.GL.Pow %bpg_ssf, %invp_f : f32\n"
      << "                  %bpg_dist = spirv.Select %bpg_spos, %bpg_dist0, %z_f : i1, f32\n"
      << "                  %bpg_dpos = spirv.FOrdGreaterThan %bpg_dist, %z_f : f32\n"
      << "                  %bpg_apos = spirv.FOrdGreaterThan %bp_adm, %z_f : f32\n"
      << "                  %bpg_ok = spirv.LogicalAnd %bpg_dpos, %bpg_apos : i1\n"
      << "                  %bpg_ds = spirv.Select %bpg_ok, %bpg_dist, %one_f : i1, f32\n"
      << "                  %bpg_as = spirv.Select %bpg_ok, %bp_adm, %one_f : i1, f32\n"
      << "                  %bpg_rat = spirv.FDiv %bpg_as, %bpg_ds : f32\n"
      << "                  %bpg_rp = spirv.GL.Pow %bpg_rat, %bp_pm1 : f32\n"
      << "                  %bpg_gds = spirv.FMul %bp_gd, %bp_sg : f32\n"
      << "                  %bpg_val = spirv.FMul %bpg_gds, %bpg_rp : f32\n"
      << "                  %bpg_v0 = spirv.Select %bpg_ok, %bpg_val, %z_f : i1, f32\n"
      << "                  %bpg_sn = spirv.FUnordNotEqual %bpg_sp, %bpg_sp : f32\n"
      << "                  %bpg_vf = spirv.Select %bpg_sn, %bpg_sp, %bpg_v0 : i1, f32\n"
      << "                  %bpg_oa = spirv.Load \"Function\" %v_res : f32\n"
      << "                  %bpg_na = spirv.FAdd %bpg_oa, %bpg_vf : f32\n"
      << "                  spirv.Store \"Function\" %v_res, %bpg_na : f32\n"
      << "                  spirv.Branch ^bp_ig_d\n"
      << "                ^bp_ig_d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %bp_rn = spirv.IAdd %bp_r, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_r, %bp_rn : i32\n"
      << "                spirv.Branch ^bp_rh\n"
      << "              ^bp_re:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^bp_done\n"
      << "            ^bp_done:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^bwd_2p_d\n"
      << "          ^bwd_2p_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^bwd_dm_d\n"
      << "        ^bwd_dm_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "          spirv.Branch ^bwd_pc_d\n"
      << "        ^bwd_pc_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fb_done\n"
      << "      ^fb_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %out_v = spirv.Load \"Function\" %v_res : f32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %dt_f32, ^st32, ^st16\n"
      << "      ^st32:\n"
      << "        %sp32 = spirv.AccessChain %b0_f32[%c0, %gidx] : " << b210::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "        spirv.Store \"StorageBuffer\" %sp32, %out_v : f32\n"
      << "        spirv.Branch ^std\n"
      << "      ^st16:\n"
      << "        %sp16 = spirv.AccessChain %b0_i16[%c0, %gidx] : " << b210::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n";
  b210::emit_f32_to_i16_dt(out, "ob", 1, "%out_v", "%sbf");
  b210::emit_f32_to_i16_dt(out, "oh", 2, "%out_v", "%sf16");
  out << "        %so16 = spirv.Select %dt_bf, %sbf, %sf16 : i1, i16\n"
      << "        spirv.Store \"StorageBuffer\" %sp16, %so16 : i16\n"
      << "        spirv.Branch ^std\n"
      << "      ^std:\n"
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
      << "@arg0_f32, @arg1_f32, @arg1_v4f, @arg1_v2i, @arg2_f32, @arg2_v4f, @arg2_v2i, @arg3_f32";
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #1 (178): `metaflux_general_cdist_lds` (Batch 215 Upgrade B!)
//   9 params = 3 SSBO + 6 PushConstant (24 B), 7,680 B bank-conflict-free v4f LDS
//   (@shA[160 x v4f] + @shB[320 x v4f], stride=5 v4f = 20 f32, <= 8,192 B),
//   32x64 output tile (16x8 threads x 4x4 reg tile, K_TILE=16),
//   3-in-flight VMEM clause + ds_store_b128 + 4x-vectorized ds_load_b128 compute,
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64!
// =============================================================================
std::string build_b210_cdist_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgA = "!spirv.ptr<!spirv.array<160 x vector<4xf32>>, Workgroup>";
  const char* const wgB = "!spirv.ptr<!spirv.array<320 x vector<4xf32>>, Workgroup>";
  const char* const pWgV4 = "!spirv.ptr<vector<4xf32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shA : " << wgA << "\n"
      << "  spirv.GlobalVariable @shB : " << wgB << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b210::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b210::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b210::kSbV2I32 << "\n";
  for (std::size_t i = 3U; i < 9U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b210::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      out << "    %v_c" << i << j << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
    }
  }
  out << "    %v_kb = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ii = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_jj = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_t0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_t1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_t2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_t3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_v4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c40 = spirv.Constant 40 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c80 = spirv.Constant 80 : i32\n"
      << "    %c120 = spirv.Constant 120 : i32\n"
      << "    %c160 = spirv.Constant 160 : i32\n"
      << "    %c240 = spirv.Constant 240 : i32\n"
      << "    %c_hi16 = spirv.Constant " << static_cast<std::int32_t>(0xFFFF0000U) << " : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_qnan_bits = spirv.Constant 2143289344 : i32\n"
      << "    %qnan_f = spirv.Bitcast %c_qnan_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgx = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgy = spirv.CompositeExtract %wid_v[1 : i32] : vector<3xi32>\n"
      << "    %wgz = spirv.CompositeExtract %wid_v[2 : i32] : vector<3xi32>\n"
      << "    %shA = spirv.mlir.addressof @shA : " << wgA << "\n"
      << "    %shB = spirv.mlir.addressof @shB : " << wgB << "\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b210::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << b210::kSbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b210::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1 : " << b210::kSbI16 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b210::kSbV4F32 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b210::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2 : " << b210::kSbI16 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b210::kSbV4F32 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b210::kSbV2I32 << "\n";
  const char* const s_names[6] = {"flags", "P", "R", "M", "p_bits", "inv_p_bits"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    const std::size_t ai = 3U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << b210::kSbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b210::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %dmode = spirv.BitwiseAnd %dm_sh, %c7 : i32\n"
      << "    %pd_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %pd_b = spirv.BitwiseAnd %pd_sh, %c1 : i32\n"
      << "    %is_pdist = spirv.INotEqual %pd_b, %c0 : i32\n"
      // 2D 8-row P-strip L2 workgroup swizzle for cdist (!is_pdist): exact bijection on
      // [0, nwgx) x [0, nwgy) keeping 8 concurrent P-tiles sharing the SAME x2 rows in L2!
      << "    spirv.Store \"Function\" %v_k, %wgx : i32\n"
      << "    spirv.Store \"Function\" %v_q, %wgy : i32\n"
      << "    %sw_p63 = spirv.IAdd %R, %c63 : i32\n"
      << "    %nwgx = spirv.ShiftRightLogical %sw_p63, %c6 : i32, i32\n"
      << "    %sw_p31 = spirv.IAdd %P, %c31 : i32\n"
      << "    %nwgy = spirv.ShiftRightLogical %sw_p31, %c5 : i32, i32\n"
      << "    %sw_gx1 = spirv.UGreaterThan %nwgx, %c1 : i32\n"
      << "    %sw_gy1 = spirv.UGreaterThan %nwgy, %c1 : i32\n"
      << "    %sw_gok = spirv.LogicalAnd %sw_gx1, %sw_gy1 : i1\n"
      << "    %sw_npd = spirv.LogicalNot %is_pdist : i1\n"
      << "    %sw_in0 = spirv.ULessThan %wgx, %nwgx : i32\n"
      << "    %sw_in1 = spirv.ULessThan %wgy, %nwgy : i32\n"
      << "    %sw_in = spirv.LogicalAnd %sw_in0, %sw_in1 : i1\n"
      << "    %sw_do0 = spirv.LogicalAnd %sw_gok, %sw_npd : i1\n"
      << "    %sw_do = spirv.LogicalAnd %sw_do0, %sw_in : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %sw_do, ^sw_go, ^sw_done\n"
      << "    ^sw_go:\n"
      << "      %sw_ly = spirv.IMul %wgy, %nwgx : i32\n"
      << "      %sw_lin = spirv.IAdd %sw_ly, %wgx : i32\n"
      << "      %sw_ssz = spirv.ShiftLeftLogical %nwgx, %c3 : i32, i32\n"
      << "      %sw_grp = spirv.UDiv %sw_lin, %sw_ssz : i32\n"
      << "      %sw_gm = spirv.IMul %sw_grp, %sw_ssz : i32\n"
      << "      %sw_rem = spirv.ISub %sw_lin, %sw_gm : i32\n"
      << "      %sw_y0 = spirv.ShiftLeftLogical %sw_grp, %c3 : i32, i32\n"
      << "      %sw_rh = spirv.ISub %nwgy, %sw_y0 : i32\n"
      << "      %sw_f8 = spirv.UGreaterThanEqual %sw_rh, %c8 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %sw_f8, ^sw_8, ^sw_t\n"
      << "      ^sw_8:\n"
      << "        %sw_x8 = spirv.ShiftRightLogical %sw_rem, %c3 : i32, i32\n"
      << "        %sw_r8 = spirv.BitwiseAnd %sw_rem, %c7 : i32\n"
      << "        %sw_y8 = spirv.IAdd %sw_y0, %sw_r8 : i32\n"
      << "        spirv.Store \"Function\" %v_k, %sw_x8 : i32\n"
      << "        spirv.Store \"Function\" %v_q, %sw_y8 : i32\n"
      << "        spirv.Branch ^sw_bd\n"
      << "      ^sw_t:\n"
      << "        %sw_xt = spirv.UDiv %sw_rem, %sw_rh : i32\n"
      << "        %sw_xm = spirv.IMul %sw_xt, %sw_rh : i32\n"
      << "        %sw_rt = spirv.ISub %sw_rem, %sw_xm : i32\n"
      << "        %sw_yt = spirv.IAdd %sw_y0, %sw_rt : i32\n"
      << "        spirv.Store \"Function\" %v_k, %sw_xt : i32\n"
      << "        spirv.Store \"Function\" %v_q, %sw_yt : i32\n"
      << "        spirv.Branch ^sw_bd\n"
      << "      ^sw_bd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^sw_done\n"
      << "    ^sw_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    %sw_wgx = spirv.Load \"Function\" %v_k : i32\n"
      << "    %sw_wgy = spirv.Load \"Function\" %v_q : i32\n"
      << "    %r_tile = spirv.ShiftLeftLogical %sw_wgx, %c6 : i32, i32\n"
      << "    %p_tile = spirv.ShiftLeftLogical %sw_wgy, %c5 : i32, i32\n"
      << "    %p_ok_wg = spirv.ULessThan %p_tile, %P : i32\n"
      << "    %r_ok_wg = spirv.ULessThan %r_tile, %R : i32\n"
      << "    %wg_ok0 = spirv.LogicalAnd %p_ok_wg, %r_ok_wg : i1\n"
      << "    %r_max = spirv.IAdd %r_tile, %c63 : i32\n"
      << "    %pd_skip0 = spirv.ULessThanEqual %r_max, %p_tile : i32\n"
      << "    %pd_skip = spirv.LogicalAnd %is_pdist, %pd_skip0 : i1\n"
      << "    %pd_keep = spirv.LogicalNot %pd_skip : i1\n"
      << "    %wg_ok = spirv.LogicalAnd %wg_ok0, %pd_keep : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %wg_ok, ^wg_go, ^wg_done\n"
      << "    ^wg_go:\n"
      << "      %p_f = spirv.Bitcast %p_bits : i32 to f32\n"
      << "      %invp_z = spirv.IEqual %inv_p_bits, %c0 : i32\n"
      << "      %invp_raw = spirv.Bitcast %inv_p_bits : i32 to f32\n"
      << "      %invp_fb = spirv.FDiv %one_f, %p_f : f32\n"
      << "      %invp_f = spirv.Select %invp_z, %invp_fb, %invp_raw : i1, f32\n"
      << "      %m_rem = spirv.BitwiseAnd %M, %c3 : i32\n"
      << "      %m_al4 = spirv.IEqual %m_rem, %c0 : i32\n"
      << "      %m_v4 = spirv.ShiftRightLogical %M, %c2 : i32, i32\n"
      << "      %p_end = spirv.IAdd %p_tile, %c32 : i32\n"
      << "      %r_end = spirv.IAdd %r_tile, %c64 : i32\n"
      << "      %p_full = spirv.ULessThanEqual %p_end, %P : i32\n"
      << "      %r_full = spirv.ULessThanEqual %r_end, %R : i32\n"
      << "      %pr_full = spirv.LogicalAnd %p_full, %r_full : i1\n"
      << "      %pr_al4 = spirv.LogicalAnd %pr_full, %m_al4 : i1\n"
      << "      %b_p = spirv.IMul %wgz, %P : i32\n"
      << "      %b_r = spirv.IMul %wgz, %R : i32\n"
      << "      %b_p_tile = spirv.IAdd %b_p, %p_tile : i32\n"
      << "      %b_r_tile = spirv.IAdd %b_r, %r_tile : i32\n"
      // Thread coordinates: tx = tid & 15 (0..15), ty = tid >> 4 (0..7)
      << "      %tx = spirv.BitwiseAnd %tid, %c15 : i32\n"
      << "      %ty = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n";
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      out << "      spirv.Store \"Function\" %v_c" << i << j << ", %z_f : f32\n";
    }
  }
  out << "      %is_l2 = spirv.IEqual %dmode, %c0 : i32\n"
      << "      %is_l1 = spirv.IEqual %dmode, %c1 : i32\n"
      << "      %is_linf = spirv.IEqual %dmode, %c2 : i32\n"
      << "      %is_l0 = spirv.IEqual %dmode, %c3 : i32\n"
      // Pre-compute cooperative load indices (reused across all K-tiles: 3 VGPRs!)
      << "      %ra = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
      << "      %k4_q = spirv.BitwiseAnd %tid, %c3 : i32\n"
      << "      %ra_lds0 = spirv.IMul %ra, %c5 : i32\n"
      << "      %ra_lds = spirv.IAdd %ra_lds0, %k4_q : i32\n"
      << "      %rb1_lds = spirv.IAdd %ra_lds, %c160 : i32\n"
      << "      %a_base = spirv.IMul %ty, %c5 : i32\n"
      << "      %b_base = spirv.IMul %tx, %c5 : i32\n"
      << "      spirv.Store \"Function\" %v_kb, %c0 : i32\n"
      // Main K-tile loop: kb = 0, 16, 32, ... < M
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^kb_h\n"
      << "      ^kb_h:\n"
      << "        %kb = spirv.Load \"Function\" %v_kb : i32\n"
      << "        %kb_lt = spirv.ULessThan %kb, %M : i32\n"
      << "        spirv.BranchConditional %kb_lt, ^kb_b, ^kb_e\n"
      << "      ^kb_b:\n"
      << "        %kb_end = spirv.IAdd %kb, %c16 : i32\n"
      << "        %kb_full = spirv.ULessThanEqual %kb_end, %M : i32\n"
      << "        %fast_ld = spirv.LogicalAnd %pr_al4, %kb_full : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fast_ld, ^ld_fast, ^ld_guard\n"
      // =====================================================================
      // FAST PATH (100% of interior tiles when M % 4 == 0):
      //   0 bounds checks, 3-in-flight VMEM clause (A + B0 + B1 back-to-back!),
      //   hoisted dt (f32 / bf16 / f16), 3x ds_store_b128!
      // =====================================================================
      << "        ^ld_fast:\n"
      << "          %kb_v4 = spirv.ShiftRightLogical %kb, %c2 : i32, i32\n"
      << "          %kv_col = spirv.IAdd %kb_v4, %k4_q : i32\n"
      << "          %fa_r = spirv.IAdd %b_p_tile, %ra : i32\n"
      << "          %fa_m = spirv.IMul %fa_r, %m_v4 : i32\n"
      << "          %fa_q = spirv.IAdd %fa_m, %kv_col : i32\n"
      << "          %fb0_r = spirv.IAdd %b_r_tile, %ra : i32\n"
      << "          %fb0_m = spirv.IMul %fb0_r, %m_v4 : i32\n"
      << "          %fb0_q = spirv.IAdd %fb0_m, %kv_col : i32\n"
      << "          %fb1_off = spirv.ShiftLeftLogical %m_v4, %c5 : i32, i32\n"
      << "          %fb1_q = spirv.IAdd %fb0_q, %fb1_off : i32\n"
      << "          %fla_lp = spirv.AccessChain %shA[%ra_lds] : " << wgA << ", i32 -> " << pWgV4
      << "\n"
      << "          %flb0_lp = spirv.AccessChain %shB[%ra_lds] : " << wgB << ", i32 -> " << pWgV4
      << "\n"
      << "          %flb1_lp = spirv.AccessChain %shB[%rb1_lds] : " << wgB << ", i32 -> " << pWgV4
      << "\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^lf_f32, ^lf_16\n"
      << "          ^lf_f32:\n"
      << "            %lff_pa = spirv.AccessChain %b1_v4f[%c0, %fa_q] : " << b210::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %lff_pb0 = spirv.AccessChain %b2_v4f[%c0, %fb0_q] : " << b210::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %lff_pb1 = spirv.AccessChain %b2_v4f[%c0, %fb1_q] : " << b210::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %lff_va = spirv.Load \"StorageBuffer\" %lff_pa : vector<4xf32>\n"
      << "            %lff_vb0 = spirv.Load \"StorageBuffer\" %lff_pb0 : vector<4xf32>\n"
      << "            %lff_vb1 = spirv.Load \"StorageBuffer\" %lff_pb1 : vector<4xf32>\n"
      << "            spirv.Store \"Workgroup\" %fla_lp, %lff_va : vector<4xf32>\n"
      << "            spirv.Store \"Workgroup\" %flb0_lp, %lff_vb0 : vector<4xf32>\n"
      << "            spirv.Store \"Workgroup\" %flb1_lp, %lff_vb1 : vector<4xf32>\n"
      << "            spirv.Branch ^lf_d\n"
      << "          ^lf_16:\n"
      << "            %lfh_pa = spirv.AccessChain %b1_v2i[%c0, %fa_q] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            %lfh_pb0 = spirv.AccessChain %b2_v2i[%c0, %fb0_q] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            %lfh_pb1 = spirv.AccessChain %b2_v2i[%c0, %fb1_q] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            %lfh_ra = spirv.Load \"StorageBuffer\" %lfh_pa : vector<2xi32>\n"
      << "            %lfh_rb0 = spirv.Load \"StorageBuffer\" %lfh_pb0 : vector<2xi32>\n"
      << "            %lfh_rb1 = spirv.Load \"StorageBuffer\" %lfh_pb1 : vector<2xi32>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^lf_bf, ^lf_f16\n";
  for (int hdt = 1; hdt <= 2; ++hdt) {
    const std::string ht = (hdt == 1) ? "lfb" : "lfh";
    out << "            ^" << (hdt == 1 ? "lf_bf" : "lf_f16") << ":\n";
    const char* const raw_v[3] = {"%lfh_ra", "%lfh_rb0", "%lfh_rb1"};
    const char* const lps[3] = {"%fla_lp", "%flb0_lp", "%flb1_lp"};
    for (int t = 0; t < 3; ++t) {
      const std::string ts = ht + std::to_string(t);
      b210::emit_unpack_v2i_4f_dt(out, ts, hdt, raw_v[t], "%" + ts + "_0", "%" + ts + "_1",
                                  "%" + ts + "_2", "%" + ts + "_3");
      out << "              %" << ts << "_v4 = spirv.CompositeConstruct %" << ts << "_0, %" << ts
          << "_1, %" << ts << "_2, %" << ts << "_3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "              spirv.Store \"Workgroup\" " << lps[t] << ", %" << ts
          << "_v4 : vector<4xf32>\n";
    }
    out << "              spirv.Branch ^lf_16d\n";
  }
  out << "            ^lf_16d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^lf_d\n"
      << "          ^lf_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ld_done\n"
      // =====================================================================
      // GUARDED BOUNDARY / UNALIGNED-M PATH (writes identical v4f LDS layout!)
      // =====================================================================
      << "        ^ld_guard:\n"
      << "          %k4_e = spirv.ShiftLeftLogical %k4_q, %c2 : i32, i32\n"
      << "          %k_v4 = spirv.IAdd %kb, %k4_e : i32\n"
      << "          %kv4_ok = spirv.ULessThan %k_v4, %M : i32\n"
      << "          %rb1 = spirv.IAdd %ra, %c32 : i32\n";
  auto emit_guarded_v4_load = [&](const std::string& pfx, const char* bf32, const char* bi16,
                                  const char* bv4f, const char* bv2i, const char* sh_var,
                                  const char* sh_ty, const std::string& row_var,
                                  const char* tile_base, const char* b_tile_base,
                                  const char* dim_lim, const std::string& lds_idx) {
    out << "          %rg_" << pfx << " = spirv.IAdd " << tile_base << ", " << row_var << " : i32\n"
        << "          %rok_" << pfx << " = spirv.ULessThan %rg_" << pfx << ", " << dim_lim
        << " : i32\n"
        << "          %ok_" << pfx << " = spirv.LogicalAnd %rok_" << pfx << ", %kv4_ok : i1\n"
        << "          spirv.Store \"Function\" %v_v4, %z_v4 : vector<4xf32>\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %ok_" << pfx << ", ^gg_" << pfx << ", ^gd_" << pfx
        << "\n"
        << "          ^gg_" << pfx << ":\n"
        << "            %br_" << pfx << " = spirv.IAdd " << b_tile_base << ", " << row_var
        << " : i32\n"
        << "            %rb_" << pfx << " = spirv.IMul %br_" << pfx << ", %M : i32\n"
        << "            %el_" << pfx << " = spirv.IAdd %rb_" << pfx << ", %k_v4 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %m_al4, ^ga_" << pfx << ", ^gs_" << pfx << "\n"
        << "            ^ga_" << pfx << ":\n"
        << "              %vq_" << pfx << " = spirv.ShiftRightLogical %el_" << pfx
        << ", %c2 : i32, i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^gaf_" << pfx << ", ^gah_" << pfx
        << "\n"
        << "              ^gaf_" << pfx << ":\n"
        << "                %gfp_" << pfx << " = spirv.AccessChain " << bv4f << "[%c0, %vq_" << pfx
        << "] : " << b210::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %gfv_" << pfx << " = spirv.Load \"StorageBuffer\" %gfp_" << pfx
        << " : vector<4xf32>\n"
        << "                spirv.Store \"Function\" %v_v4, %gfv_" << pfx << " : vector<4xf32>\n"
        << "                spirv.Branch ^gad_" << pfx << "\n"
        << "              ^gah_" << pfx << ":\n"
        << "                %ghp_" << pfx << " = spirv.AccessChain " << bv2i << "[%c0, %vq_" << pfx
        << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %ghv_" << pfx << " = spirv.Load \"StorageBuffer\" %ghp_" << pfx
        << " : vector<2xi32>\n";
    b210::emit_rt_unpack_v2i_4f(out, pfx + "_gu", "%ghv_" + pfx, "%gh0_" + pfx, "%gh1_" + pfx,
                                "%gh2_" + pfx, "%gh3_" + pfx);
    out << "                %gh4_" << pfx << " = spirv.CompositeConstruct %gh0_" << pfx << ", %gh1_"
        << pfx << ", %gh2_" << pfx << ", %gh3_" << pfx
        << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                spirv.Store \"Function\" %v_v4, %gh4_" << pfx << " : vector<4xf32>\n"
        << "                spirv.Branch ^gad_" << pfx << "\n"
        << "              ^gad_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^gasd_" << pfx << "\n"
        << "            ^gs_" << pfx << ":\n";
    for (int q = 0; q < 4; ++q) {
      const std::string qs = pfx + "_s" + std::to_string(q);
      out << "              spirv.Store \"Function\" %v_t" << q << ", %z_f : f32\n"
          << "              %kq_" << qs << " = spirv.IAdd %k_v4, %c" << q << " : i32\n"
          << "              %ko_" << qs << " = spirv.ULessThan %kq_" << qs << ", %M : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %ko_" << qs << ", ^qsg_" << qs << ", ^qsd_"
          << qs << "\n"
          << "              ^qsg_" << qs << ":\n"
          << "                %qi_" << qs << " = spirv.IAdd %el_" << pfx << ", %c" << q
          << " : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %dt_f32, ^qsf_" << qs << ", ^qsh_" << qs
          << "\n"
          << "                ^qsf_" << qs << ":\n";
      b210::emit_load_f32_dt(out, qs + "f", 0, bf32, bi16, "%qi_" + qs, "%qvf_" + qs);
      out << "                  spirv.Store \"Function\" %v_t" << q << ", %qvf_" << qs << " : f32\n"
          << "                  spirv.Branch ^qsfd_" << qs << "\n"
          << "                ^qsh_" << qs << ":\n";
      b210::emit_load_f32_dt(out, qs + "b", 1, bf32, bi16, "%qi_" + qs, "%qvb_" + qs);
      b210::emit_load_f32_dt(out, qs + "h", 2, bf32, bi16, "%qi_" + qs, "%qvh_" + qs);
      out << "                  %qv16_" << qs << " = spirv.Select %dt_bf, %qvb_" << qs << ", %qvh_"
          << qs << " : i1, f32\n"
          << "                  spirv.Store \"Function\" %v_t" << q << ", %qv16_" << qs << " : f32\n"
          << "                  spirv.Branch ^qsfd_" << qs << "\n"
          << "                ^qsfd_" << qs << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^qsd_" << qs << "\n"
          << "              ^qsd_" << qs << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              %gt0_" << pfx << " = spirv.Load \"Function\" %v_t0 : f32\n"
        << "              %gt1_" << pfx << " = spirv.Load \"Function\" %v_t1 : f32\n"
        << "              %gt2_" << pfx << " = spirv.Load \"Function\" %v_t2 : f32\n"
        << "              %gt3_" << pfx << " = spirv.Load \"Function\" %v_t3 : f32\n"
        << "              %gtv_" << pfx << " = spirv.CompositeConstruct %gt0_" << pfx << ", %gt1_"
        << pfx << ", %gt2_" << pfx << ", %gt3_" << pfx
        << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "              spirv.Store \"Function\" %v_v4, %gtv_" << pfx << " : vector<4xf32>\n"
        << "              spirv.Branch ^gasd_" << pfx << "\n"
        << "            ^gasd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gd_" << pfx << "\n"
        << "          ^gd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %gv_" << pfx << " = spirv.Load \"Function\" %v_v4 : vector<4xf32>\n"
        << "          %glp_" << pfx << " = spirv.AccessChain " << sh_var << "[" << lds_idx
        << "] : " << sh_ty << ", i32 -> " << pWgV4 << "\n"
        << "          spirv.Store \"Workgroup\" %glp_" << pfx << ", %gv_" << pfx
        << " : vector<4xf32>\n";
  };
  emit_guarded_v4_load("ga", "%b1_f32", "%b1_i16", "%b1_v4f", "%b1_v2i", "%shA", wgA, "%ra",
                       "%p_tile", "%b_p_tile", "%P", "%ra_lds");
  emit_guarded_v4_load("gb0", "%b2_f32", "%b2_i16", "%b2_v4f", "%b2_v2i", "%shB", wgB, "%ra",
                       "%r_tile", "%b_r_tile", "%R", "%ra_lds");
  emit_guarded_v4_load("gb1", "%b2_f32", "%b2_i16", "%b2_v4f", "%b2_v2i", "%shB", wgB, "%rb1",
                       "%r_tile", "%b_r_tile", "%R", "%rb1_lds");
  out << "          spirv.Branch ^ld_done\n"
      << "        ^ld_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // =====================================================================
      // 4x-VECTORIZED ds_load_b128 COMPUTE (k4 = 0..3 -> 32 ds_load_b128 vs 128!)
      // Peak VGPRs <= 44 -> guaranteed 16 SG/SIMD, 0 spills, VOPD dual-issue!
      // =====================================================================
      << "        spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_l2, ^comp_l2, ^comp_n2\n";
  const char* const a_offs[4] = {"%c0", "%c40", "%c80", "%c120"};
  const char* const b_offs[4] = {"%c0", "%c80", "%c160", "%c240"};
  auto emit_k4_compute_fast = [&](const std::string& cp, int ckind) {
    out << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^kh_" << cp << "\n"
        << "          ^kh_" << cp << ":\n"
        << "            %kk_" << cp << " = spirv.Load \"Function\" %v_k : i32\n"
        << "            %kc_" << cp << " = spirv.ULessThan %kk_" << cp << ", %c4 : i32\n"
        << "            spirv.BranchConditional %kc_" << cp << ", ^kb_" << cp << ", ^ke_" << cp
        << "\n"
        << "          ^kb_" << cp << ":\n"
        << "            %ak_" << cp << " = spirv.IAdd %a_base, %kk_" << cp << " : i32\n"
        << "            %bk_" << cp << " = spirv.IAdd %b_base, %kk_" << cp << " : i32\n";
    // Load 4 x vector<4xf32> from shB (4 ds_load_b128 -> 16 VGPRs, zero bank conflicts!)
    for (int j = 0; j < 4; ++j) {
      if (j == 0) {
        out << "            %bp_" << cp << "_0 = spirv.AccessChain %shB[%bk_" << cp << "] : " << wgB
            << ", i32 -> " << pWgV4 << "\n";
      } else {
        out << "            %bi_" << cp << "_" << j << " = spirv.IAdd %bk_" << cp << ", "
            << b_offs[j] << " : i32\n"
            << "            %bp_" << cp << "_" << j << " = spirv.AccessChain %shB[%bi_" << cp << "_"
            << j << "] : " << wgB << ", i32 -> " << pWgV4 << "\n";
      }
      out << "            %bv_" << cp << "_" << j << " = spirv.Load \"Workgroup\" %bp_" << cp << "_"
          << j << " : vector<4xf32>\n";
      for (int q = 0; q < 4; ++q) {
        out << "            %b_" << cp << "_" << j << "_" << q << " = spirv.CompositeExtract %bv_"
            << cp << "_" << j << "[" << q << " : i32] : vector<4xf32>\n";
      }
    }
    // Stream 1 x vector<4xf32> from shA per row i = 0..3 (only 4 VGPRs live!)
    for (int i = 0; i < 4; ++i) {
      if (i == 0) {
        out << "            %ap_" << cp << "_0 = spirv.AccessChain %shA[%ak_" << cp << "] : " << wgA
            << ", i32 -> " << pWgV4 << "\n";
      } else {
        out << "            %ai_" << cp << "_" << i << " = spirv.IAdd %ak_" << cp << ", "
            << a_offs[i] << " : i32\n"
            << "            %ap_" << cp << "_" << i << " = spirv.AccessChain %shA[%ai_" << cp << "_"
            << i << "] : " << wgA << ", i32 -> " << pWgV4 << "\n";
      }
      out << "            %av_" << cp << "_" << i << " = spirv.Load \"Workgroup\" %ap_" << cp << "_"
          << i << " : vector<4xf32>\n";
      for (int q = 0; q < 4; ++q) {
        out << "            %a_" << cp << "_" << i << "_" << q << " = spirv.CompositeExtract %av_"
            << cp << "_" << i << "[" << q << " : i32] : vector<4xf32>\n";
      }
      // Load 4 row accumulators into SSA registers once, accumulate all 4 k-lanes, store once!
      for (int j = 0; j < 4; ++j) {
        out << "            %c0_" << cp << "_" << i << j << " = spirv.Load \"Function\" %v_c" << i
            << j << " : f32\n";
      }
      for (int q = 0; q < 4; ++q) {
        const std::string aq = "%a_" + cp + "_" + std::to_string(i) + "_" + std::to_string(q);
        for (int j = 0; j < 4; ++j) {
          const std::string bq = "%b_" + cp + "_" + std::to_string(j) + "_" + std::to_string(q);
          const std::string tag =
              cp + "_" + std::to_string(i) + std::to_string(j) + "_" + std::to_string(q);
          out << "            %df_" << tag << " = spirv.FSub " << aq << ", " << bq << " : f32\n";
          if (ckind != 0) {
            out << "            %ad_" << tag << " = spirv.GL.FAbs %df_" << tag << " : f32\n";
          }
        }
        for (int j = 0; j < 4; ++j) {
          const std::string prev =
              "%c" + std::to_string(q) + "_" + cp + "_" + std::to_string(i) + std::to_string(j);
          const std::string next =
              "%c" + std::to_string(q + 1) + "_" + cp + "_" + std::to_string(i) + std::to_string(j);
          const std::string tag =
              cp + "_" + std::to_string(i) + std::to_string(j) + "_" + std::to_string(q);
          if (ckind == 0) {
            out << "            " << next << " = spirv.GL.Fma %df_" << tag << ", %df_" << tag
                << ", " << prev << " : f32\n";
          } else {
            out << "            " << next << " = spirv.FAdd " << prev << ", %ad_" << tag
                << " : f32\n";
          }
        }
      }
      for (int j = 0; j < 4; ++j) {
        out << "            spirv.Store \"Function\" %v_c" << i << j << ", %c4_" << cp << "_" << i
            << j << " : f32\n";
      }
    }
    out << "            %kn_" << cp << " = spirv.IAdd %kk_" << cp << ", %c1 : i32\n"
        << "            spirv.Store \"Function\" %v_k, %kn_" << cp << " : i32\n"
        << "            spirv.Branch ^kh_" << cp << "\n"
        << "          ^ke_" << cp << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };
  auto emit_select_row = [&](const std::string& pfx, const std::string& ii_var) {
    out << "              %ib0_" << pfx << " = spirv.BitwiseAnd " << ii_var << ", %c1 : i32\n"
        << "              %ib1_" << pfx << " = spirv.BitwiseAnd " << ii_var << ", %c2 : i32\n"
        << "              %is1_" << pfx << " = spirv.INotEqual %ib0_" << pfx << ", %c0 : i32\n"
        << "              %is2_" << pfx << " = spirv.INotEqual %ib1_" << pfx << ", %c0 : i32\n";
    for (int j = 0; j < 4; ++j) {
      out << "              %r0_" << pfx << "_" << j << " = spirv.Load \"Function\" %v_c0" << j
          << " : f32\n"
          << "              %r1_" << pfx << "_" << j << " = spirv.Load \"Function\" %v_c1" << j
          << " : f32\n"
          << "              %r2_" << pfx << "_" << j << " = spirv.Load \"Function\" %v_c2" << j
          << " : f32\n"
          << "              %r3_" << pfx << "_" << j << " = spirv.Load \"Function\" %v_c3" << j
          << " : f32\n"
          << "              %r01_" << pfx << "_" << j << " = spirv.Select %is1_" << pfx << ", %r1_"
          << pfx << "_" << j << ", %r0_" << pfx << "_" << j << " : i1, f32\n"
          << "              %r23_" << pfx << "_" << j << " = spirv.Select %is1_" << pfx << ", %r3_"
          << pfx << "_" << j << ", %r2_" << pfx << "_" << j << " : i1, f32\n"
          << "              %rs_" << pfx << "_" << j << " = spirv.Select %is2_" << pfx << ", %r23_"
          << pfx << "_" << j << ", %r01_" << pfx << "_" << j << " : i1, f32\n"
          << "              spirv.Store \"Function\" %v_t" << j << ", %rs_" << pfx << "_" << j
          << " : f32\n";
    }
  };
  out << "        ^comp_l2:\n";
  emit_k4_compute_fast("l2", 0);
  out << "          spirv.Branch ^comp_d\n"
      << "        ^comp_n2:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_l1, ^comp_l1, ^comp_o\n"
      << "          ^comp_l1:\n";
  emit_k4_compute_fast("l1", 1);
  out << "            spirv.Branch ^comp_n2d\n"
      // Compact cold-norm loop (Linf / L0 / Lp) reading v4f LDS!
      << "          ^comp_o:\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^kh_lp\n"
      << "            ^kh_lp:\n"
      << "              %kk_lp = spirv.Load \"Function\" %v_k : i32\n"
      << "              %kc_lp = spirv.ULessThan %kk_lp, %c4 : i32\n"
      << "              spirv.BranchConditional %kc_lp, ^kb_lp, ^ke_lp\n"
      << "            ^kb_lp:\n"
      << "              %ak_lp = spirv.IAdd %a_base, %kk_lp : i32\n"
      << "              %bk_lp = spirv.IAdd %b_base, %kk_lp : i32\n"
      << "              spirv.Store \"Function\" %v_ii, %c0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^lpi_h\n"
      << "              ^lpi_h:\n"
      << "                %lpi = spirv.Load \"Function\" %v_ii : i32\n"
      << "                %lpi_lt = spirv.ULessThan %lpi, %c4 : i32\n"
      << "                spirv.BranchConditional %lpi_lt, ^lpi_b, ^lpi_e\n"
      << "              ^lpi_b:\n"
      << "                %lpa_o = spirv.IMul %lpi, %c40 : i32\n"
      << "                %lpa_i = spirv.IAdd %ak_lp, %lpa_o : i32\n"
      << "                %lpa_p = spirv.AccessChain %shA[%lpa_i] : " << wgA << ", i32 -> "
      << pWgV4 << "\n"
      << "                %lp_av4 = spirv.Load \"Workgroup\" %lpa_p : vector<4xf32>\n"
      << "                %lp_a0 = spirv.CompositeExtract %lp_av4[0 : i32] : vector<4xf32>\n"
      << "                %lp_a1 = spirv.CompositeExtract %lp_av4[1 : i32] : vector<4xf32>\n"
      << "                %lp_a2 = spirv.CompositeExtract %lp_av4[2 : i32] : vector<4xf32>\n"
      << "                %lp_a3 = spirv.CompositeExtract %lp_av4[3 : i32] : vector<4xf32>\n";
  emit_select_row("lp", "%lpi");
  out << "                spirv.Store \"Function\" %v_jj, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^lpj_h\n"
      << "                ^lpj_h:\n"
      << "                  %lpj = spirv.Load \"Function\" %v_jj : i32\n"
      << "                  %lpj_lt = spirv.ULessThan %lpj, %c4 : i32\n"
      << "                  spirv.BranchConditional %lpj_lt, ^lpj_b, ^lpj_e\n"
      << "                ^lpj_b:\n"
      << "                  %lpb_o = spirv.IMul %lpj, %c80 : i32\n"
      << "                  %lpb_i = spirv.IAdd %bk_lp, %lpb_o : i32\n"
      << "                  %lpb_p = spirv.AccessChain %shB[%lpb_i] : " << wgB << ", i32 -> "
      << pWgV4 << "\n"
      << "                  %lp_bv4 = spirv.Load \"Workgroup\" %lpb_p : vector<4xf32>\n"
      << "                  %lp_b0 = spirv.CompositeExtract %lp_bv4[0 : i32] : vector<4xf32>\n"
      << "                  %lp_b1 = spirv.CompositeExtract %lp_bv4[1 : i32] : vector<4xf32>\n"
      << "                  %lp_b2 = spirv.CompositeExtract %lp_bv4[2 : i32] : vector<4xf32>\n"
      << "                  %lp_b3 = spirv.CompositeExtract %lp_bv4[3 : i32] : vector<4xf32>\n"
      << "                  %lt0 = spirv.Load \"Function\" %v_t0 : f32\n"
      << "                  %lt1 = spirv.Load \"Function\" %v_t1 : f32\n"
      << "                  %lt2 = spirv.Load \"Function\" %v_t2 : f32\n"
      << "                  %lt3 = spirv.Load \"Function\" %v_t3 : f32\n"
      << "                  %jb0_lp = spirv.BitwiseAnd %lpj, %c1 : i32\n"
      << "                  %jb1_lp = spirv.BitwiseAnd %lpj, %c2 : i32\n"
      << "                  %js1_lp = spirv.INotEqual %jb0_lp, %c0 : i32\n"
      << "                  %js2_lp = spirv.INotEqual %jb1_lp, %c0 : i32\n"
      << "                  %lt01 = spirv.Select %js1_lp, %lt1, %lt0 : i1, f32\n"
      << "                  %lt23 = spirv.Select %js1_lp, %lt3, %lt2 : i1, f32\n"
      << "                  %lp_oc0 = spirv.Select %js2_lp, %lt23, %lt01 : i1, f32\n"
      << "                  spirv.Store \"Function\" %v_nc, %lp_oc0 : f32\n"
      << "                  spirv.Store \"Function\" %v_q, %c0 : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^lpq_h\n"
      << "                  ^lpq_h:\n"
      << "                    %lpq = spirv.Load \"Function\" %v_q : i32\n"
      << "                    %lpq_lt = spirv.ULessThan %lpq, %c4 : i32\n"
      << "                    spirv.BranchConditional %lpq_lt, ^lpq_b, ^lpq_e\n"
      << "                  ^lpq_b:\n"
      << "                    %qb0 = spirv.BitwiseAnd %lpq, %c1 : i32\n"
      << "                    %qb1 = spirv.BitwiseAnd %lpq, %c2 : i32\n"
      << "                    %qs1 = spirv.INotEqual %qb0, %c0 : i32\n"
      << "                    %qs2 = spirv.INotEqual %qb1, %c0 : i32\n"
      << "                    %la01 = spirv.Select %qs1, %lp_a1, %lp_a0 : i1, f32\n"
      << "                    %la23 = spirv.Select %qs1, %lp_a3, %lp_a2 : i1, f32\n"
      << "                    %lp_av = spirv.Select %qs2, %la23, %la01 : i1, f32\n"
      << "                    %lb01 = spirv.Select %qs1, %lp_b1, %lp_b0 : i1, f32\n"
      << "                    %lb23 = spirv.Select %qs1, %lp_b3, %lp_b2 : i1, f32\n"
      << "                    %lp_bv = spirv.Select %qs2, %lb23, %lb01 : i1, f32\n"
      << "                    %lp_oc = spirv.Load \"Function\" %v_nc : f32\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %is_linf, ^co_inf, ^co_0p\n"
      << "                    ^co_inf:\n"
      << "                      %ci_df = spirv.FSub %lp_av, %lp_bv : f32\n"
      << "                      %ci_ad = spirv.GL.FAbs %ci_df : f32\n"
      << "                      %ci_dn = spirv.FUnordNotEqual %ci_ad, %ci_ad : f32\n"
      << "                      %ci_an = spirv.FUnordNotEqual %lp_oc, %lp_oc : f32\n"
      << "                      %ci_nn = spirv.LogicalOr %ci_dn, %ci_an : i1\n"
      << "                      %ci_gt = spirv.FOrdGreaterThan %ci_ad, %lp_oc : f32\n"
      << "                      %ci_mx = spirv.Select %ci_gt, %ci_ad, %lp_oc : i1, f32\n"
      << "                      %ci_nc = spirv.Select %ci_nn, %qnan_f, %ci_mx : i1, f32\n"
      << "                      spirv.Store \"Function\" %v_nc, %ci_nc : f32\n"
      << "                      spirv.Branch ^co_d\n"
      << "                    ^co_0p:\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %is_l0, ^co_l0, ^co_lp\n"
      << "                      ^co_l0:\n"
      << "                        %c0_nq = spirv.FUnordNotEqual %lp_av, %lp_bv : f32\n"
      << "                        %c0_in = spirv.Select %c0_nq, %one_f, %z_f : i1, f32\n"
      << "                        %c0_nc = spirv.FAdd %lp_oc, %c0_in : f32\n"
      << "                        spirv.Store \"Function\" %v_nc, %c0_nc : f32\n"
      << "                        spirv.Branch ^co_0pd\n"
      << "                      ^co_lp:\n"
      << "                        %lp_df = spirv.FSub %lp_av, %lp_bv : f32\n"
      << "                        %lp_ad = spirv.GL.FAbs %lp_df : f32\n"
      << "                        %lp_gp = spirv.FOrdGreaterThan %lp_ad, %z_f : f32\n"
      << "                        %lp_ds = spirv.Select %lp_gp, %lp_ad, %one_f : i1, f32\n"
      << "                        %lp_pw = spirv.GL.Pow %lp_ds, %p_f : f32\n"
      << "                        %lp_t0 = spirv.Select %lp_gp, %lp_pw, %z_f : i1, f32\n"
      << "                        %lp_dn = spirv.FUnordNotEqual %lp_ad, %lp_ad : f32\n"
      << "                        %lp_tm = spirv.Select %lp_dn, %lp_ad, %lp_t0 : i1, f32\n"
      << "                        %cp_nc = spirv.FAdd %lp_oc, %lp_tm : f32\n"
      << "                        spirv.Store \"Function\" %v_nc, %cp_nc : f32\n"
      << "                        spirv.Branch ^co_0pd\n"
      << "                      ^co_0pd:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^co_d\n"
      << "                    ^co_d:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    %lpqn = spirv.IAdd %lpq, %c1 : i32\n"
      << "                    spirv.Store \"Function\" %v_q, %lpqn : i32\n"
      << "                    spirv.Branch ^lpq_h\n"
      << "                  ^lpq_e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %lp_nc = spirv.Load \"Function\" %v_nc : f32\n";
  for (int j = 0; j < 4; ++j) {
    out << "                  %lj_eq" << j << " = spirv.IEqual %lpj, %c" << j << " : i32\n"
        << "                  %lt_n" << j << " = spirv.Select %lj_eq" << j << ", %lp_nc, %lt"
        << j << " : i1, f32\n"
        << "                  spirv.Store \"Function\" %v_t" << j << ", %lt_n" << j << " : f32\n";
  }
  out << "                  %lpjn = spirv.IAdd %lpj, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_jj, %lpjn : i32\n"
      << "                  spirv.Branch ^lpj_h\n"
      << "                ^lpj_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n";
  for (int j = 0; j < 4; ++j) {
    out << "                %lps_" << j << " = spirv.Load \"Function\" %v_t" << j << " : f32\n";
  }
  for (int i = 0; i < 4; ++i) {
    out << "                %li_eq" << i << " = spirv.IEqual %lpi, %c" << i << " : i32\n";
    for (int j = 0; j < 4; ++j) {
      out << "                %lpo_" << i << j << " = spirv.Load \"Function\" %v_c" << i << j
          << " : f32\n"
          << "                %lpn_" << i << j << " = spirv.Select %li_eq" << i << ", %lps_" << j
          << ", %lpo_" << i << j << " : i1, f32\n"
          << "                spirv.Store \"Function\" %v_c" << i << j << ", %lpn_" << i << j
          << " : f32\n";
    }
  }
  out << "                %lpin = spirv.IAdd %lpi, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_ii, %lpin : i32\n"
      << "                spirv.Branch ^lpi_h\n"
      << "              ^lpi_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %kn_lp = spirv.IAdd %kk_lp, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %kn_lp : i32\n"
      << "              spirv.Branch ^kh_lp\n"
      << "            ^ke_lp:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^comp_n2d\n"
      << "          ^comp_n2d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^comp_d\n"
      << "        ^comp_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        %kbn = spirv.IAdd %kb, %c16 : i32\n"
      << "        spirv.Store \"Function\" %v_kb, %kbn : i32\n"
      << "        spirv.Branch ^kb_h\n"
      << "      ^kb_e:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // =====================================================================
      // EPILOGUE: Fast unrolled 4x4 interior cdist (!is_pdist && !is_lp && pr_full)
      //   + compact general loop for boundary / pdist / Lp!
      // =====================================================================
      << "      %is_lp = spirv.IEqual %dmode, %c4 : i32\n"
      << "      %not_pd = spirv.LogicalNot %is_pdist : i1\n"
      << "      %not_lp = spirv.LogicalNot %is_lp : i1\n"
      << "      %cd_nl = spirv.LogicalAnd %not_pd, %not_lp : i1\n"
      << "      %fast_ep = spirv.LogicalAnd %cd_nl, %pr_full : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fast_ep, ^ep_fast, ^ep_gen\n"
      << "      ^ep_fast:\n"
      << "        %ef_r0 = spirv.IAdd %b_p_tile, %ty : i32\n"
      << "        %ef_b0 = spirv.IMul %ef_r0, %R : i32\n"
      << "        %ef_c0 = spirv.IAdd %r_tile, %tx : i32\n"
      << "        %ef_o0 = spirv.IAdd %ef_b0, %ef_c0 : i32\n"
      << "        %ef_r8 = spirv.ShiftLeftLogical %R, %c3 : i32, i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^eff_32, ^eff_16\n"
      << "        ^eff_32:\n";
  for (int i = 0; i < 4; ++i) {
    const std::string ri = (i == 0) ? "%ef_o0" : ("%ef3_r" + std::to_string(i));
    if (i > 0) {
      const std::string prev_r = (i == 1) ? "%ef_o0" : ("%ef3_r" + std::to_string(i - 1));
      out << "          " << ri << " = spirv.IAdd " << prev_r << ", %ef_r8 : i32\n";
    }
    for (int j = 0; j < 4; ++j) {
      const std::string ij = std::to_string(i) + std::to_string(j);
      out << "          %ef3_raw" << ij << " = spirv.Load \"Function\" %v_c" << ij << " : f32\n"
          << "          %ef3_sq" << ij << " = spirv.GL.Sqrt %ef3_raw" << ij << " : f32\n"
          << "          %ef3_v" << ij << " = spirv.Select %is_l2, %ef3_sq" << ij << ", %ef3_raw"
          << ij << " : i1, f32\n";
      const std::string idx = (j == 0) ? ri : ("%ef3_i" + ij);
      if (j > 0) {
        const std::string prev_i =
            (j == 1) ? ri : ("%ef3_i" + std::to_string(i) + std::to_string(j - 1));
        out << "          " << idx << " = spirv.IAdd " << prev_i << ", %c16 : i32\n";
      }
      out << "          %ef3_p" << ij << " = spirv.AccessChain %b0_f32[%c0, " << idx
          << "] : " << b210::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "          spirv.Store \"StorageBuffer\" %ef3_p" << ij << ", %ef3_v" << ij
          << " : f32\n";
    }
  }
  out << "          spirv.Branch ^eff_d\n"
      << "        ^eff_16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^eff_bf, ^eff_f16\n";
  for (int hdt = 1; hdt <= 2; ++hdt) {
    const std::string ht = (hdt == 1) ? "efb" : "efh";
    out << "          ^" << (hdt == 1 ? "eff_bf" : "eff_f16") << ":\n";
    for (int i = 0; i < 4; ++i) {
      const std::string ri = (i == 0) ? "%ef_o0" : ("%" + ht + "_r" + std::to_string(i));
      if (i > 0) {
        const std::string prev_r =
            (i == 1) ? "%ef_o0" : ("%" + ht + "_r" + std::to_string(i - 1));
        out << "            " << ri << " = spirv.IAdd " << prev_r << ", %ef_r8 : i32\n";
      }
      for (int j = 0; j < 4; ++j) {
        const std::string ij = std::to_string(i) + std::to_string(j);
        out << "            %" << ht << "_raw" << ij << " = spirv.Load \"Function\" %v_c" << ij
            << " : f32\n"
            << "            %" << ht << "_sq" << ij << " = spirv.GL.Sqrt %" << ht << "_raw" << ij
            << " : f32\n"
            << "            %" << ht << "_v" << ij << " = spirv.Select %is_l2, %" << ht << "_sq"
            << ij << ", %" << ht << "_raw" << ij << " : i1, f32\n";
        b210::emit_f32_to_i16_dt(out, ht + ij, hdt, "%" + ht + "_v" + ij, "%" + ht + "_h" + ij);
        const std::string idx = (j == 0) ? ri : ("%" + ht + "_i" + ij);
        if (j > 0) {
          const std::string prev_i =
              (j == 1) ? ri : ("%" + ht + "_i" + std::to_string(i) + std::to_string(j - 1));
          out << "            " << idx << " = spirv.IAdd " << prev_i << ", %c16 : i32\n";
        }
        out << "            %" << ht << "_p" << ij << " = spirv.AccessChain %b0_i16[%c0, " << idx
            << "] : " << b210::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %" << ht << "_p" << ij << ", %" << ht
            << "_h" << ij << " : i16\n";
      }
    }
    out << "            spirv.Branch ^eff_16d\n";
  }
  out << "          ^eff_16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^eff_d\n"
      << "        ^eff_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ep_done\n"
      << "      ^ep_gen:\n"
      << "        spirv.Store \"Function\" %v_ii, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^epi_h\n"
      << "        ^epi_h:\n"
      << "          %epi = spirv.Load \"Function\" %v_ii : i32\n"
      << "          %epi_lt = spirv.ULessThan %epi, %c4 : i32\n"
      << "          spirv.BranchConditional %epi_lt, ^epi_b, ^epi_e\n"
      << "        ^epi_b:\n"
      << "          %ep_ar0 = spirv.ShiftLeftLogical %epi, %c3 : i32, i32\n"
      << "          %ep_ar = spirv.IAdd %ty, %ep_ar0 : i32\n"
      << "          %ep_pi = spirv.IAdd %p_tile, %ep_ar : i32\n"
      << "          %ep_pi_ok = spirv.ULessThan %ep_pi, %P : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ep_pi_ok, ^epi_g, ^epi_d\n"
      << "          ^epi_g:\n";
  emit_select_row("ep", "%epi");
  out << "            %ep_cdr = spirv.IAdd %b_p, %ep_pi : i32\n"
      << "            %ep_cdrb = spirv.IMul %ep_cdr, %R : i32\n"
      << "            %ep_odd = spirv.BitwiseAnd %ep_pi, %c1 : i32\n"
      << "            %ep_isodd = spirv.INotEqual %ep_odd, %c0 : i32\n"
      << "            %ep_pp1 = spirv.IAdd %ep_pi, %c1 : i32\n"
      << "            %ep_h0 = spirv.ShiftRightLogical %ep_pi, %c1 : i32, i32\n"
      << "            %ep_h1 = spirv.ShiftRightLogical %ep_pp1, %c1 : i32, i32\n"
      << "            %ep_ma = spirv.Select %ep_isodd, %ep_pi, %ep_h0 : i1, i32\n"
      << "            %ep_mb = spirv.Select %ep_isodd, %ep_h1, %ep_pp1 : i1, i32\n"
      << "            %ep_tri = spirv.IMul %ep_ma, %ep_mb : i32\n"
      << "            %ep_ip = spirv.IMul %ep_pi, %P : i32\n"
      << "            %ep_st = spirv.ISub %ep_ip, %ep_tri : i32\n"
      << "            %ep_pdb = spirv.ISub %ep_st, %ep_pp1 : i32\n"
      << "            %ert0 = spirv.Load \"Function\" %v_t0 : f32\n"
      << "            %ert1 = spirv.Load \"Function\" %v_t1 : f32\n"
      << "            %ert2 = spirv.Load \"Function\" %v_t2 : f32\n"
      << "            %ert3 = spirv.Load \"Function\" %v_t3 : f32\n"
      << "            spirv.Store \"Function\" %v_jj, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^epj_h\n"
      << "            ^epj_h:\n"
      << "              %epj = spirv.Load \"Function\" %v_jj : i32\n"
      << "              %epj_lt = spirv.ULessThan %epj, %c4 : i32\n"
      << "              spirv.BranchConditional %epj_lt, ^epj_b, ^epj_e\n"
      << "            ^epj_b:\n"
      << "              %ep_bc0 = spirv.ShiftLeftLogical %epj, %c4 : i32, i32\n"
      << "              %ep_bc = spirv.IAdd %tx, %ep_bc0 : i32\n"
      << "              %ep_rj = spirv.IAdd %r_tile, %ep_bc : i32\n"
      << "              %ep_rj_ok = spirv.ULessThan %ep_rj, %R : i32\n"
      << "              %ep_pd_lt = spirv.ULessThan %ep_pi, %ep_rj : i32\n"
      << "              %ep_pd_ok = spirv.LogicalAnd %ep_rj_ok, %ep_pd_lt : i1\n"
      << "              %ep_wr_ok = spirv.Select %is_pdist, %ep_pd_ok, %ep_rj_ok : i1, i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ep_wr_ok, ^epj_g, ^epj_d\n"
      << "              ^epj_g:\n"
      << "                %ejb0 = spirv.BitwiseAnd %epj, %c1 : i32\n"
      << "                %ejb1 = spirv.BitwiseAnd %epj, %c2 : i32\n"
      << "                %ejs1 = spirv.INotEqual %ejb0, %c0 : i32\n"
      << "                %ejs2 = spirv.INotEqual %ejb1, %c0 : i32\n"
      << "                %er01 = spirv.Select %ejs1, %ert1, %ert0 : i1, f32\n"
      << "                %er23 = spirv.Select %ejs1, %ert3, %ert2 : i1, f32\n"
      << "                %ep_raw = spirv.Select %ejs2, %er23, %er01 : i1, f32\n"
      << "                %ep_sq = spirv.GL.Sqrt %ep_raw : f32\n"
      << "                %ep_v0 = spirv.Select %is_l2, %ep_sq, %ep_raw : i1, f32\n"
      << "                spirv.Store \"Function\" %v_t0, %ep_v0 : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %is_lp, ^eplp, ^eplpd\n"
      << "                ^eplp:\n"
      << "                  %ep_pg = spirv.FOrdGreaterThan %ep_raw, %z_f : f32\n"
      << "                  %ep_ps = spirv.Select %ep_pg, %ep_raw, %one_f : i1, f32\n"
      << "                  %ep_pp = spirv.GL.Pow %ep_ps, %invp_f : f32\n"
      << "                  %ep_p1 = spirv.Select %ep_pg, %ep_pp, %z_f : i1, f32\n"
      << "                  %ep_pn = spirv.FUnordNotEqual %ep_raw, %ep_raw : f32\n"
      << "                  %ep_pf = spirv.Select %ep_pn, %ep_raw, %ep_p1 : i1, f32\n"
      << "                  spirv.Store \"Function\" %v_t0, %ep_pf : f32\n"
      << "                  spirv.Branch ^eplpd\n"
      << "                ^eplpd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %ep_fv = spirv.Load \"Function\" %v_t0 : f32\n"
      << "                %ep_cdoi = spirv.IAdd %ep_cdrb, %ep_rj : i32\n"
      << "                %ep_pdoi = spirv.IAdd %ep_pdb, %ep_rj : i32\n"
      << "                %ep_oi = spirv.Select %is_pdist, %ep_pdoi, %ep_cdoi : i1, i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_f32, ^eps32, ^eps16\n"
      << "                ^eps32:\n"
      << "                  %ep_op32 = spirv.AccessChain %b0_f32[%c0, %ep_oi] : " << b210::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %ep_op32, %ep_fv : f32\n"
      << "                  spirv.Branch ^epsd\n"
      << "                ^eps16:\n";
  b210::emit_f32_to_i16_dt(out, "epb", 1, "%ep_fv", "%eb16");
  b210::emit_f32_to_i16_dt(out, "eph", 2, "%ep_fv", "%eh16");
  out << "                  %ep_e16 = spirv.Select %dt_bf, %eb16, %eh16 : i1, i16\n"
      << "                  %ep_op16 = spirv.AccessChain %b0_i16[%c0, %ep_oi] : " << b210::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %ep_op16, %ep_e16 : i16\n"
      << "                  spirv.Branch ^epsd\n"
      << "                ^epsd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^epj_d\n"
      << "              ^epj_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %epjn = spirv.IAdd %epj, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_jj, %epjn : i32\n"
      << "              spirv.Branch ^epj_h\n"
      << "            ^epj_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^epi_d\n"
      << "          ^epi_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %epin = spirv.IAdd %epi, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_ii, %epin : i32\n"
      << "          spirv.Branch ^epi_h\n"
      << "        ^epi_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ep_done\n"
      << "      ^ep_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^wg_done\n"
      << "    ^wg_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shA, @shB, "
      << "@arg0_f32, @arg1_f32, @arg1_v4f, @arg1_v2i, @arg2_f32, @arg2_v4f, @arg2_v2i";
  for (std::size_t i = 0U; i < 9U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #2 (179): `metaflux_general_nonzero_lds`
//   8 params = 4 SSBO + 4 PushConstant (16 B), 32 B double-banked LDS,
//   Wave32+Wave64 portable, 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64!
// =============================================================================
std::string build_b210_nonzero_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int16, Int8, StorageBuffer16BitAccess, StorageBuffer8BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, SPV_KHR_8bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shWave : " << b210::kWg8 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_i8 bind(0, 2) {non_writable} : " << b210::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b210::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b210::kSbI32Arr << "\n";
  for (std::size_t i = 4U; i < 8U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b210::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_ch = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_run = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bank = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wtmp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_it = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pos = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rem = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c4096 = spirv.Constant 4096 : i32\n"
      << "    %c0_i8 = spirv.Constant 0 : i8\n"
      << "    %c0_i16 = spirv.Constant 0 : i16\n"
      << "    %c_m8_0 = spirv.Constant 255 : i32\n"
      << "    %c_m8_1 = spirv.Constant 65280 : i32\n"
      << "    %c_m8_2 = spirv.Constant 16711680 : i32\n"
      << "    %c_m8_3 = spirv.Constant " << static_cast<std::int32_t>(0xFF000000U) << " : i32\n"
      << "    %c_m16_lo = spirv.Constant 65535 : i32\n"
      << "    %c_m16_hi = spirv.Constant " << static_cast<std::int32_t>(0xFFFF0000U) << " : i32\n"
      << "    %c_f16_lo = spirv.Constant 32767 : i32\n"
      << "    %c_f16_hi = spirv.Constant " << static_cast<std::int32_t>(0x7FFF0000U) << " : i32\n"
      << "    %c_f32_abs = spirv.Constant 2147483647 : i32\n"
      << "    %c_all1 = spirv.Constant -1 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %sh_wave = spirv.mlir.addressof @shWave : " << b210::kWg8 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b210::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b210::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b2_i8 = spirv.mlir.addressof @arg2_i8 : " << b210::kSbI8 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b210::kSbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2 : " << b210::kSbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b210::kSbV4I32 << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3 : " << b210::kSbI32Arr << "\n";
  b210::emit_sg_setup(out);
  const char* const s_names[4] = {"n_items", "flags", "base_lo", "base_hi"};
  for (std::size_t si = 0U; si < 4U; ++si) {
    const std::size_t ai = 4U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << b210::kSbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b210::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %mode = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "    %eb_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %eb = spirv.BitwiseAnd %eb_sh, %c7 : i32\n"
      << "    %fl_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %fl_b = spirv.BitwiseAnd %fl_sh, %c1 : i32\n"
      << "    %is_flt = spirv.INotEqual %fl_b, %c0 : i32\n"
      << "    %n64_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %n64_b = spirv.BitwiseAnd %n64_sh, %c1 : i32\n"
      << "    %nsel_i64 = spirv.INotEqual %n64_b, %c0 : i32\n"
      << "    %nd_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %ndim = spirv.BitwiseAnd %nd_sh, %c15 : i32\n"
      << "    %mask16_lo = spirv.Select %is_flt, %c_f16_lo, %c_m16_lo : i1, i32\n"
      << "    %mask16_hi = spirv.Select %is_flt, %c_f16_hi, %c_m16_hi : i1, i32\n"
      << "    %mask32 = spirv.Select %is_flt, %c_f32_abs, %c_all1 : i1, i32\n"
      << "    %eb0 = spirv.IEqual %eb, %c0 : i32\n"
      << "    %eb1 = spirv.IEqual %eb, %c1 : i32\n"
      << "    %eb2 = spirv.IEqual %eb, %c2 : i32\n"
      << "    %is_m4 = spirv.IEqual %mode, %c4 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_m4, ^mode4_nd, ^modes03\n"
      // =========================================================================
      // Mode 4: Parallel ND coordinate unravel (grid_x = ceil(nnz / 128))
      // =========================================================================
      << "    ^mode4_nd:\n"
      << "      %m4_wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "      %m4_gid = spirv.IAdd %m4_wb, %tid : i32\n"
      << "      %m4_ok = spirv.ULessThan %m4_gid, %n_items : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %m4_ok, ^m4_go, ^m4_dn\n"
      << "      ^m4_go:\n"
      << "        %m4_fp = spirv.AccessChain %b2_v2i[%c0, %m4_gid] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "        %m4_fv = spirv.Load \"StorageBuffer\" %m4_fp : vector<2xi32>\n"
      << "        %m4_fl = spirv.CompositeExtract %m4_fv[0 : i32] : vector<2xi32>\n"
      << "        %m4_ndm1 = spirv.ISub %ndim, %c1 : i32\n"
      << "        %m4_rowb = spirv.IMul %m4_gid, %ndim : i32\n"
      << "        spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_rem, %m4_fl : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^m4_lh\n"
      << "        ^m4_lh:\n"
      << "          %m4_k = spirv.Load \"Function\" %v_it : i32\n"
      << "          %m4_lt = spirv.ULessThan %m4_k, %ndim : i32\n"
      << "          spirv.BranchConditional %m4_lt, ^m4_lb, ^m4_le\n"
      << "        ^m4_lb:\n"
      << "          %m4_cv = spirv.Load \"Function\" %v_rem : i32\n"
      << "          %m4_d = spirv.ISub %m4_ndm1, %m4_k : i32\n"
      << "          %m4_dp = spirv.AccessChain %b3_i32[%c0, %m4_d] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %m4_dsz0 = spirv.Load \"StorageBuffer\" %m4_dp : i32\n"
      << "          %m4_dz = spirv.IEqual %m4_dsz0, %c0 : i32\n"
      << "          %m4_dsz = spirv.Select %m4_dz, %c1, %m4_dsz0 : i1, i32\n"
      << "          %m4_crd = spirv.UMod %m4_cv, %m4_dsz : i32\n"
      << "          %m4_nv = spirv.UDiv %m4_cv, %m4_dsz : i32\n"
      << "          %m4_oi = spirv.IAdd %m4_rowb, %m4_d : i32\n"
      << "          %m4_ov = spirv.CompositeConstruct %m4_crd, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "          %m4_op = spirv.AccessChain %b0_v2i[%c0, %m4_oi] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %m4_op, %m4_ov : vector<2xi32>\n"
      << "          spirv.Store \"Function\" %v_rem, %m4_nv : i32\n"
      << "          %m4_kn = spirv.IAdd %m4_k, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_it, %m4_kn : i32\n"
      << "          spirv.Branch ^m4_lh\n"
      << "        ^m4_le:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m4_dn\n"
      << "      ^m4_dn:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^modes03:\n"
      << "      %is_m1 = spirv.IEqual %mode, %c1 : i32\n"
      << "      %is_m2 = spirv.IEqual %mode, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_m1, ^mode1_cnt, ^modes023\n"
      // =========================================================================
      // Mode 1: Multi-WG 4096-elem Tile Count (16B v4i coalesced loads!)
      // =========================================================================
      << "      ^mode1_cnt:\n"
      << "        %m1_ts = spirv.ShiftLeftLogical %wid, %c12 : i32, i32\n"
      << "        %m1_te0 = spirv.IAdd %m1_ts, %c4096 : i32\n"
      << "        %m1_full = spirv.ULessThanEqual %m1_te0, %n_items : i32\n"
      << "        %m1_te = spirv.Select %m1_full, %m1_te0, %n_items : i1, i32\n"
      << "        spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m1_full, ^m1_fast, ^m1_tail\n"
      << "        ^m1_fast:\n"
      // Full 4096-elem tile: 16B v4i coalesced loads across all eb in {1,2,4,8}!
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb0, ^m1f_e1, ^m1f_e248\n"
      << "          ^m1f_e1:\n"
      // 4096 bytes = 256 x 16B = 2 iters x 128 threads
      << "            %m1f1_b = spirv.ShiftRightLogical %m1_ts, %c4 : i32, i32\n"
      << "            spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^m1f1_h\n"
      << "            ^m1f1_h:\n"
      << "              %m1f1_i = spirv.Load \"Function\" %v_it : i32\n"
      << "              %m1f1_c = spirv.ULessThan %m1f1_i, %c2 : i32\n"
      << "              spirv.BranchConditional %m1f1_c, ^m1f1_b2, ^m1f1_e\n"
      << "            ^m1f1_b2:\n"
      << "              %m1f1_s = spirv.ShiftLeftLogical %m1f1_i, %c7 : i32, i32\n"
      << "              %m1f1_o0 = spirv.IAdd %m1f1_b, %m1f1_s : i32\n"
      << "              %m1f1_o = spirv.IAdd %m1f1_o0, %tid : i32\n"
      << "              %m1f1_p = spirv.AccessChain %b2_v4i[%c0, %m1f1_o] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %m1f1_v = spirv.Load \"StorageBuffer\" %m1f1_p : vector<4xi32>\n"
      << "              %m1f1_a0 = spirv.Load \"Function\" %v_cnt : i32\n";
  std::string m1_cur = "%m1f1_a0";
  for (int w = 0; w < 4; ++w) {
    out << "              %m1w_" << w << " = spirv.CompositeExtract %m1f1_v[" << w
        << " : i32] : vector<4xi32>\n";
    for (int b = 0; b < 4; ++b) {
      const std::string wb = std::to_string(w) + std::to_string(b);
      out << "              %m1m_" << wb << " = spirv.BitwiseAnd %m1w_" << w << ", %c_m8_" << b
          << " : i32\n"
          << "              %m1n_" << wb << " = spirv.INotEqual %m1m_" << wb << ", %c0 : i32\n"
          << "              %m1d_" << wb << " = spirv.Select %m1n_" << wb << ", %c1, %c0 : i1, i32\n"
          << "              %m1a_" << wb << " = spirv.IAdd " << m1_cur << ", %m1d_" << wb
          << " : i32\n";
      m1_cur = "%m1a_" + wb;
    }
  }
  out << "              spirv.Store \"Function\" %v_cnt, " << m1_cur << " : i32\n"
      << "              %m1f1_in = spirv.IAdd %m1f1_i, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_it, %m1f1_in : i32\n"
      << "              spirv.Branch ^m1f1_h\n"
      << "            ^m1f1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m1f_dn\n"
      << "          ^m1f_e248:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb1, ^m1f_e2, ^m1f_e48\n"
      << "            ^m1f_e2:\n"
      // 4096 x 2B = 512 x 16B = 4 iters x 128 threads
      << "              %m1f2_b = spirv.ShiftRightLogical %m1_ts, %c3 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^m1f2_h\n"
      << "              ^m1f2_h:\n"
      << "                %m1f2_i = spirv.Load \"Function\" %v_it : i32\n"
      << "                %m1f2_c = spirv.ULessThan %m1f2_i, %c4 : i32\n"
      << "                spirv.BranchConditional %m1f2_c, ^m1f2_b2, ^m1f2_e\n"
      << "              ^m1f2_b2:\n"
      << "                %m1f2_s = spirv.ShiftLeftLogical %m1f2_i, %c7 : i32, i32\n"
      << "                %m1f2_o0 = spirv.IAdd %m1f2_b, %m1f2_s : i32\n"
      << "                %m1f2_o = spirv.IAdd %m1f2_o0, %tid : i32\n"
      << "                %m1f2_p = spirv.AccessChain %b2_v4i[%c0, %m1f2_o] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %m1f2_v = spirv.Load \"StorageBuffer\" %m1f2_p : vector<4xi32>\n"
      << "                %m1f2_a0 = spirv.Load \"Function\" %v_cnt : i32\n";
  std::string m2_cur = "%m1f2_a0";
  for (int w = 0; w < 4; ++w) {
    out << "                %m2w_" << w << " = spirv.CompositeExtract %m1f2_v[" << w
        << " : i32] : vector<4xi32>\n"
        << "                %m2l_" << w << " = spirv.BitwiseAnd %m2w_" << w
        << ", %mask16_lo : i32\n"
        << "                %m2h_" << w << " = spirv.BitwiseAnd %m2w_" << w
        << ", %mask16_hi : i32\n"
        << "                %m2nl_" << w << " = spirv.INotEqual %m2l_" << w << ", %c0 : i32\n"
        << "                %m2nh_" << w << " = spirv.INotEqual %m2h_" << w << ", %c0 : i32\n"
        << "                %m2dl_" << w << " = spirv.Select %m2nl_" << w
        << ", %c1, %c0 : i1, i32\n"
        << "                %m2dh_" << w << " = spirv.Select %m2nh_" << w
        << ", %c1, %c0 : i1, i32\n"
        << "                %m2s0_" << w << " = spirv.IAdd " << m2_cur << ", %m2dl_" << w
        << " : i32\n"
        << "                %m2s1_" << w << " = spirv.IAdd %m2s0_" << w << ", %m2dh_" << w
        << " : i32\n";
    m2_cur = "%m2s1_" + std::to_string(w);
  }
  out << "                spirv.Store \"Function\" %v_cnt, " << m2_cur << " : i32\n"
      << "                %m1f2_in = spirv.IAdd %m1f2_i, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_it, %m1f2_in : i32\n"
      << "                spirv.Branch ^m1f2_h\n"
      << "              ^m1f2_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m1f_e248d\n"
      << "            ^m1f_e48:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb2, ^m1f_e4, ^m1f_e8\n"
      << "              ^m1f_e4:\n"
      // 4096 x 4B = 1024 x 16B = 8 iters x 128 threads
      << "                %m1f4_b = spirv.ShiftRightLogical %m1_ts, %c2 : i32, i32\n"
      << "                spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^m1f4_h\n"
      << "                ^m1f4_h:\n"
      << "                  %m1f4_i = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %m1f4_c = spirv.ULessThan %m1f4_i, %c8 : i32\n"
      << "                  spirv.BranchConditional %m1f4_c, ^m1f4_b2, ^m1f4_e\n"
      << "                ^m1f4_b2:\n"
      << "                  %m1f4_s = spirv.ShiftLeftLogical %m1f4_i, %c7 : i32, i32\n"
      << "                  %m1f4_o0 = spirv.IAdd %m1f4_b, %m1f4_s : i32\n"
      << "                  %m1f4_o = spirv.IAdd %m1f4_o0, %tid : i32\n"
      << "                  %m1f4_p = spirv.AccessChain %b2_v4i[%c0, %m1f4_o] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %m1f4_v = spirv.Load \"StorageBuffer\" %m1f4_p : vector<4xi32>\n"
      << "                  %m1f4_a0 = spirv.Load \"Function\" %v_cnt : i32\n";
  std::string m4_cur = "%m1f4_a0";
  for (int w = 0; w < 4; ++w) {
    out << "                  %m4w_" << w << " = spirv.CompositeExtract %m1f4_v[" << w
        << " : i32] : vector<4xi32>\n"
        << "                  %m4m_" << w << " = spirv.BitwiseAnd %m4w_" << w << ", %mask32 : i32\n"
        << "                  %m4n_" << w << " = spirv.INotEqual %m4m_" << w << ", %c0 : i32\n"
        << "                  %m4d_" << w << " = spirv.Select %m4n_" << w << ", %c1, %c0 : i1, i32\n"
        << "                  %m4s_" << w << " = spirv.IAdd " << m4_cur << ", %m4d_" << w
        << " : i32\n";
    m4_cur = "%m4s_" + std::to_string(w);
  }
  out << "                  spirv.Store \"Function\" %v_cnt, " << m4_cur << " : i32\n"
      << "                  %m1f4_in = spirv.IAdd %m1f4_i, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %m1f4_in : i32\n"
      << "                  spirv.Branch ^m1f4_h\n"
      << "                ^m1f4_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m1f_e48d\n"
      << "              ^m1f_e8:\n"
      // 4096 x 8B = 2048 x 16B = 16 iters x 128 threads
      << "                %m1f8_b = spirv.ShiftRightLogical %m1_ts, %c1 : i32, i32\n"
      << "                spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^m1f8_h\n"
      << "                ^m1f8_h:\n"
      << "                  %m1f8_i = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %m1f8_c = spirv.ULessThan %m1f8_i, %c16 : i32\n"
      << "                  spirv.BranchConditional %m1f8_c, ^m1f8_b2, ^m1f8_e\n"
      << "                ^m1f8_b2:\n"
      << "                  %m1f8_s = spirv.ShiftLeftLogical %m1f8_i, %c7 : i32, i32\n"
      << "                  %m1f8_o0 = spirv.IAdd %m1f8_b, %m1f8_s : i32\n"
      << "                  %m1f8_o = spirv.IAdd %m1f8_o0, %tid : i32\n"
      << "                  %m1f8_p = spirv.AccessChain %b2_v4i[%c0, %m1f8_o] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %m1f8_v = spirv.Load \"StorageBuffer\" %m1f8_p : vector<4xi32>\n"
      << "                  %m8w0 = spirv.CompositeExtract %m1f8_v[0 : i32] : vector<4xi32>\n"
      << "                  %m8w1 = spirv.CompositeExtract %m1f8_v[1 : i32] : vector<4xi32>\n"
      << "                  %m8w2 = spirv.CompositeExtract %m1f8_v[2 : i32] : vector<4xi32>\n"
      << "                  %m8w3 = spirv.CompositeExtract %m1f8_v[3 : i32] : vector<4xi32>\n"
      << "                  %m8h0 = spirv.BitwiseAnd %m8w1, %mask32 : i32\n"
      << "                  %m8h1 = spirv.BitwiseAnd %m8w3, %mask32 : i32\n"
      << "                  %m8o0 = spirv.BitwiseOr %m8w0, %m8h0 : i32\n"
      << "                  %m8o1 = spirv.BitwiseOr %m8w2, %m8h1 : i32\n"
      << "                  %m8n0 = spirv.INotEqual %m8o0, %c0 : i32\n"
      << "                  %m8n1 = spirv.INotEqual %m8o1, %c0 : i32\n"
      << "                  %m8d0 = spirv.Select %m8n0, %c1, %c0 : i1, i32\n"
      << "                  %m8d1 = spirv.Select %m8n1, %c1, %c0 : i1, i32\n"
      << "                  %m8a0 = spirv.Load \"Function\" %v_cnt : i32\n"
      << "                  %m8a1 = spirv.IAdd %m8a0, %m8d0 : i32\n"
      << "                  %m8a2 = spirv.IAdd %m8a1, %m8d1 : i32\n"
      << "                  spirv.Store \"Function\" %v_cnt, %m8a2 : i32\n"
      << "                  %m1f8_in = spirv.IAdd %m1f8_i, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %m1f8_in : i32\n"
      << "                  spirv.Branch ^m1f8_h\n"
      << "                ^m1f8_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m1f_e48d\n"
      << "              ^m1f_e48d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m1f_e248d\n"
      << "            ^m1f_e248d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m1f_dn\n"
      << "          ^m1f_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m1_ldd\n"
      // Partial tail tile (< 4096 elems)
      << "        ^m1_tail:\n"
      << "          %m1t_i0 = spirv.IAdd %m1_ts, %tid : i32\n"
      << "          spirv.Store \"Function\" %v_it, %m1t_i0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^m1t_h\n"
      << "          ^m1t_h:\n"
      << "            %m1t_i = spirv.Load \"Function\" %v_it : i32\n"
      << "            %m1t_c = spirv.ULessThan %m1t_i, %m1_te : i32\n"
      << "            spirv.BranchConditional %m1t_c, ^m1t_b, ^m1t_e\n"
      << "          ^m1t_b:\n"
      << "            spirv.Store \"Function\" %v_p0, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb0, ^m1t_e1, ^m1t_e248\n"
      << "            ^m1t_e1:\n"
      << "              %m1t_p1 = spirv.AccessChain %b2_i8[%c0, %m1t_i] : " << b210::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              %m1t_v1 = spirv.Load \"StorageBuffer\" %m1t_p1 : i8\n"
      << "              %m1t_n1 = spirv.INotEqual %m1t_v1, %c0_i8 : i8\n"
      << "              %m1t_d1 = spirv.Select %m1t_n1, %c1, %c0 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_p0, %m1t_d1 : i32\n"
      << "              spirv.Branch ^m1t_dn\n"
      << "            ^m1t_e248:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb1, ^m1t_e2, ^m1t_e48\n"
      << "              ^m1t_e2:\n"
      << "                %m1t_p2 = spirv.AccessChain %b2_i16[%c0, %m1t_i] : " << b210::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %m1t_v2 = spirv.Load \"StorageBuffer\" %m1t_p2 : i16\n"
      << "                %m1t_u2 = spirv.UConvert %m1t_v2 : i16 to i32\n"
      << "                %m1t_m2 = spirv.BitwiseAnd %m1t_u2, %mask16_lo : i32\n"
      << "                %m1t_n2 = spirv.INotEqual %m1t_m2, %c0 : i32\n"
      << "                %m1t_d2 = spirv.Select %m1t_n2, %c1, %c0 : i1, i32\n"
      << "                spirv.Store \"Function\" %v_p0, %m1t_d2 : i32\n"
      << "                spirv.Branch ^m1t_e248d\n"
      << "              ^m1t_e48:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %eb2, ^m1t_e4, ^m1t_e8\n"
      << "                ^m1t_e4:\n"
      << "                  %m1t_p4 = spirv.AccessChain %b2_i32[%c0, %m1t_i] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %m1t_v4 = spirv.Load \"StorageBuffer\" %m1t_p4 : i32\n"
      << "                  %m1t_m4 = spirv.BitwiseAnd %m1t_v4, %mask32 : i32\n"
      << "                  %m1t_n4 = spirv.INotEqual %m1t_m4, %c0 : i32\n"
      << "                  %m1t_d4 = spirv.Select %m1t_n4, %c1, %c0 : i1, i32\n"
      << "                  spirv.Store \"Function\" %v_p0, %m1t_d4 : i32\n"
      << "                  spirv.Branch ^m1t_e48d\n"
      << "                ^m1t_e8:\n"
      << "                  %m1t_p8 = spirv.AccessChain %b2_v2i[%c0, %m1t_i] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %m1t_v8 = spirv.Load \"StorageBuffer\" %m1t_p8 : vector<2xi32>\n"
      << "                  %m1t_l8 = spirv.CompositeExtract %m1t_v8[0 : i32] : vector<2xi32>\n"
      << "                  %m1t_h8r = spirv.CompositeExtract %m1t_v8[1 : i32] : vector<2xi32>\n"
      << "                  %m1t_h8 = spirv.BitwiseAnd %m1t_h8r, %mask32 : i32\n"
      << "                  %m1t_o8 = spirv.BitwiseOr %m1t_l8, %m1t_h8 : i32\n"
      << "                  %m1t_n8 = spirv.INotEqual %m1t_o8, %c0 : i32\n"
      << "                  %m1t_d8 = spirv.Select %m1t_n8, %c1, %c0 : i1, i32\n"
      << "                  spirv.Store \"Function\" %v_p0, %m1t_d8 : i32\n"
      << "                  spirv.Branch ^m1t_e48d\n"
      << "                ^m1t_e48d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m1t_e248d\n"
      << "              ^m1t_e248d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^m1t_dn\n"
      << "            ^m1t_dn:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m1t_inc = spirv.Load \"Function\" %v_p0 : i32\n"
      << "            %m1t_ca = spirv.Load \"Function\" %v_cnt : i32\n"
      << "            %m1t_cb = spirv.IAdd %m1t_ca, %m1t_inc : i32\n"
      << "            spirv.Store \"Function\" %v_cnt, %m1t_cb : i32\n"
      << "            %m1t_in = spirv.IAdd %m1t_i, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_it, %m1t_in : i32\n"
      << "            spirv.Branch ^m1t_h\n"
      << "          ^m1t_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m1_ldd\n"
      << "        ^m1_ldd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %m1_lc = spirv.Load \"Function\" %v_cnt : i32\n";
  b210::emit_wave_reduce_i32(out, "m1r", "%m1_lc", "%m1_ws");
  b210::emit_wg_wave_prefix(out, "m1p", "%m1_ws", "%c0", "%m1_wgo", "%m1_tot");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tid_eq0, ^m1_wr, ^m1_wrd\n"
      << "        ^m1_wr:\n"
      << "          %m1_op = spirv.AccessChain %b0_i32[%c0, %wid] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %m1_op, %m1_tot : i32\n"
      << "          spirv.Branch ^m1_wrd\n"
      << "        ^m1_wrd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^modes03_d\n"
      << "      ^modes023:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_m2, ^mode2_pfx, ^modes03_cmp\n"
      // =========================================================================
      // Mode 2: Single-WG Tile Prefix Scan + Total num_selected Write
      // =========================================================================
      << "        ^mode2_pfx:\n"
      << "          spirv.Store \"Function\" %v_ch, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_run, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_bank, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^m2_lh\n"
      << "          ^m2_lh:\n"
      << "            %m2_ch = spirv.Load \"Function\" %v_ch : i32\n"
      << "            %m2_lt = spirv.ULessThan %m2_ch, %n_items : i32\n"
      << "            spirv.BranchConditional %m2_lt, ^m2_lb, ^m2_le\n"
      << "          ^m2_lb:\n"
      << "            %m2_idx = spirv.IAdd %m2_ch, %tid : i32\n"
      << "            %m2_inb = spirv.ULessThan %m2_idx, %n_items : i32\n"
      << "            spirv.Store \"Function\" %v_p0, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %m2_inb, ^m2_ldg, ^m2_ldd\n"
      << "            ^m2_ldg:\n"
      << "              %m2_ip = spirv.AccessChain %b2_i32[%c0, %m2_idx] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %m2_iv = spirv.Load \"StorageBuffer\" %m2_ip : i32\n"
      << "              spirv.Store \"Function\" %v_p0, %m2_iv : i32\n"
      << "              spirv.Branch ^m2_ldd\n"
      << "            ^m2_ldd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m2_val = spirv.Load \"Function\" %v_p0 : i32\n"
      << "            %m2_bk = spirv.Load \"Function\" %v_bank : i32\n";
  b210::emit_wave_scan_i32(out, "m2s", "%m2_val", "%m2_inc", "%m2_exc");
  b210::emit_wg_wave_prefix(out, "m2p", "%m2_inc", "%m2_bk", "%m2_wgo", "%m2_wgt");
  out << "            %m2_rb = spirv.Load \"Function\" %v_run : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %m2_inb, ^m2_stg, ^m2_std\n"
      << "            ^m2_stg:\n"
      << "              %m2_o0 = spirv.IAdd %m2_rb, %m2_wgo : i32\n"
      << "              %m2_o1 = spirv.IAdd %m2_o0, %m2_exc : i32\n"
      << "              %m2_op = spirv.AccessChain %b0_i32[%c0, %m2_idx] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %m2_op, %m2_o1 : i32\n"
      << "              spirv.Branch ^m2_std\n"
      << "            ^m2_std:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m2_rn = spirv.IAdd %m2_rb, %m2_wgt : i32\n"
      << "            spirv.Store \"Function\" %v_run, %m2_rn : i32\n"
      << "            %m2_nb = spirv.BitwiseXor %m2_bk, %c4 : i32\n"
      << "            spirv.Store \"Function\" %v_bank, %m2_nb : i32\n"
      << "            %m2_cn = spirv.IAdd %m2_ch, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_ch, %m2_cn : i32\n"
      << "            spirv.Branch ^m2_lh\n"
      << "          ^m2_le:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid_eq0, ^m2_wn, ^m2_wnd\n"
      << "          ^m2_wn:\n"
      << "            %m2_tot = spirv.Load \"Function\" %v_run : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %nsel_i64, ^m2_w64, ^m2_w32\n"
      << "            ^m2_w64:\n"
      << "              %m2_v2 = spirv.CompositeConstruct %m2_tot, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "              %m2_p64 = spirv.AccessChain %b1_v2i[%c0, %c0] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %m2_p64, %m2_v2 : vector<2xi32>\n"
      << "              spirv.Branch ^m2_wdd\n"
      << "            ^m2_w32:\n"
      << "              %m2_p32 = spirv.AccessChain %b1_i32[%c0, %c0] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %m2_p32, %m2_tot : i32\n"
      << "              spirv.Branch ^m2_wdd\n"
      << "            ^m2_wdd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m2_wnd\n"
      << "          ^m2_wnd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^modes023_d\n"
      // =========================================================================
      // Modes 0 (single-WG fused) & 3 (multi-WG parallel compact):
      //   512 elems/chunk (4 elems/thread), 1 barrier/chunk via double-banked 32 B LDS!
      // =========================================================================
      << "        ^modes03_cmp:\n"
      << "          %is_m0 = spirv.IEqual %mode, %c0 : i32\n"
      << "          %c3_ts = spirv.ShiftLeftLogical %wid, %c12 : i32, i32\n"
      << "          %c3_te0 = spirv.IAdd %c3_ts, %c4096 : i32\n"
      << "          %c3_le = spirv.ULessThanEqual %c3_te0, %n_items : i32\n"
      << "          %c3_te = spirv.Select %c3_le, %c3_te0, %n_items : i1, i32\n"
      << "          %r_start = spirv.Select %is_m0, %c0, %c3_ts : i1, i32\n"
      << "          %r_end = spirv.Select %is_m0, %n_items, %c3_te : i1, i32\n"
      << "          spirv.Store \"Function\" %v_run, %c0 : i32\n"
      << "          %c_rhas = spirv.ULessThan %r_start, %r_end : i32\n"
      << "          %c_nm0 = spirv.LogicalNot %is_m0 : i1\n"
      << "          %c_rload = spirv.LogicalAnd %c_nm0, %c_rhas : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %c_rload, ^c_rbl, ^c_rbd\n"
      << "          ^c_rbl:\n"
      << "            %c_rbp = spirv.AccessChain %b3_i32[%c0, %wid] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %c_rbv = spirv.Load \"StorageBuffer\" %c_rbp : i32\n"
      << "            spirv.Store \"Function\" %v_run, %c_rbv : i32\n"
      << "            spirv.Branch ^c_rbd\n"
      << "          ^c_rbd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %t4 = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n"
      << "          spirv.Store \"Function\" %v_ch, %r_start : i32\n"
      << "          spirv.Store \"Function\" %v_bank, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^cmp_lh\n"
      << "          ^cmp_lh:\n"
      << "            %c_ch = spirv.Load \"Function\" %v_ch : i32\n"
      << "            %c_lt = spirv.ULessThan %c_ch, %r_end : i32\n"
      << "            spirv.BranchConditional %c_lt, ^cmp_lb, ^cmp_le\n"
      << "          ^cmp_lb:\n"
      << "            %c_e0 = spirv.IAdd %c_ch, %t4 : i32\n"
      << "            %c_c512 = spirv.IAdd %c_ch, %c512 : i32\n"
      << "            %c_full = spirv.ULessThanEqual %c_c512, %r_end : i32\n"
      << "            spirv.Store \"Function\" %v_p0, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_p1, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_p2, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_p3, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %c_full, ^cf_v, ^cf_t\n"
      // Vectorized 4-elem/thread load (aligned multiple of 4!)
      << "            ^cf_v:\n"
      << "              %c_q4 = spirv.ShiftRightLogical %c_e0, %c2 : i32, i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb0, ^cf_e1, ^cf_e248\n"
      << "              ^cf_e1:\n"
      << "                %cf1_p = spirv.AccessChain %b2_i32[%c0, %c_q4] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %cf1_w = spirv.Load \"StorageBuffer\" %cf1_p : i32\n";
  for (int b = 0; b < 4; ++b) {
    out << "                %cf1_m" << b << " = spirv.BitwiseAnd %cf1_w, %c_m8_" << b << " : i32\n"
        << "                %cf1_n" << b << " = spirv.INotEqual %cf1_m" << b << ", %c0 : i32\n"
        << "                %cf1_d" << b << " = spirv.Select %cf1_n" << b << ", %c1, %c0 : i1, i32\n"
        << "                spirv.Store \"Function\" %v_p" << b << ", %cf1_d" << b << " : i32\n";
  }
  out << "                spirv.Branch ^cf_vd\n"
      << "              ^cf_e248:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %eb1, ^cf_e2, ^cf_e48\n"
      << "                ^cf_e2:\n"
      << "                  %cf2_p = spirv.AccessChain %b2_v2i[%c0, %c_q4] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %cf2_v = spirv.Load \"StorageBuffer\" %cf2_p : vector<2xi32>\n"
      << "                  %cf2_w0 = spirv.CompositeExtract %cf2_v[0 : i32] : vector<2xi32>\n"
      << "                  %cf2_w1 = spirv.CompositeExtract %cf2_v[1 : i32] : vector<2xi32>\n"
      << "                  %cf2_m0 = spirv.BitwiseAnd %cf2_w0, %mask16_lo : i32\n"
      << "                  %cf2_m1 = spirv.BitwiseAnd %cf2_w0, %mask16_hi : i32\n"
      << "                  %cf2_m2 = spirv.BitwiseAnd %cf2_w1, %mask16_lo : i32\n"
      << "                  %cf2_m3 = spirv.BitwiseAnd %cf2_w1, %mask16_hi : i32\n";
  for (int b = 0; b < 4; ++b) {
    out << "                  %cf2_n" << b << " = spirv.INotEqual %cf2_m" << b << ", %c0 : i32\n"
        << "                  %cf2_d" << b << " = spirv.Select %cf2_n" << b
        << ", %c1, %c0 : i1, i32\n"
        << "                  spirv.Store \"Function\" %v_p" << b << ", %cf2_d" << b << " : i32\n";
  }
  out << "                  spirv.Branch ^cf_e248d\n"
      << "                ^cf_e48:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %eb2, ^cf_e4, ^cf_e8\n"
      << "                  ^cf_e4:\n"
      << "                    %cf4_p = spirv.AccessChain %b2_v4i[%c0, %c_q4] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                    %cf4_v = spirv.Load \"StorageBuffer\" %cf4_p : vector<4xi32>\n";
  for (int b = 0; b < 4; ++b) {
    out << "                    %cf4_w" << b << " = spirv.CompositeExtract %cf4_v[" << b
        << " : i32] : vector<4xi32>\n"
        << "                    %cf4_m" << b << " = spirv.BitwiseAnd %cf4_w" << b
        << ", %mask32 : i32\n"
        << "                    %cf4_n" << b << " = spirv.INotEqual %cf4_m" << b << ", %c0 : i32\n"
        << "                    %cf4_d" << b << " = spirv.Select %cf4_n" << b
        << ", %c1, %c0 : i1, i32\n"
        << "                    spirv.Store \"Function\" %v_p" << b << ", %cf4_d" << b << " : i32\n";
  }
  out << "                    spirv.Branch ^cf_e48d\n"
      << "                  ^cf_e8:\n"
      << "                    %cf8_q0 = spirv.ShiftLeftLogical %c_q4, %c1 : i32, i32\n"
      << "                    %cf8_q1 = spirv.IAdd %cf8_q0, %c1 : i32\n"
      << "                    %cf8_pa = spirv.AccessChain %b2_v4i[%c0, %cf8_q0] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                    %cf8_pb = spirv.AccessChain %b2_v4i[%c0, %cf8_q1] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                    %cf8_va = spirv.Load \"StorageBuffer\" %cf8_pa : vector<4xi32>\n"
      << "                    %cf8_vb = spirv.Load \"StorageBuffer\" %cf8_pb : vector<4xi32>\n"
      << "                    %cf8_0l = spirv.CompositeExtract %cf8_va[0 : i32] : vector<4xi32>\n"
      << "                    %cf8_0h = spirv.CompositeExtract %cf8_va[1 : i32] : vector<4xi32>\n"
      << "                    %cf8_1l = spirv.CompositeExtract %cf8_va[2 : i32] : vector<4xi32>\n"
      << "                    %cf8_1h = spirv.CompositeExtract %cf8_va[3 : i32] : vector<4xi32>\n"
      << "                    %cf8_2l = spirv.CompositeExtract %cf8_vb[0 : i32] : vector<4xi32>\n"
      << "                    %cf8_2h = spirv.CompositeExtract %cf8_vb[1 : i32] : vector<4xi32>\n"
      << "                    %cf8_3l = spirv.CompositeExtract %cf8_vb[2 : i32] : vector<4xi32>\n"
      << "                    %cf8_3h = spirv.CompositeExtract %cf8_vb[3 : i32] : vector<4xi32>\n";
  for (int b = 0; b < 4; ++b) {
    out << "                    %cf8_m" << b << " = spirv.BitwiseAnd %cf8_" << b
        << "h, %mask32 : i32\n"
        << "                    %cf8_o" << b << " = spirv.BitwiseOr %cf8_" << b << "l, %cf8_m" << b
        << " : i32\n"
        << "                    %cf8_n" << b << " = spirv.INotEqual %cf8_o" << b << ", %c0 : i32\n"
        << "                    %cf8_d" << b << " = spirv.Select %cf8_n" << b
        << ", %c1, %c0 : i1, i32\n"
        << "                    spirv.Store \"Function\" %v_p" << b << ", %cf8_d" << b << " : i32\n";
  }
  out << "                    spirv.Branch ^cf_e48d\n"
      << "                  ^cf_e48d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^cf_e248d\n"
      << "                ^cf_e248d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^cf_vd\n"
      << "              ^cf_vd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^cf_dn\n"
      // Guarded scalar tail chunk (< 512 elems remaining)
      << "            ^cf_t:\n";
  for (int k = 0; k < 4; ++k) {
    out << "              %ct_i" << k << " = spirv.IAdd %c_e0, %c" << k << " : i32\n"
        << "              %ct_ok" << k << " = spirv.ULessThan %ct_i" << k << ", %r_end : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ct_ok" << k << ", ^ctg_" << k << ", ^ctd_" << k
        << "\n"
        << "              ^ctg_" << k << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %eb0, ^ct1_" << k << ", ^ct248_" << k << "\n"
        << "                ^ct1_" << k << ":\n"
        << "                  %ct1_p" << k << " = spirv.AccessChain %b2_i8[%c0, %ct_i" << k
        << "] : " << b210::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                  %ct1_v" << k << " = spirv.Load \"StorageBuffer\" %ct1_p" << k
        << " : i8\n"
        << "                  %ct1_n" << k << " = spirv.INotEqual %ct1_v" << k << ", %c0_i8 : i8\n"
        << "                  %ct1_d" << k << " = spirv.Select %ct1_n" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                  spirv.Store \"Function\" %v_p" << k << ", %ct1_d" << k << " : i32\n"
        << "                  spirv.Branch ^ctdd_" << k << "\n"
        << "                ^ct248_" << k << ":\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %eb1, ^ct2_" << k << ", ^ct48_" << k << "\n"
        << "                  ^ct2_" << k << ":\n"
        << "                    %ct2_p" << k << " = spirv.AccessChain %b2_i16[%c0, %ct_i" << k
        << "] : " << b210::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                    %ct2_v" << k << " = spirv.Load \"StorageBuffer\" %ct2_p" << k
        << " : i16\n"
        << "                    %ct2_u" << k << " = spirv.UConvert %ct2_v" << k << " : i16 to i32\n"
        << "                    %ct2_m" << k << " = spirv.BitwiseAnd %ct2_u" << k
        << ", %mask16_lo : i32\n"
        << "                    %ct2_n" << k << " = spirv.INotEqual %ct2_m" << k << ", %c0 : i32\n"
        << "                    %ct2_d" << k << " = spirv.Select %ct2_n" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                    spirv.Store \"Function\" %v_p" << k << ", %ct2_d" << k << " : i32\n"
        << "                    spirv.Branch ^ct248d_" << k << "\n"
        << "                  ^ct48_" << k << ":\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %eb2, ^ct4_" << k << ", ^ct8_" << k << "\n"
        << "                    ^ct4_" << k << ":\n"
        << "                      %ct4_p" << k << " = spirv.AccessChain %b2_i32[%c0, %ct_i" << k
        << "] : " << b210::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                      %ct4_v" << k << " = spirv.Load \"StorageBuffer\" %ct4_p" << k
        << " : i32\n"
        << "                      %ct4_m" << k << " = spirv.BitwiseAnd %ct4_v" << k
        << ", %mask32 : i32\n"
        << "                      %ct4_n" << k << " = spirv.INotEqual %ct4_m" << k << ", %c0 : i32\n"
        << "                      %ct4_d" << k << " = spirv.Select %ct4_n" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                      spirv.Store \"Function\" %v_p" << k << ", %ct4_d" << k << " : i32\n"
        << "                      spirv.Branch ^ct48d_" << k << "\n"
        << "                    ^ct8_" << k << ":\n"
        << "                      %ct8_p" << k << " = spirv.AccessChain %b2_v2i[%c0, %ct_i" << k
        << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                      %ct8_v" << k << " = spirv.Load \"StorageBuffer\" %ct8_p" << k
        << " : vector<2xi32>\n"
        << "                      %ct8_l" << k << " = spirv.CompositeExtract %ct8_v" << k
        << "[0 : i32] : vector<2xi32>\n"
        << "                      %ct8_hr" << k << " = spirv.CompositeExtract %ct8_v" << k
        << "[1 : i32] : vector<2xi32>\n"
        << "                      %ct8_h" << k << " = spirv.BitwiseAnd %ct8_hr" << k
        << ", %mask32 : i32\n"
        << "                      %ct8_o" << k << " = spirv.BitwiseOr %ct8_l" << k << ", %ct8_h"
        << k << " : i32\n"
        << "                      %ct8_n" << k << " = spirv.INotEqual %ct8_o" << k << ", %c0 : i32\n"
        << "                      %ct8_d" << k << " = spirv.Select %ct8_n" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                      spirv.Store \"Function\" %v_p" << k << ", %ct8_d" << k << " : i32\n"
        << "                      spirv.Branch ^ct48d_" << k << "\n"
        << "                    ^ct48d_" << k << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^ct248d_" << k << "\n"
        << "                  ^ct248d_" << k << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^ctdd_" << k << "\n"
        << "                ^ctdd_" << k << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ctd_" << k << "\n"
        << "              ^ctd_" << k << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  }
  out << "              spirv.Branch ^cf_dn\n"
      << "            ^cf_dn:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %cp0 = spirv.Load \"Function\" %v_p0 : i32\n"
      << "            %cp1 = spirv.Load \"Function\" %v_p1 : i32\n"
      << "            %cp2 = spirv.Load \"Function\" %v_p2 : i32\n"
      << "            %cp3 = spirv.Load \"Function\" %v_p3 : i32\n"
      << "            %cs01 = spirv.IAdd %cp0, %cp1 : i32\n"
      << "            %cs23 = spirv.IAdd %cp2, %cp3 : i32\n"
      << "            %clcnt = spirv.IAdd %cs01, %cs23 : i32\n"
      << "            %cbk = spirv.Load \"Function\" %v_bank : i32\n";
  b210::emit_wave_scan_i32(out, "cmps", "%clcnt", "%c_inc", "%c_exc");
  b210::emit_wg_wave_prefix(out, "cmpp", "%c_inc", "%cbk", "%c_wgo", "%c_wgt");
  out << "            %c_rb = spirv.Load \"Function\" %v_run : i32\n"
      << "            %c_any = spirv.INotEqual %clcnt, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %c_any, ^c_wgo_do, ^c_wgo_dn\n"
      << "            ^c_wgo_do:\n"
      << "              %c_p0 = spirv.IAdd %c_rb, %c_wgo : i32\n"
      << "              %c_p1 = spirv.IAdd %c_p0, %c_exc : i32\n"
      << "              spirv.Store \"Function\" %v_pos, %c_p1 : i32\n";
  for (int k = 0; k < 4; ++k) {
    out << "              %cw_ok" << k << " = spirv.INotEqual %cp" << k << ", %c0 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %cw_ok" << k << ", ^cwg_" << k << ", ^cwd_" << k
        << "\n"
        << "              ^cwg_" << k << ":\n"
        << "                %cwp_" << k << " = spirv.Load \"Function\" %v_pos : i32\n"
        << "                %cwe_" << k << " = spirv.IAdd %c_e0, %c" << k << " : i32\n"
        << "                %cwlo_" << k << " = spirv.IAdd %base_lo, %cwe_" << k << " : i32\n"
        << "                %cwcy_" << k << " = spirv.ULessThan %cwlo_" << k
        << ", %base_lo : i32\n"
        << "                %cwci_" << k << " = spirv.Select %cwcy_" << k << ", %c1, %c0 : i1, i32\n"
        << "                %cwhi_" << k << " = spirv.IAdd %base_hi, %cwci_" << k << " : i32\n"
        << "                %cwv2_" << k << " = spirv.CompositeConstruct %cwlo_" << k << ", %cwhi_"
        << k << " : (i32, i32) -> vector<2xi32>\n"
        << "                %cwop_" << k << " = spirv.AccessChain %b0_v2i[%c0, %cwp_" << k
        << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %cwop_" << k << ", %cwv2_" << k
        << " : vector<2xi32>\n"
        << "                %cwpn_" << k << " = spirv.IAdd %cwp_" << k << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_pos, %cwpn_" << k << " : i32\n"
        << "                spirv.Branch ^cwd_" << k << "\n"
        << "              ^cwd_" << k << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  }
  out << "              spirv.Branch ^c_wgo_dn\n"
      << "            ^c_wgo_dn:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %c_rn = spirv.IAdd %c_rb, %c_wgt : i32\n"
      << "            spirv.Store \"Function\" %v_run, %c_rn : i32\n"
      << "            %c_nb = spirv.BitwiseXor %cbk, %c4 : i32\n"
      << "            spirv.Store \"Function\" %v_bank, %c_nb : i32\n"
      << "            %c_cn = spirv.IAdd %c_ch, %c512 : i32\n"
      << "            spirv.Store \"Function\" %v_ch, %c_cn : i32\n"
      << "            spirv.Branch ^cmp_lh\n"
      << "          ^cmp_le:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Mode 0 writes total count to arg1
      << "          %m0_wt = spirv.LogicalAnd %is_m0, %tid_eq0 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %m0_wt, ^m0_wn, ^m0_wnd\n"
      << "          ^m0_wn:\n"
      << "            %m0_tot = spirv.Load \"Function\" %v_run : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %nsel_i64, ^m0_w64, ^m0_w32\n"
      << "            ^m0_w64:\n"
      << "              %m0_v2 = spirv.CompositeConstruct %m0_tot, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "              %m0_p64 = spirv.AccessChain %b1_v2i[%c0, %c0] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %m0_p64, %m0_v2 : vector<2xi32>\n"
      << "              spirv.Branch ^m0_wdd\n"
      << "            ^m0_w32:\n"
      << "              %m0_p32 = spirv.AccessChain %b1_i32[%c0, %c0] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %m0_p32, %m0_tot : i32\n"
      << "              spirv.Branch ^m0_wdd\n"
      << "            ^m0_wdd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m0_wnd\n"
      << "          ^m0_wnd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^modes023_d\n"
      << "        ^modes023_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^modes03_d\n"
      << "      ^modes03_d:\n"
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
      << "@__builtin_var_SubgroupSize__, @shWave, "
      << "@arg0_v2i, @arg1_v2i, @arg2_i8, @arg2_i16, @arg2_v2i, @arg2_v4i";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #3 (180): `metaflux_general_masked_select_lds`
//   8 params = 5 SSBO + 3 PushConstant (12 B), 32 B double-banked LDS,
//   Wave32+Wave64 portable, 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64!
// =============================================================================
std::string build_b210_masked_select_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int16, Int8, StorageBuffer16BitAccess, StorageBuffer8BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, SPV_KHR_8bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shWave : " << b210::kWg8 << "\n"
      << "  spirv.GlobalVariable @arg0_i8 bind(0, 0) : " << b210::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_i8 bind(0, 2) {non_writable} : " << b210::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg3_i8 bind(0, 3) {non_writable} : " << b210::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg3_v4i bind(0, 3) {non_writable} : " << b210::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable} : " << b210::kSbI32Arr << "\n";
  for (std::size_t i = 5U; i < 8U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b210::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_ch = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_run = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bank = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wtmp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_it = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pos = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c4096 = spirv.Constant 4096 : i32\n"
      << "    %c0_i8 = spirv.Constant 0 : i8\n"
      << "    %c_m8_0 = spirv.Constant 255 : i32\n"
      << "    %c_m8_1 = spirv.Constant 65280 : i32\n"
      << "    %c_m8_2 = spirv.Constant 16711680 : i32\n"
      << "    %c_m8_3 = spirv.Constant " << static_cast<std::int32_t>(0xFF000000U) << " : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %sh_wave = spirv.mlir.addressof @shWave : " << b210::kWg8 << "\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0_i8 : " << b210::kSbI8 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b210::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b210::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b210::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b2_i8 = spirv.mlir.addressof @arg2_i8 : " << b210::kSbI8 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b210::kSbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2 : " << b210::kSbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b3_i8 = spirv.mlir.addressof @arg3_i8 : " << b210::kSbI8 << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3 : " << b210::kSbI32Arr << "\n"
      << "    %b3_v4i = spirv.mlir.addressof @arg3_v4i : " << b210::kSbV4I32 << "\n"
      << "    %b4_i32 = spirv.mlir.addressof @arg4 : " << b210::kSbI32Arr << "\n";
  b210::emit_sg_setup(out);
  const char* const s_names[3] = {"n_items", "flags", "src_numel"};
  for (std::size_t si = 0U; si < 3U; ++si) {
    const std::size_t ai = 5U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << b210::kSbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b210::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %mode = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "    %eb_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %eb = spirv.BitwiseAnd %eb_sh, %c7 : i32\n"
      << "    %n64_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %n64_b = spirv.BitwiseAnd %n64_sh, %c1 : i32\n"
      << "    %nsel_i64 = spirv.INotEqual %n64_b, %c0 : i32\n"
      << "    %eb0 = spirv.IEqual %eb, %c0 : i32\n"
      << "    %eb1 = spirv.IEqual %eb, %c1 : i32\n"
      << "    %eb2 = spirv.IEqual %eb, %c2 : i32\n"
      << "    %is_m1 = spirv.IEqual %mode, %c1 : i32\n"
      << "    %is_m2 = spirv.IEqual %mode, %c2 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_m1, ^mode1_cnt, ^modes0234\n"
      // =========================================================================
      // Mode 1: Multi-WG 4096-elem Mask Tile Count (2x 16B v4i coalesced loads!)
      // =========================================================================
      << "    ^mode1_cnt:\n"
      << "      %m1_ts = spirv.ShiftLeftLogical %wid, %c12 : i32, i32\n"
      << "      %m1_te0 = spirv.IAdd %m1_ts, %c4096 : i32\n"
      << "      %m1_full = spirv.ULessThanEqual %m1_te0, %n_items : i32\n"
      << "      %m1_te = spirv.Select %m1_full, %m1_te0, %n_items : i1, i32\n"
      << "      spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %m1_full, ^m1_fast, ^m1_tail\n"
      << "      ^m1_fast:\n"
      << "        %m1f_b = spirv.ShiftRightLogical %m1_ts, %c4 : i32, i32\n"
      << "        spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^m1f_h\n"
      << "        ^m1f_h:\n"
      << "          %m1f_i = spirv.Load \"Function\" %v_it : i32\n"
      << "          %m1f_c = spirv.ULessThan %m1f_i, %c2 : i32\n"
      << "          spirv.BranchConditional %m1f_c, ^m1f_b2, ^m1f_e\n"
      << "        ^m1f_b2:\n"
      << "          %m1f_s = spirv.ShiftLeftLogical %m1f_i, %c7 : i32, i32\n"
      << "          %m1f_o0 = spirv.IAdd %m1f_b, %m1f_s : i32\n"
      << "          %m1f_o = spirv.IAdd %m1f_o0, %tid : i32\n"
      << "          %m1f_p = spirv.AccessChain %b3_v4i[%c0, %m1f_o] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %m1f_v = spirv.Load \"StorageBuffer\" %m1f_p : vector<4xi32>\n"
      << "          %m1f_a0 = spirv.Load \"Function\" %v_cnt : i32\n";
  std::string ms1_cur = "%m1f_a0";
  for (int w = 0; w < 4; ++w) {
    out << "          %ms1w_" << w << " = spirv.CompositeExtract %m1f_v[" << w
        << " : i32] : vector<4xi32>\n";
    for (int b = 0; b < 4; ++b) {
      const std::string wb = std::to_string(w) + std::to_string(b);
      out << "          %ms1m_" << wb << " = spirv.BitwiseAnd %ms1w_" << w << ", %c_m8_" << b
          << " : i32\n"
          << "          %ms1n_" << wb << " = spirv.INotEqual %ms1m_" << wb << ", %c0 : i32\n"
          << "          %ms1d_" << wb << " = spirv.Select %ms1n_" << wb << ", %c1, %c0 : i1, i32\n"
          << "          %ms1a_" << wb << " = spirv.IAdd " << ms1_cur << ", %ms1d_" << wb << " : i32\n";
      ms1_cur = "%ms1a_" + wb;
    }
  }
  out << "          spirv.Store \"Function\" %v_cnt, " << ms1_cur << " : i32\n"
      << "          %m1f_in = spirv.IAdd %m1f_i, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_it, %m1f_in : i32\n"
      << "          spirv.Branch ^m1f_h\n"
      << "        ^m1f_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m1_ldd\n"
      << "      ^m1_tail:\n"
      << "        %m1t_i0 = spirv.IAdd %m1_ts, %tid : i32\n"
      << "        spirv.Store \"Function\" %v_it, %m1t_i0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^m1t_h\n"
      << "        ^m1t_h:\n"
      << "          %m1t_i = spirv.Load \"Function\" %v_it : i32\n"
      << "          %m1t_c = spirv.ULessThan %m1t_i, %m1_te : i32\n"
      << "          spirv.BranchConditional %m1t_c, ^m1t_b, ^m1t_e\n"
      << "        ^m1t_b:\n"
      << "          %m1t_p = spirv.AccessChain %b3_i8[%c0, %m1t_i] : " << b210::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "          %m1t_v = spirv.Load \"StorageBuffer\" %m1t_p : i8\n"
      << "          %m1t_n = spirv.INotEqual %m1t_v, %c0_i8 : i8\n"
      << "          %m1t_d = spirv.Select %m1t_n, %c1, %c0 : i1, i32\n"
      << "          %m1t_a0 = spirv.Load \"Function\" %v_cnt : i32\n"
      << "          %m1t_a1 = spirv.IAdd %m1t_a0, %m1t_d : i32\n"
      << "          spirv.Store \"Function\" %v_cnt, %m1t_a1 : i32\n"
      << "          %m1t_in = spirv.IAdd %m1t_i, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_it, %m1t_in : i32\n"
      << "          spirv.Branch ^m1t_h\n"
      << "        ^m1t_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m1_ldd\n"
      << "      ^m1_ldd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %m1_lc = spirv.Load \"Function\" %v_cnt : i32\n";
  b210::emit_wave_reduce_i32(out, "ms1r", "%m1_lc", "%m1_ws");
  b210::emit_wg_wave_prefix(out, "ms1p", "%m1_ws", "%c0", "%m1_wgo", "%m1_tot");
  out << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %tid_eq0, ^m1_wr, ^m1_wrd\n"
      << "      ^m1_wr:\n"
      << "        %m1_op = spirv.AccessChain %b0_i32[%c0, %wid] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "        spirv.Store \"StorageBuffer\" %m1_op, %m1_tot : i32\n"
      << "        spirv.Branch ^m1_wrd\n"
      << "      ^m1_wrd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^modes0234:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_m2, ^mode2_pfx, ^modes034\n"
      // =========================================================================
      // Mode 2: Single-WG Tile Prefix Scan + Total num_selected Write
      // =========================================================================
      << "      ^mode2_pfx:\n"
      << "        spirv.Store \"Function\" %v_ch, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_run, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_bank, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^m2_lh\n"
      << "        ^m2_lh:\n"
      << "          %m2_ch = spirv.Load \"Function\" %v_ch : i32\n"
      << "          %m2_lt = spirv.ULessThan %m2_ch, %n_items : i32\n"
      << "          spirv.BranchConditional %m2_lt, ^m2_lb, ^m2_le\n"
      << "        ^m2_lb:\n"
      << "          %m2_idx = spirv.IAdd %m2_ch, %tid : i32\n"
      << "          %m2_inb = spirv.ULessThan %m2_idx, %n_items : i32\n"
      << "          spirv.Store \"Function\" %v_p0, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %m2_inb, ^m2_ldg, ^m2_ldd\n"
      << "          ^m2_ldg:\n"
      << "            %m2_ip = spirv.AccessChain %b2_i32[%c0, %m2_idx] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %m2_iv = spirv.Load \"StorageBuffer\" %m2_ip : i32\n"
      << "            spirv.Store \"Function\" %v_p0, %m2_iv : i32\n"
      << "            spirv.Branch ^m2_ldd\n"
      << "          ^m2_ldd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m2_val = spirv.Load \"Function\" %v_p0 : i32\n"
      << "          %m2_bk = spirv.Load \"Function\" %v_bank : i32\n";
  b210::emit_wave_scan_i32(out, "ms2s", "%m2_val", "%m2_inc", "%m2_exc");
  b210::emit_wg_wave_prefix(out, "ms2p", "%m2_inc", "%m2_bk", "%m2_wgo", "%m2_wgt");
  out << "          %m2_rb = spirv.Load \"Function\" %v_run : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %m2_inb, ^m2_stg, ^m2_std\n"
      << "          ^m2_stg:\n"
      << "            %m2_o0 = spirv.IAdd %m2_rb, %m2_wgo : i32\n"
      << "            %m2_o1 = spirv.IAdd %m2_o0, %m2_exc : i32\n"
      << "            %m2_op = spirv.AccessChain %b0_i32[%c0, %m2_idx] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m2_op, %m2_o1 : i32\n"
      << "            spirv.Branch ^m2_std\n"
      << "          ^m2_std:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m2_rn = spirv.IAdd %m2_rb, %m2_wgt : i32\n"
      << "          spirv.Store \"Function\" %v_run, %m2_rn : i32\n"
      << "          %m2_nb = spirv.BitwiseXor %m2_bk, %c4 : i32\n"
      << "          spirv.Store \"Function\" %v_bank, %m2_nb : i32\n"
      << "          %m2_cn = spirv.IAdd %m2_ch, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_ch, %m2_cn : i32\n"
      << "          spirv.Branch ^m2_lh\n"
      << "        ^m2_le:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tid_eq0, ^m2_wn, ^m2_wnd\n"
      << "        ^m2_wn:\n"
      << "          %m2_tot = spirv.Load \"Function\" %v_run : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %nsel_i64, ^m2_w64, ^m2_w32\n"
      << "          ^m2_w64:\n"
      << "            %m2_v2 = spirv.CompositeConstruct %m2_tot, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "            %m2_p64 = spirv.AccessChain %b1_v2i[%c0, %c0] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m2_p64, %m2_v2 : vector<2xi32>\n"
      << "            spirv.Branch ^m2_wdd\n"
      << "          ^m2_w32:\n"
      << "            %m2_p32 = spirv.AccessChain %b1_i32[%c0, %c0] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m2_p32, %m2_tot : i32\n"
      << "            spirv.Branch ^m2_wdd\n"
      << "          ^m2_wdd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m2_wnd\n"
      << "        ^m2_wnd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^modes0234_d\n"
      // =========================================================================
      // Modes 0 (single-WG select), 3 (multi-WG select), 4 (multi-WG masked_scatter_)
      // =========================================================================
      << "      ^modes034:\n"
      << "        %is_m0 = spirv.IEqual %mode, %c0 : i32\n"
      << "        %is_scat = spirv.IEqual %mode, %c4 : i32\n"
      << "        %c3_ts = spirv.ShiftLeftLogical %wid, %c12 : i32, i32\n"
      << "        %c3_te0 = spirv.IAdd %c3_ts, %c4096 : i32\n"
      << "        %c3_le = spirv.ULessThanEqual %c3_te0, %n_items : i32\n"
      << "        %c3_te = spirv.Select %c3_le, %c3_te0, %n_items : i1, i32\n"
      << "        %r_start = spirv.Select %is_m0, %c0, %c3_ts : i1, i32\n"
      << "        %r_end = spirv.Select %is_m0, %n_items, %c3_te : i1, i32\n"
      << "        spirv.Store \"Function\" %v_run, %c0 : i32\n"
      << "        %c_rhas = spirv.ULessThan %r_start, %r_end : i32\n"
      << "        %c_nm0 = spirv.LogicalNot %is_m0 : i1\n"
      << "        %c_rload = spirv.LogicalAnd %c_nm0, %c_rhas : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %c_rload, ^c_rbl, ^c_rbd\n"
      << "        ^c_rbl:\n"
      << "          %c_rbp = spirv.AccessChain %b4_i32[%c0, %wid] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %c_rbv = spirv.Load \"StorageBuffer\" %c_rbp : i32\n"
      << "          spirv.Store \"Function\" %v_run, %c_rbv : i32\n"
      << "          spirv.Branch ^c_rbd\n"
      << "        ^c_rbd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %t4 = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n"
      << "        spirv.Store \"Function\" %v_ch, %r_start : i32\n"
      << "        spirv.Store \"Function\" %v_bank, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^cmp_lh\n"
      << "        ^cmp_lh:\n"
      << "          %c_ch = spirv.Load \"Function\" %v_ch : i32\n"
      << "          %c_lt = spirv.ULessThan %c_ch, %r_end : i32\n"
      << "          spirv.BranchConditional %c_lt, ^cmp_lb, ^cmp_le\n"
      << "        ^cmp_lb:\n"
      << "          %c_e0 = spirv.IAdd %c_ch, %t4 : i32\n"
      << "          %c_c512 = spirv.IAdd %c_ch, %c512 : i32\n"
      << "          %c_full = spirv.ULessThanEqual %c_c512, %r_end : i32\n"
      << "          spirv.Store \"Function\" %v_p0, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_p1, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_p2, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_p3, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %c_full, ^cf_v, ^cf_t\n"
      << "          ^cf_v:\n"
      << "            %c_q4 = spirv.ShiftRightLogical %c_e0, %c2 : i32, i32\n"
      << "            %cf_p = spirv.AccessChain %b3_i32[%c0, %c_q4] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %cf_w = spirv.Load \"StorageBuffer\" %cf_p : i32\n";
  for (int b = 0; b < 4; ++b) {
    out << "            %cf_m" << b << " = spirv.BitwiseAnd %cf_w, %c_m8_" << b << " : i32\n"
        << "            %cf_n" << b << " = spirv.INotEqual %cf_m" << b << ", %c0 : i32\n"
        << "            %cf_d" << b << " = spirv.Select %cf_n" << b << ", %c1, %c0 : i1, i32\n"
        << "            spirv.Store \"Function\" %v_p" << b << ", %cf_d" << b << " : i32\n";
  }
  out << "            spirv.Branch ^cf_dn\n"
      << "          ^cf_t:\n";
  for (int k = 0; k < 4; ++k) {
    out << "            %ct_i" << k << " = spirv.IAdd %c_e0, %c" << k << " : i32\n"
        << "            %ct_ok" << k << " = spirv.ULessThan %ct_i" << k << ", %r_end : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ct_ok" << k << ", ^ctg_" << k << ", ^ctd_" << k
        << "\n"
        << "            ^ctg_" << k << ":\n"
        << "              %ct_p" << k << " = spirv.AccessChain %b3_i8[%c0, %ct_i" << k
        << "] : " << b210::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "              %ct_v" << k << " = spirv.Load \"StorageBuffer\" %ct_p" << k << " : i8\n"
        << "              %ct_n" << k << " = spirv.INotEqual %ct_v" << k << ", %c0_i8 : i8\n"
        << "              %ct_d" << k << " = spirv.Select %ct_n" << k << ", %c1, %c0 : i1, i32\n"
        << "              spirv.Store \"Function\" %v_p" << k << ", %ct_d" << k << " : i32\n"
        << "              spirv.Branch ^ctd_" << k << "\n"
        << "            ^ctd_" << k << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }
  out << "            spirv.Branch ^cf_dn\n"
      << "          ^cf_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %cp0 = spirv.Load \"Function\" %v_p0 : i32\n"
      << "          %cp1 = spirv.Load \"Function\" %v_p1 : i32\n"
      << "          %cp2 = spirv.Load \"Function\" %v_p2 : i32\n"
      << "          %cp3 = spirv.Load \"Function\" %v_p3 : i32\n"
      << "          %cs01 = spirv.IAdd %cp0, %cp1 : i32\n"
      << "          %cs23 = spirv.IAdd %cp2, %cp3 : i32\n"
      << "          %clcnt = spirv.IAdd %cs01, %cs23 : i32\n"
      << "          %cbk = spirv.Load \"Function\" %v_bank : i32\n";
  b210::emit_wave_scan_i32(out, "mscmps", "%clcnt", "%c_inc", "%c_exc");
  b210::emit_wg_wave_prefix(out, "mscmpp", "%c_inc", "%cbk", "%c_wgo", "%c_wgt");
  out << "          %c_rb = spirv.Load \"Function\" %v_run : i32\n"
      << "          %c_any = spirv.INotEqual %clcnt, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %c_any, ^c_wgo_do, ^c_wgo_dn\n"
      << "          ^c_wgo_do:\n"
      << "            %c_p0 = spirv.IAdd %c_rb, %c_wgo : i32\n"
      << "            %c_p1 = spirv.IAdd %c_p0, %c_exc : i32\n"
      << "            spirv.Store \"Function\" %v_pos, %c_p1 : i32\n";
  // Helper: copy 1 element of size eb from %b2[src_i] to %b0[dst_i]
  auto emit_copy_eb = [&](const std::string& pfx, const std::string& si, const std::string& di) {
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %eb0, ^ce1_" << pfx << ", ^ce248_" << pfx
        << "\n"
        << "                ^ce1_" << pfx << ":\n"
        << "                  %sp1_" << pfx << " = spirv.AccessChain %b2_i8[%c0, " << si
        << "] : " << b210::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                  %sv1_" << pfx << " = spirv.Load \"StorageBuffer\" %sp1_" << pfx
        << " : i8\n"
        << "                  %dp1_" << pfx << " = spirv.AccessChain %b0_i8[%c0, " << di
        << "] : " << b210::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %dp1_" << pfx << ", %sv1_" << pfx
        << " : i8\n"
        << "                  spirv.Branch ^ced_" << pfx << "\n"
        << "                ^ce248_" << pfx << ":\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %eb1, ^ce2_" << pfx << ", ^ce48_" << pfx
        << "\n"
        << "                  ^ce2_" << pfx << ":\n"
        << "                    %sp2_" << pfx << " = spirv.AccessChain %b2_i16[%c0, " << si
        << "] : " << b210::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                    %sv2_" << pfx << " = spirv.Load \"StorageBuffer\" %sp2_" << pfx
        << " : i16\n"
        << "                    %dp2_" << pfx << " = spirv.AccessChain %b0_i16[%c0, " << di
        << "] : " << b210::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %dp2_" << pfx << ", %sv2_" << pfx
        << " : i16\n"
        << "                    spirv.Branch ^ce248d_" << pfx << "\n"
        << "                  ^ce48_" << pfx << ":\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %eb2, ^ce4_" << pfx << ", ^ce8_" << pfx
        << "\n"
        << "                    ^ce4_" << pfx << ":\n"
        << "                      %sp4_" << pfx << " = spirv.AccessChain %b2_i32[%c0, " << si
        << "] : " << b210::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                      %sv4_" << pfx << " = spirv.Load \"StorageBuffer\" %sp4_" << pfx
        << " : i32\n"
        << "                      %dp4_" << pfx << " = spirv.AccessChain %b0_i32[%c0, " << di
        << "] : " << b210::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                      spirv.Store \"StorageBuffer\" %dp4_" << pfx << ", %sv4_" << pfx
        << " : i32\n"
        << "                      spirv.Branch ^ce48d_" << pfx << "\n"
        << "                    ^ce8_" << pfx << ":\n"
        << "                      %sp8_" << pfx << " = spirv.AccessChain %b2_v2i[%c0, " << si
        << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                      %sv8_" << pfx << " = spirv.Load \"StorageBuffer\" %sp8_" << pfx
        << " : vector<2xi32>\n"
        << "                      %dp8_" << pfx << " = spirv.AccessChain %b0_v2i[%c0, " << di
        << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                      spirv.Store \"StorageBuffer\" %dp8_" << pfx << ", %sv8_" << pfx
        << " : vector<2xi32>\n"
        << "                      spirv.Branch ^ce48d_" << pfx << "\n"
        << "                    ^ce48d_" << pfx << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^ce248d_" << pfx << "\n"
        << "                  ^ce248d_" << pfx << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^ced_" << pfx << "\n"
        << "                ^ced_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n";
  };
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "            %cw_ok" << k << " = spirv.INotEqual %cp" << k << ", %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %cw_ok" << k << ", ^cwg_" << k << ", ^cwd_" << k
        << "\n"
        << "            ^cwg_" << k << ":\n"
        << "              %cwp_" << k << " = spirv.Load \"Function\" %v_pos : i32\n"
        << "              %cwe_" << k << " = spirv.IAdd %c_e0, %c" << k << " : i32\n"
        << "              %cwpn_" << k << " = spirv.IAdd %cwp_" << k << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_pos, %cwpn_" << k << " : i32\n"
        << "              %c_s_ok" << k << " = spirv.ULessThan %cwp_" << k << ", %src_numel : i32\n"
        << "              %c_do" << k << " = spirv.Select %is_scat, %c_s_ok" << k
        << ", %cw_ok" << k << " : i1, i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %c_do" << k << ", ^cwc_" << k << ", ^cwcd_" << k
        << "\n"
        << "              ^cwc_" << k << ":\n"
        << "                %csi_" << k << " = spirv.Select %is_scat, %cwp_" << k << ", %cwe_" << k
        << " : i1, i32\n"
        << "                %cdi_" << k << " = spirv.Select %is_scat, %cwe_" << k << ", %cwp_" << k
        << " : i1, i32\n";
    emit_copy_eb("cp" + ks, "%csi_" + ks, "%cdi_" + ks);
    out << "                spirv.Branch ^cwcd_" << k << "\n"
        << "              ^cwcd_" << k << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^cwd_" << k << "\n"
        << "            ^cwd_" << k << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }
  out << "            spirv.Branch ^c_wgo_dn\n"
      << "          ^c_wgo_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %c_rn = spirv.IAdd %c_rb, %c_wgt : i32\n"
      << "          spirv.Store \"Function\" %v_run, %c_rn : i32\n"
      << "          %c_nb = spirv.BitwiseXor %cbk, %c4 : i32\n"
      << "          spirv.Store \"Function\" %v_bank, %c_nb : i32\n"
      << "          %c_cn = spirv.IAdd %c_ch, %c512 : i32\n"
      << "          spirv.Store \"Function\" %v_ch, %c_cn : i32\n"
      << "          spirv.Branch ^cmp_lh\n"
      << "        ^cmp_le:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %m0_wt = spirv.LogicalAnd %is_m0, %tid_eq0 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m0_wt, ^m0_wn, ^m0_wnd\n"
      << "        ^m0_wn:\n"
      << "          %m0_tot = spirv.Load \"Function\" %v_run : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %nsel_i64, ^m0_w64, ^m0_w32\n"
      << "          ^m0_w64:\n"
      << "            %m0_v2 = spirv.CompositeConstruct %m0_tot, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "            %m0_p64 = spirv.AccessChain %b1_v2i[%c0, %c0] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m0_p64, %m0_v2 : vector<2xi32>\n"
      << "            spirv.Branch ^m0_wdd\n"
      << "          ^m0_w32:\n"
      << "            %m0_p32 = spirv.AccessChain %b1_i32[%c0, %c0] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m0_p32, %m0_tot : i32\n"
      << "            spirv.Branch ^m0_wdd\n"
      << "          ^m0_wdd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m0_wnd\n"
      << "        ^m0_wnd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^modes0234_d\n"
      << "      ^modes0234_d:\n"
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
      << "@__builtin_var_SubgroupSize__, @shWave, "
      << "@arg0_i8, @arg0_i16, @arg0_v2i, @arg1_v2i, "
      << "@arg2_i8, @arg2_i16, @arg2_v2i, @arg3_i8, @arg3_v4i";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #4 (181): `metaflux_general_searchsorted`
//   9 params = 4 SSBO + 5 PushConstant (20 B), 0 B LDS, 16 SG/SIMD, 0 spills!
//   bit7=0x80: 4-query/thread coalesced 16B/8B load + 4x VMEM MLP lockstep
//   branchless uniform-length binary search + coalesced v4i stores!
// =============================================================================
std::string build_b210_searchsorted_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b210::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b210::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b210::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b210::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b210::kSbV2I32 << "\n";
  for (std::size_t i = 4U; i < 9U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b210::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_lo0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lo1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lo2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lo3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_len = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_off = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_hi16 = spirv.Constant " << static_cast<std::int32_t>(0xFFFF0000U) << " : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b210::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b210::kSbV4I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b210::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b210::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b210::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b210::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b210::kSbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2 : " << b210::kSbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b210::kSbV4F32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b210::kSbV4I32 << "\n"
      << "    %b3_v2i = spirv.mlir.addressof @arg3 : " << b210::kSbV2I32 << "\n";
  const char* const s_names[5] = {"total_items", "flags", "outer_rows", "seq_len", "val_row_len"};
  for (std::size_t si = 0U; si < 5U; ++si) {
    const std::size_t ai = 4U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << b210::kSbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b210::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  // Exact PyTorch float compare: go_right = right ? (s<=v || v_nan) : (s<v || (v_nan && !s_nan))
  auto emit_cmp_flt = [&](const std::string& t, const std::string& s_f, const std::string& v_f,
                          const std::string& v_nan, const std::string& out_gor) {
    out << "              %sn_" << t << " = spirv.FUnordNotEqual " << s_f << ", " << s_f
        << " : f32\n"
        << "              %nsn_" << t << " = spirv.LogicalNot %sn_" << t << " : i1\n"
        << "              %flt_" << t << " = spirv.FOrdLessThan " << s_f << ", " << v_f << " : f32\n"
        << "              %fle_" << t << " = spirv.FOrdLessThanEqual " << s_f << ", " << v_f
        << " : f32\n"
        << "              %vnns_" << t << " = spirv.LogicalAnd " << v_nan << ", %nsn_" << t
        << " : i1\n"
        << "              %gol_" << t << " = spirv.LogicalOr %flt_" << t << ", %vnns_" << t
        << " : i1\n"
        << "              %gou_" << t << " = spirv.LogicalOr %fle_" << t << ", " << v_nan
        << " : i1\n"
        << "              " << out_gor << " = spirv.Select %is_right, %gou_" << t << ", %gol_" << t
        << " : i1, i1\n";
  };

  auto emit_cmp_i32 = [&](const std::string& t, const std::string& s_i, const std::string& v_i,
                          const std::string& out_gor) {
    out << "              %slt_" << t << " = spirv.SLessThan " << s_i << ", " << v_i << " : i32\n"
        << "              %sle_" << t << " = spirv.SLessThanEqual " << s_i << ", " << v_i
        << " : i32\n"
        << "              " << out_gor << " = spirv.Select %is_right, %sle_" << t << ", %slt_" << t
        << " : i1, i1\n";
  };

  out << "    %g_ok = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %g_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "      %r_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "      %r_b = spirv.BitwiseAnd %r_sh, %c1 : i32\n"
      << "      %is_right = spirv.INotEqual %r_b, %c0 : i32\n"
      << "      %s1_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "      %s1_b = spirv.BitwiseAnd %s1_sh, %c1 : i32\n"
      << "      %seq_1d = spirv.INotEqual %s1_b, %c0 : i32\n"
      << "      %o32_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %o32_b = spirv.BitwiseAnd %o32_sh, %c1 : i32\n"
      << "      %out_i32 = spirv.INotEqual %o32_b, %c0 : i32\n"
      << "      %hs_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %hs_b = spirv.BitwiseAnd %hs_sh, %c1 : i32\n"
      << "      %has_sorter = spirv.INotEqual %hs_b, %c0 : i32\n"
      << "      %v4_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %v4_b = spirv.BitwiseAnd %v4_sh, %c1 : i32\n"
      << "      %is_v4 = spirv.INotEqual %v4_b, %c0 : i32\n"
      << "      %vrz = spirv.IEqual %val_row_len, %c0 : i32\n"
      << "      %vr_safe = spirv.Select %vrz, %c1, %val_row_len : i1, i32\n"
      << "      %sl_gt0 = spirv.UGreaterThan %seq_len, %c0 : i32\n"
      << "      %dt_0 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_1 = spirv.IEqual %dt, %c1 : i32\n"
      << "      %dt_2 = spirv.IEqual %dt, %c2 : i32\n"
      << "      %dt_3 = spirv.IEqual %dt, %c3 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_v4, ^path_v4, ^path_sc\n"
      // =========================================================================
      // FAST PATH (bit7=1): 4 queries/thread lockstep branchless binary search!
      // =========================================================================
      << "      ^path_v4:\n"
      << "        %v4_e0 = spirv.ShiftLeftLogical %gidx, %c2 : i32, i32\n"
      << "        %v4_row = spirv.UDiv %v4_e0, %vr_safe : i32\n"
      << "        %v4_roff = spirv.IMul %v4_row, %seq_len : i32\n"
      << "        %v4_sbase = spirv.Select %seq_1d, %c0, %v4_roff : i1, i32\n"
      << "        spirv.Store \"Function\" %v_lo0, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_lo1, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_lo2, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_lo3, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %sl_gt0, ^v4_nz, ^v4_st\n"
      << "        ^v4_nz:\n";
  auto emit_v4_dt = [&](const std::string& pfx, int dt_mode) {
    // dt_mode: 0=f32, 1=bf16, 2=f16, 3=i32
    if (dt_mode < 3) {
      b210::emit_load4_f32_dt(out, pfx + "_q", dt_mode, "%b2_v4f", "%b2_v2i", "%gidx",
                              "%q0_" + pfx, "%q1_" + pfx, "%q2_" + pfx, "%q3_" + pfx);
      for (int q = 0; q < 4; ++q) {
        out << "            %qn" << q << "_" << pfx << " = spirv.FUnordNotEqual %q" << q << "_"
            << pfx << ", %q" << q << "_" << pfx << " : f32\n";
      }
    } else {
      out << "            %qp_" << pfx << " = spirv.AccessChain %b2_v4i[%c0, %gidx] : "
          << b210::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            %qv_" << pfx << " = spirv.Load \"StorageBuffer\" %qp_" << pfx
          << " : vector<4xi32>\n";
      for (int q = 0; q < 4; ++q) {
        out << "            %q" << q << "_" << pfx << " = spirv.CompositeExtract %qv_" << pfx << "["
            << q << " : i32] : vector<4xi32>\n";
      }
    }
    out << "            spirv.Store \"Function\" %v_len, %seq_len : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^lh_" << pfx << "\n"
        << "            ^lh_" << pfx << ":\n"
        << "              %ln_" << pfx << " = spirv.Load \"Function\" %v_len : i32\n"
        << "              %gt1_" << pfx << " = spirv.UGreaterThan %ln_" << pfx << ", %c1 : i32\n"
        << "              spirv.BranchConditional %gt1_" << pfx << ", ^lb_" << pfx << ", ^le_" << pfx
        << "\n"
        << "            ^lb_" << pfx << ":\n"
        << "              %hf_" << pfx << " = spirv.ShiftRightLogical %ln_" << pfx
        << ", %c1 : i32, i32\n";
    // Issue all 4 addresses & loads BACK-TO-BACK for 4x VMEM MLP!
    for (int q = 0; q < 4; ++q) {
      const std::string qs = pfx + "_" + std::to_string(q);
      out << "              %lo_" << qs << " = spirv.Load \"Function\" %v_lo" << q << " : i32\n"
          << "              %md_" << qs << " = spirv.IAdd %lo_" << qs << ", %hf_" << pfx
          << " : i32\n"
          << "              %sp_" << qs << " = spirv.IAdd %v4_sbase, %md_" << qs << " : i32\n";
    }
    for (int q = 0; q < 4; ++q) {
      const std::string qs = pfx + "_" + std::to_string(q);
      if (dt_mode < 3) {
        b210::emit_load_f32_dt(out, "s_" + qs, dt_mode, "%b1_f32", "%b1_i16", "%sp_" + qs,
                               "%sv_" + qs);
      } else {
        out << "              %sip_" << qs << " = spirv.AccessChain %b1_i32[%c0, %sp_" << qs
            << "] : " << b210::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "              %sv_" << qs << " = spirv.Load \"StorageBuffer\" %sip_" << qs
            << " : i32\n";
      }
    }
    for (int q = 0; q < 4; ++q) {
      const std::string qs = pfx + "_" + std::to_string(q);
      if (dt_mode < 3) {
        emit_cmp_flt(qs, "%sv_" + qs, "%q" + std::to_string(q) + "_" + pfx,
                     "%qn" + std::to_string(q) + "_" + pfx, "%gr_" + qs);
      } else {
        emit_cmp_i32(qs, "%sv_" + qs, "%q" + std::to_string(q) + "_" + pfx, "%gr_" + qs);
      }
      out << "              %nlo_" << qs << " = spirv.Select %gr_" << qs << ", %md_" << qs
          << ", %lo_" << qs << " : i1, i32\n"
          << "              spirv.Store \"Function\" %v_lo" << q << ", %nlo_" << qs << " : i32\n";
    }
    out << "              %nln_" << pfx << " = spirv.ISub %ln_" << pfx << ", %hf_" << pfx
        << " : i32\n"
        << "              spirv.Store \"Function\" %v_len, %nln_" << pfx << " : i32\n"
        << "              spirv.Branch ^lh_" << pfx << "\n"
        << "            ^le_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
    // Final len == 1 step (4x back-to-back loads!)
    for (int q = 0; q < 4; ++q) {
      const std::string qs = pfx + "_f" + std::to_string(q);
      out << "            %fl_" << qs << " = spirv.Load \"Function\" %v_lo" << q << " : i32\n"
          << "            %fsp_" << qs << " = spirv.IAdd %v4_sbase, %fl_" << qs << " : i32\n";
    }
    for (int q = 0; q < 4; ++q) {
      const std::string qs = pfx + "_f" + std::to_string(q);
      if (dt_mode < 3) {
        b210::emit_load_f32_dt(out, "fs_" + qs, dt_mode, "%b1_f32", "%b1_i16", "%fsp_" + qs,
                               "%fsv_" + qs);
      } else {
        out << "            %fsip_" << qs << " = spirv.AccessChain %b1_i32[%c0, %fsp_" << qs
            << "] : " << b210::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "            %fsv_" << qs << " = spirv.Load \"StorageBuffer\" %fsip_" << qs
            << " : i32\n";
      }
    }
    for (int q = 0; q < 4; ++q) {
      const std::string qs = pfx + "_f" + std::to_string(q);
      if (dt_mode < 3) {
        emit_cmp_flt(qs, "%fsv_" + qs, "%q" + std::to_string(q) + "_" + pfx,
                     "%qn" + std::to_string(q) + "_" + pfx, "%fgr_" + qs);
      } else {
        emit_cmp_i32(qs, "%fsv_" + qs, "%q" + std::to_string(q) + "_" + pfx, "%fgr_" + qs);
      }
      out << "            %fp1_" << qs << " = spirv.IAdd %fl_" << qs << ", %c1 : i32\n"
          << "            %fan_" << qs << " = spirv.Select %fgr_" << qs << ", %fp1_" << qs
          << ", %fl_" << qs << " : i1, i32\n"
          << "            spirv.Store \"Function\" %v_lo" << q << ", %fan_" << qs << " : i32\n";
    }
  };
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_0, ^v4_f32, ^v4_o\n"
      << "          ^v4_f32:\n";
  emit_v4_dt("f32", 0);
  out << "            spirv.Branch ^v4_dtd\n"
      << "          ^v4_o:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_1, ^v4_bf16, ^v4_h32\n"
      << "            ^v4_bf16:\n";
  emit_v4_dt("bf", 1);
  out << "              spirv.Branch ^v4_od\n"
      << "            ^v4_h32:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_2, ^v4_f16, ^v4_i32\n"
      << "              ^v4_f16:\n";
  emit_v4_dt("f16", 2);
  out << "                spirv.Branch ^v4_h32d\n"
      << "              ^v4_i32:\n";
  emit_v4_dt("i32", 3);
  out << "                spirv.Branch ^v4_h32d\n"
      << "              ^v4_h32d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^v4_od\n"
      << "            ^v4_od:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^v4_dtd\n"
      << "          ^v4_dtd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v4_st\n"
      << "        ^v4_st:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %va0 = spirv.Load \"Function\" %v_lo0 : i32\n"
      << "        %va1 = spirv.Load \"Function\" %v_lo1 : i32\n"
      << "        %va2 = spirv.Load \"Function\" %v_lo2 : i32\n"
      << "        %va3 = spirv.Load \"Function\" %v_lo3 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %out_i32, ^v4_o32, ^v4_o64\n"
      << "        ^v4_o32:\n"
      << "          %vo32 = spirv.CompositeConstruct %va0, %va1, %va2, %va3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %vp32 = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %vp32, %vo32 : vector<4xi32>\n"
      << "          spirv.Branch ^v4_odn\n"
      << "        ^v4_o64:\n"
      << "          %vg2 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "          %vg2p = spirv.IAdd %vg2, %c1 : i32\n"
      << "          %vo64a = spirv.CompositeConstruct %va0, %c0, %va1, %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %vo64b = spirv.CompositeConstruct %va2, %c0, %va3, %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %vp64a = spirv.AccessChain %b0_v4i[%c0, %vg2] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %vp64b = spirv.AccessChain %b0_v4i[%c0, %vg2p] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %vp64a, %vo64a : vector<4xi32>\n"
      << "          spirv.Store \"StorageBuffer\" %vp64b, %vo64b : vector<4xi32>\n"
      << "          spirv.Branch ^v4_odn\n"
      << "        ^v4_odn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^path_d\n"
      // =========================================================================
      // GENERAL SCALAR PATH (bit7=0): arbitrary lengths, has_sorter, f32/bf16/f16/i32/i64
      // =========================================================================
      << "      ^path_sc:\n"
      << "        %sc_row = spirv.UDiv %gidx, %vr_safe : i32\n"
      << "        %sc_roff = spirv.IMul %sc_row, %seq_len : i32\n"
      << "        %sc_sbase = spirv.Select %seq_1d, %c0, %sc_roff : i1, i32\n"
      << "        spirv.Store \"Function\" %v_lo0, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %sl_gt0, ^sc_nz, ^sc_st\n"
      << "        ^sc_nz:\n";
  auto emit_sc_seq_idx = [&](const std::string& t, const std::string& pos_ssa,
                             const std::string& out_sp) {
    out << "            spirv.Store \"Function\" %v_off, " << pos_ssa << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_sorter, ^sr_" << t << ", ^srd_" << t << "\n"
        << "            ^sr_" << t << ":\n"
        << "              %srp_" << t << " = spirv.IAdd %sc_sbase, " << pos_ssa << " : i32\n"
        << "              %srptr_" << t << " = spirv.AccessChain %b3_v2i[%c0, %srp_" << t
        << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %srv_" << t << " = spirv.Load \"StorageBuffer\" %srptr_" << t
        << " : vector<2xi32>\n"
        << "              %sri_" << t << " = spirv.CompositeExtract %srv_" << t
        << "[0 : i32] : vector<2xi32>\n"
        << "              spirv.Store \"Function\" %v_off, %sri_" << t << " : i32\n"
        << "              spirv.Branch ^srd_" << t << "\n"
        << "            ^srd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %srf_" << t << " = spirv.Load \"Function\" %v_off : i32\n"
        << "            " << out_sp << " = spirv.IAdd %sc_sbase, %srf_" << t << " : i32\n";
  };
  auto emit_sc_dt = [&](const std::string& pfx, int dt_mode) {
    // dt_mode: 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64
    if (dt_mode < 3) {
      b210::emit_load_f32_dt(out, "scq_" + pfx, dt_mode, "%b2_f32", "%b2_i16", "%gidx",
                             "%sq_" + pfx);
      out << "            %sqn_" << pfx << " = spirv.FUnordNotEqual %sq_" << pfx << ", %sq_" << pfx
          << " : f32\n";
    } else if (dt_mode == 3) {
      out << "            %sqp_" << pfx << " = spirv.AccessChain %b2_i32[%c0, %gidx] : "
          << b210::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "            %sq_" << pfx << " = spirv.Load \"StorageBuffer\" %sqp_" << pfx
          << " : i32\n";
    } else {
      out << "            %sqp_" << pfx << " = spirv.AccessChain %b2_v2i[%c0, %gidx] : "
          << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %sqv_" << pfx << " = spirv.Load \"StorageBuffer\" %sqp_" << pfx
          << " : vector<2xi32>\n"
          << "            %sql_" << pfx << " = spirv.CompositeExtract %sqv_" << pfx
          << "[0 : i32] : vector<2xi32>\n"
          << "            %sqh_" << pfx << " = spirv.CompositeExtract %sqv_" << pfx
          << "[1 : i32] : vector<2xi32>\n";
    }
    auto emit_step_cmp = [&](const std::string& st, const std::string& pos_ssa,
                             const std::string& out_gor) {
      emit_sc_seq_idx(st, pos_ssa, "%sp_" + st);
      if (dt_mode < 3) {
        b210::emit_load_f32_dt(out, "scs_" + st, dt_mode, "%b1_f32", "%b1_i16", "%sp_" + st,
                               "%sv_" + st);
        emit_cmp_flt(st, "%sv_" + st, "%sq_" + pfx, "%sqn_" + pfx, out_gor);
      } else if (dt_mode == 3) {
        out << "            %sip_" << st << " = spirv.AccessChain %b1_i32[%c0, %sp_" << st
            << "] : " << b210::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "            %sv_" << st << " = spirv.Load \"StorageBuffer\" %sip_" << st << " : i32\n";
        emit_cmp_i32(st, "%sv_" + st, "%sq_" + pfx, out_gor);
      } else {
        out << "            %sip_" << st << " = spirv.AccessChain %b1_v2i[%c0, %sp_" << st
            << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            %svv_" << st << " = spirv.Load \"StorageBuffer\" %sip_" << st
            << " : vector<2xi32>\n"
            << "            %svl_" << st << " = spirv.CompositeExtract %svv_" << st
            << "[0 : i32] : vector<2xi32>\n"
            << "            %svh_" << st << " = spirv.CompositeExtract %svv_" << st
            << "[1 : i32] : vector<2xi32>\n"
            << "            %hlt_" << st << " = spirv.SLessThan %svh_" << st << ", %sqh_" << pfx
            << " : i32\n"
            << "            %heq_" << st << " = spirv.IEqual %svh_" << st << ", %sqh_" << pfx
            << " : i32\n"
            << "            %llt_" << st << " = spirv.ULessThan %svl_" << st << ", %sql_" << pfx
            << " : i32\n"
            << "            %lle_" << st << " = spirv.ULessThanEqual %svl_" << st << ", %sql_"
            << pfx << " : i32\n"
            << "            %lc_" << st << " = spirv.Select %is_right, %lle_" << st << ", %llt_"
            << st << " : i1, i1\n"
            << "            %ec_" << st << " = spirv.LogicalAnd %heq_" << st << ", %lc_" << st
            << " : i1\n"
            << "            " << out_gor << " = spirv.LogicalOr %hlt_" << st << ", %ec_" << st
            << " : i1\n";
      }
    };
    out << "            spirv.Store \"Function\" %v_len, %seq_len : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^sclh_" << pfx << "\n"
        << "            ^sclh_" << pfx << ":\n"
        << "              %sln_" << pfx << " = spirv.Load \"Function\" %v_len : i32\n"
        << "              %sgt_" << pfx << " = spirv.UGreaterThan %sln_" << pfx << ", %c1 : i32\n"
        << "              spirv.BranchConditional %sgt_" << pfx << ", ^sclb_" << pfx << ", ^scle_"
        << pfx << "\n"
        << "            ^sclb_" << pfx << ":\n"
        << "              %shf_" << pfx << " = spirv.ShiftRightLogical %sln_" << pfx
        << ", %c1 : i32, i32\n"
        << "              %slo_" << pfx << " = spirv.Load \"Function\" %v_lo0 : i32\n"
        << "              %smd_" << pfx << " = spirv.IAdd %slo_" << pfx << ", %shf_" << pfx
        << " : i32\n";
    emit_step_cmp("sc_" + pfx, "%smd_" + pfx, "%sgr_" + pfx);
    out << "              %snlo_" << pfx << " = spirv.Select %sgr_" << pfx << ", %smd_" << pfx
        << ", %slo_" << pfx << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_lo0, %snlo_" << pfx << " : i32\n"
        << "              %snln_" << pfx << " = spirv.ISub %sln_" << pfx << ", %shf_" << pfx
        << " : i32\n"
        << "              spirv.Store \"Function\" %v_len, %snln_" << pfx << " : i32\n"
        << "              spirv.Branch ^sclh_" << pfx << "\n"
        << "            ^scle_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %sfl_" << pfx << " = spirv.Load \"Function\" %v_lo0 : i32\n";
    emit_step_cmp("scf_" + pfx, "%sfl_" + pfx, "%sfgr_" + pfx);
    out << "            %sfp1_" << pfx << " = spirv.IAdd %sfl_" << pfx << ", %c1 : i32\n"
        << "            %sfan_" << pfx << " = spirv.Select %sfgr_" << pfx << ", %sfp1_" << pfx
        << ", %sfl_" << pfx << " : i1, i32\n"
        << "            spirv.Store \"Function\" %v_lo0, %sfan_" << pfx << " : i32\n";
  };
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_0, ^sc_f32, ^sc_o\n"
      << "          ^sc_f32:\n";
  emit_sc_dt("f32", 0);
  out << "            spirv.Branch ^sc_dtd\n"
      << "          ^sc_o:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_1, ^sc_bf16, ^sc_o2\n"
      << "            ^sc_bf16:\n";
  emit_sc_dt("bf", 1);
  out << "              spirv.Branch ^sc_od\n"
      << "            ^sc_o2:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_2, ^sc_f16, ^sc_i\n"
      << "              ^sc_f16:\n";
  emit_sc_dt("f16", 2);
  out << "                spirv.Branch ^sc_o2d\n"
      << "              ^sc_i:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_3, ^sc_i32, ^sc_i64\n"
      << "                ^sc_i32:\n";
  emit_sc_dt("i32", 3);
  out << "                  spirv.Branch ^sc_id\n"
      << "                ^sc_i64:\n";
  emit_sc_dt("i64", 4);
  out << "                  spirv.Branch ^sc_id\n"
      << "                ^sc_id:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^sc_o2d\n"
      << "              ^sc_o2d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^sc_od\n"
      << "            ^sc_od:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sc_dtd\n"
      << "          ^sc_dtd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sc_st\n"
      << "        ^sc_st:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %sca = spirv.Load \"Function\" %v_lo0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %out_i32, ^sc_o32, ^sc_o64\n"
      << "        ^sc_o32:\n"
      << "          %scp32 = spirv.AccessChain %b0_i32[%c0, %gidx] : " << b210::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %scp32, %sca : i32\n"
      << "          spirv.Branch ^sc_odn\n"
      << "        ^sc_o64:\n"
      << "          %scv2 = spirv.CompositeConstruct %sca, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "          %scp64 = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %scp64, %scv2 : vector<2xi32>\n"
      << "          spirv.Branch ^sc_odn\n"
      << "        ^sc_odn:\n"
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
      << "@arg0_v2i, @arg0_v4i, @arg1_f32, @arg1_i16, @arg1_v2i, "
      << "@arg2_f32, @arg2_i16, @arg2_v2i, @arg2_v4f, @arg2_v4i";
  for (std::size_t i = 0U; i < 9U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNELS #5 & #6 (182 & 183): `metaflux_general_maxpool1d_{fwd,bwd}`
//   8 params = 3 SSBO + 5 PushConstant (20 B), 0 B LDS, 16 SG/SIMD, 0 spills!
//   bit7=0x80: k=2,s=2,p=0,d=1 (0 loops, 16B v4f/v4i coalesced, unified raw 16b bwd!)
//   bit8=0x100: k=3,s=1,p=1,d=1 (zero-LDS 4-elem/thread register sliding window!)
//   general: hoisted-dt arbitrary (k,s,p,d) & 32-bit L/oL (NO <1024 dim cap!).
// =============================================================================
std::string build_b210_maxpool1d_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b210::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b210::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b210::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b210::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b210::kSbV4I32 << "\n";
  if (!is_bwd) {
    out << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b210::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) : " << b210::kSbV4I32 << "\n"
        << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b210::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b210::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b210::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b210::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b210::kSbV4I32 << "\n";
  } else {
    out << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b210::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b210::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b210::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b210::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b210::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b210::kSbV4I32 << "\n";
  }
  for (std::size_t i = 3U; i < 8U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b210::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bv = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_hv = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_hl = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_hr = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_il = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c255 = spirv.Constant 255 : i32\n"
      << "    %c_lo16 = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant " << static_cast<std::int32_t>(0xFFFF0000U) << " : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_ninf_b = spirv.Constant -8388608 : i32\n"
      << "    %neg_inf = spirv.Bitcast %c_ninf_b : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %false_b = spirv.Constant false\n"
      << "    %true_b = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b210::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << b210::kSbI16 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b210::kSbV2I32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b210::kSbV4F32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b210::kSbV4I32 << "\n";
  if (!is_bwd) {
    out << "    %b1_v2i = spirv.mlir.addressof @arg1 : " << b210::kSbV2I32 << "\n"
        << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b210::kSbV4I32 << "\n"
        << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b210::kSbF32 << "\n"
        << "    %b2_i16 = spirv.mlir.addressof @arg2 : " << b210::kSbI16 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b210::kSbV2I32 << "\n"
        << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b210::kSbV4F32 << "\n"
        << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b210::kSbV4I32 << "\n";
  } else {
    out << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b210::kSbF32 << "\n"
        << "    %b1_i16 = spirv.mlir.addressof @arg1 : " << b210::kSbI16 << "\n"
        << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b210::kSbV2I32 << "\n"
        << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b210::kSbV4F32 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2 : " << b210::kSbV2I32 << "\n"
        << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b210::kSbV4I32 << "\n";
  }
  const char* const s_names[5] = {"flags", "NC", "L", "oL", "pack_kspd"};
  for (std::size_t si = 0U; si < 5U; ++si) {
    const std::size_t ai = 3U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << b210::kSbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b210::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %wi_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %wi_b = spirv.BitwiseAnd %wi_sh, %c1 : i32\n"
      << "    %write_idx = spirv.INotEqual %wi_b, %c0 : i32\n"
      << "    %f2_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %f2_b = spirv.BitwiseAnd %f2_sh, %c1 : i32\n"
      << "    %fast_k2 = spirv.INotEqual %f2_b, %c0 : i32\n"
      << "    %f3_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %f3_b = spirv.BitwiseAnd %f3_sh, %c1 : i32\n"
      << "    %fast_k3 = spirv.INotEqual %f3_b, %c0 : i32\n"
      << "    %K = spirv.BitwiseAnd %pack_kspd, %c255 : i32\n"
      << "    %s_sh = spirv.ShiftRightLogical %pack_kspd, %c8 : i32, i32\n"
      << "    %S = spirv.BitwiseAnd %s_sh, %c255 : i32\n"
      << "    %p_sh = spirv.ShiftRightLogical %pack_kspd, %c16 : i32, i32\n"
      << "    %P = spirv.BitwiseAnd %p_sh, %c255 : i32\n"
      << "    %d_sh = spirv.ShiftRightLogical %pack_kspd, %c24 : i32, i32\n"
      << "    %D = spirv.BitwiseAnd %d_sh, %c255 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %fast_k2, ^path_k2, ^path_nk2\n";

  // Helper: exact PyTorch 2-tap max (a@ia, b@ib) -> (ov, oi); first-NaN & smallest-index wins!
  auto emit_max2 = [&](const std::string& t, const std::string& a, const std::string& ia,
                       const std::string& b, const std::string& ib, const std::string& ov,
                       const std::string& oi) {
    out << "            %an_" << t << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
        << "            %nan_" << t << " = spirv.LogicalNot %an_" << t << " : i1\n"
        << "            %bn_" << t << " = spirv.FUnordNotEqual " << b << ", " << b << " : f32\n"
        << "            %gt_" << t << " = spirv.FOrdGreaterThan " << b << ", " << a << " : f32\n"
        << "            %or_" << t << " = spirv.LogicalOr %bn_" << t << ", %gt_" << t << " : i1\n"
        << "            %tb_" << t << " = spirv.LogicalAnd %nan_" << t << ", %or_" << t << " : i1\n"
        << "            " << ov << " = spirv.Select %tb_" << t << ", " << b << ", " << a
        << " : i1, f32\n"
        << "            " << oi << " = spirv.Select %tb_" << t << ", " << ib << ", " << ia
        << " : i1, i32\n";
  };

  if (!is_bwd) {
    // =========================================================================
    // FORWARD: fast_k2 (k=2,s=2,p=0,d=1,L==2*oL,oL%4==0)
    // =========================================================================
    out << "    ^path_k2:\n"
        << "      %k2_oq = spirv.ShiftRightLogical %oL, %c2 : i32, i32\n"
        << "      %k2_tot = spirv.IMul %NC, %k2_oq : i32\n"
        << "      %k2_ok = spirv.ULessThan %gidx, %k2_tot : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %k2_ok, ^k2_go, ^k2_dn\n"
        << "      ^k2_go:\n"
        << "        %k2_oqz = spirv.IEqual %k2_oq, %c0 : i32\n"
        << "        %k2_oqs = spirv.Select %k2_oqz, %c1, %k2_oq : i1, i32\n"
        << "        %k2_olq = spirv.UMod %gidx, %k2_oqs : i32\n"
        << "        %k2_ol0 = spirv.ShiftLeftLogical %k2_olq, %c2 : i32, i32\n"
        << "        %k2_il0 = spirv.ShiftLeftLogical %k2_ol0, %c1 : i32, i32\n"
        << "        %k2_g2 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
        << "        %k2_g2p = spirv.IAdd %k2_g2, %c1 : i32\n";
    for (int i = 0; i < 8; ++i) {
      out << "        %k2_i" << i << " = spirv.IAdd %k2_il0, %c" << i << " : i32\n";
    }
    auto emit_k2_fwd_dt = [&](const std::string& pfx, int dt_mode) {
      if (dt_mode == 0) {
        b210::emit_load4_f32_dt(out, pfx + "_a", 0, "%b2_v4f", "%b2_v2i", "%k2_g2",
                                "%x0_" + pfx, "%x1_" + pfx, "%x2_" + pfx, "%x3_" + pfx);
        b210::emit_load4_f32_dt(out, pfx + "_b", 0, "%b2_v4f", "%b2_v2i", "%k2_g2p",
                                "%x4_" + pfx, "%x5_" + pfx, "%x6_" + pfx, "%x7_" + pfx);
      } else {
        out << "        %p8_" << pfx << " = spirv.AccessChain %b2_v4i[%c0, %gidx] : "
            << b210::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "        %v8_" << pfx << " = spirv.Load \"StorageBuffer\" %p8_" << pfx
            << " : vector<4xi32>\n"
            << "        %w0_" << pfx << " = spirv.CompositeExtract %v8_" << pfx
            << "[0 : i32] : vector<4xi32>\n"
            << "        %w1_" << pfx << " = spirv.CompositeExtract %v8_" << pfx
            << "[1 : i32] : vector<4xi32>\n"
            << "        %w2_" << pfx << " = spirv.CompositeExtract %v8_" << pfx
            << "[2 : i32] : vector<4xi32>\n"
            << "        %w3_" << pfx << " = spirv.CompositeExtract %v8_" << pfx
            << "[3 : i32] : vector<4xi32>\n"
            << "        %va_" << pfx << " = spirv.CompositeConstruct %w0_" << pfx << ", %w1_" << pfx
            << " : (i32, i32) -> vector<2xi32>\n"
            << "        %vb_" << pfx << " = spirv.CompositeConstruct %w2_" << pfx << ", %w3_" << pfx
            << " : (i32, i32) -> vector<2xi32>\n";
        b210::emit_unpack_v2i_4f_dt(out, pfx + "_a", dt_mode, "%va_" + pfx, "%x0_" + pfx,
                                    "%x1_" + pfx, "%x2_" + pfx, "%x3_" + pfx);
        b210::emit_unpack_v2i_4f_dt(out, pfx + "_b", dt_mode, "%vb_" + pfx, "%x4_" + pfx,
                                    "%x5_" + pfx, "%x6_" + pfx, "%x7_" + pfx);
      }
      for (int q = 0; q < 4; ++q) {
        const std::string qs = pfx + "_" + std::to_string(q);
        emit_max2(qs, "%x" + std::to_string(2 * q) + "_" + pfx, "%k2_i" + std::to_string(2 * q),
                  "%x" + std::to_string(2 * q + 1) + "_" + pfx, "%k2_i" + std::to_string(2 * q + 1),
                  "%mv" + std::to_string(q) + "_" + pfx, "%mi" + std::to_string(q) + "_" + pfx);
      }
      b210::emit_store4_f32_dt(out, pfx + "_st", dt_mode, "%b0_v4f", "%b0_v2i", "%gidx",
                               "%mv0_" + pfx, "%mv1_" + pfx, "%mv2_" + pfx, "%mv3_" + pfx);
      out << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %write_idx, ^wi_" << pfx << ", ^wid_" << pfx << "\n"
          << "        ^wi_" << pfx << ":\n"
          << "          %ia_" << pfx << " = spirv.CompositeConstruct %mi0_" << pfx << ", %c0, %mi1_"
          << pfx << ", %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "          %ib_" << pfx << " = spirv.CompositeConstruct %mi2_" << pfx << ", %c0, %mi3_"
          << pfx << ", %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "          %pa_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %k2_g2] : "
          << b210::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "          %pb_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %k2_g2p] : "
          << b210::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "          spirv.Store \"StorageBuffer\" %pa_" << pfx << ", %ia_" << pfx
          << " : vector<4xi32>\n"
          << "          spirv.Store \"StorageBuffer\" %pb_" << pfx << ", %ib_" << pfx
          << " : vector<4xi32>\n"
          << "          spirv.Branch ^wid_" << pfx << "\n"
          << "        ^wid_" << pfx << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    };
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^k2f, ^k2h\n"
        << "        ^k2f:\n";
    emit_k2_fwd_dt("k2f", 0);
    out << "          spirv.Branch ^k2_dtd\n"
        << "        ^k2h:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^k2b, ^k2fp16\n"
        << "          ^k2b:\n";
    emit_k2_fwd_dt("k2b", 1);
    out << "            spirv.Branch ^k2_hd\n"
        << "          ^k2fp16:\n";
    emit_k2_fwd_dt("k2h", 2);
    out << "            spirv.Branch ^k2_hd\n"
        << "          ^k2_hd:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^k2_dtd\n"
        << "        ^k2_dtd:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^k2_dn\n"
        << "      ^k2_dn:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n"
        << "      spirv.Branch ^all_done\n"
        << "    ^path_nk2:\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %fast_k3, ^path_k3, ^path_gen\n"
        // =====================================================================
        // FORWARD: fast_k3 (k=3,s=1,p=1,d=1,L==oL,L%4==0: 4-elem sliding window)
        // =====================================================================
        << "      ^path_k3:\n"
        << "        %k3_lq = spirv.ShiftRightLogical %L, %c2 : i32, i32\n"
        << "        %k3_tot = spirv.IMul %NC, %k3_lq : i32\n"
        << "        %k3_ok = spirv.ULessThan %gidx, %k3_tot : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %k3_ok, ^k3_go, ^k3_dn\n"
        << "        ^k3_go:\n"
        << "          %k3_lqz = spirv.IEqual %k3_lq, %c0 : i32\n"
        << "          %k3_lqs = spirv.Select %k3_lqz, %c1, %k3_lq : i1, i32\n"
        << "          %k3_nc = spirv.UDiv %gidx, %k3_lqs : i32\n"
        << "          %k3_lq_i = spirv.UMod %gidx, %k3_lqs : i32\n"
        << "          %k3_l0 = spirv.ShiftLeftLogical %k3_lq_i, %c2 : i32, i32\n"
        << "          %k3_l1 = spirv.IAdd %k3_l0, %c1 : i32\n"
        << "          %k3_l2 = spirv.IAdd %k3_l0, %c2 : i32\n"
        << "          %k3_l3 = spirv.IAdd %k3_l0, %c3 : i32\n"
        << "          %k3_lm1 = spirv.ISub %k3_l0, %c1 : i32\n"
        << "          %k3_lp4 = spirv.IAdd %k3_l0, %c4 : i32\n"
        << "          %k3_hasl = spirv.UGreaterThan %k3_l0, %c0 : i32\n"
        << "          %k3_hasr = spirv.ULessThan %k3_lp4, %L : i32\n"
        << "          %k3_rb = spirv.IMul %k3_nc, %L : i32\n"
        << "          %k3_g2 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
        << "          %k3_g2p = spirv.IAdd %k3_g2, %c1 : i32\n";
    auto emit_k3_fwd_dt = [&](const std::string& pfx, int dt_mode) {
      b210::emit_load4_f32_dt(out, pfx + "_m", dt_mode, "%b2_v4f", "%b2_v2i", "%gidx",
                              "%x0_" + pfx, "%x1_" + pfx, "%x2_" + pfx, "%x3_" + pfx);
      out << "          spirv.Store \"Function\" %v_hl, %neg_inf : f32\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %k3_hasl, ^hl_" << pfx << ", ^hld_" << pfx << "\n"
          << "          ^hl_" << pfx << ":\n"
          << "            %li_" << pfx << " = spirv.IAdd %k3_rb, %k3_lm1 : i32\n";
      b210::emit_load_f32_dt(out, pfx + "_l", dt_mode, "%b2_f32", "%b2_i16", "%li_" + pfx,
                             "%lv_" + pfx);
      out << "            spirv.Store \"Function\" %v_hl, %lv_" << pfx << " : f32\n"
          << "            spirv.Branch ^hld_" << pfx << "\n"
          << "          ^hld_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          spirv.Store \"Function\" %v_hr, %neg_inf : f32\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %k3_hasr, ^hr_" << pfx << ", ^hrd_" << pfx << "\n"
          << "          ^hr_" << pfx << ":\n"
          << "            %ri_" << pfx << " = spirv.IAdd %k3_rb, %k3_lp4 : i32\n";
      b210::emit_load_f32_dt(out, pfx + "_r", dt_mode, "%b2_f32", "%b2_i16", "%ri_" + pfx,
                             "%rv_" + pfx);
      out << "            spirv.Store \"Function\" %v_hr, %rv_" << pfx << " : f32\n"
          << "            spirv.Branch ^hrd_" << pfx << "\n"
          << "          ^hrd_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %xL_" << pfx << " = spirv.Load \"Function\" %v_hl : f32\n"
          << "          %xR_" << pfx << " = spirv.Load \"Function\" %v_hr : f32\n";
      // Elem 0: if hasL -> max(xL@lm1, x0@l0, x1@l1), else max(x0@l0, x1@l1) (exact -Inf border!)
      emit_max2(pfx + "_0a", "%xL_" + pfx, "%k3_lm1", "%x0_" + pfx, "%k3_l0", "%m0a_" + pfx,
                "%i0a_" + pfx);
      out << "          %m0s_" << pfx << " = spirv.Select %k3_hasl, %m0a_" << pfx << ", %x0_" << pfx
          << " : i1, f32\n"
          << "          %i0s_" << pfx << " = spirv.Select %k3_hasl, %i0a_" << pfx
          << ", %k3_l0 : i1, i32\n";
      emit_max2(pfx + "_0b", "%m0s_" + pfx, "%i0s_" + pfx, "%x1_" + pfx, "%k3_l1", "%mv0_" + pfx,
                "%mi0_" + pfx);
      // Elem 1: max(x0@l0, x1@l1, x2@l2)
      emit_max2(pfx + "_1a", "%x0_" + pfx, "%k3_l0", "%x1_" + pfx, "%k3_l1", "%m1a_" + pfx,
                "%i1a_" + pfx);
      emit_max2(pfx + "_1b", "%m1a_" + pfx, "%i1a_" + pfx, "%x2_" + pfx, "%k3_l2", "%mv1_" + pfx,
                "%mi1_" + pfx);
      // Elem 2: max(x1@l1, x2@l2, x3@l3)
      emit_max2(pfx + "_2a", "%x1_" + pfx, "%k3_l1", "%x2_" + pfx, "%k3_l2", "%m2a_" + pfx,
                "%i2a_" + pfx);
      emit_max2(pfx + "_2b", "%m2a_" + pfx, "%i2a_" + pfx, "%x3_" + pfx, "%k3_l3", "%mv2_" + pfx,
                "%mi2_" + pfx);
      // Elem 3: max(x2@l2, x3@l3), then if hasR -> max(..., xR@lp4) (exact -Inf border!)
      emit_max2(pfx + "_3a", "%x2_" + pfx, "%k3_l2", "%x3_" + pfx, "%k3_l3", "%m3a_" + pfx,
                "%i3a_" + pfx);
      emit_max2(pfx + "_3b", "%m3a_" + pfx, "%i3a_" + pfx, "%xR_" + pfx, "%k3_lp4", "%m3b_" + pfx,
                "%i3b_" + pfx);
      out << "          %mv3_" << pfx << " = spirv.Select %k3_hasr, %m3b_" << pfx << ", %m3a_"
          << pfx << " : i1, f32\n"
          << "          %mi3_" << pfx << " = spirv.Select %k3_hasr, %i3b_" << pfx << ", %i3a_"
          << pfx << " : i1, i32\n";
      b210::emit_store4_f32_dt(out, pfx + "_st", dt_mode, "%b0_v4f", "%b0_v2i", "%gidx",
                               "%mv0_" + pfx, "%mv1_" + pfx, "%mv2_" + pfx, "%mv3_" + pfx);
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %write_idx, ^wi_" << pfx << ", ^wid_" << pfx
          << "\n"
          << "          ^wi_" << pfx << ":\n"
          << "            %ia_" << pfx << " = spirv.CompositeConstruct %mi0_" << pfx
          << ", %c0, %mi1_" << pfx << ", %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "            %ib_" << pfx << " = spirv.CompositeConstruct %mi2_" << pfx
          << ", %c0, %mi3_" << pfx << ", %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "            %pa_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %k3_g2] : "
          << b210::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            %pb_" << pfx << " = spirv.AccessChain %b1_v4i[%c0, %k3_g2p] : "
          << b210::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %pa_" << pfx << ", %ia_" << pfx
          << " : vector<4xi32>\n"
          << "            spirv.Store \"StorageBuffer\" %pb_" << pfx << ", %ib_" << pfx
          << " : vector<4xi32>\n"
          << "            spirv.Branch ^wid_" << pfx << "\n"
          << "          ^wid_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^k3f, ^k3h\n"
        << "          ^k3f:\n";
    emit_k3_fwd_dt("k3f", 0);
    out << "            spirv.Branch ^k3_dtd\n"
        << "          ^k3h:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^k3b, ^k3fp16\n"
        << "            ^k3b:\n";
    emit_k3_fwd_dt("k3b", 1);
    out << "              spirv.Branch ^k3_hd\n"
        << "            ^k3fp16:\n";
    emit_k3_fwd_dt("k3h", 2);
    out << "              spirv.Branch ^k3_hd\n"
        << "            ^k3_hd:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^k3_dtd\n"
        << "          ^k3_dtd:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^k3_dn\n"
        << "        ^k3_dn:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^nk2_dn\n"
        // =====================================================================
        // FORWARD: General arbitrary (k, s, p, d) & arbitrary 32-bit L, oL
        // =====================================================================
        << "      ^path_gen:\n"
        << "        %gn_tot = spirv.IMul %NC, %oL : i32\n"
        << "        %gn_ok = spirv.ULessThan %gidx, %gn_tot : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %gn_ok, ^gn_go, ^gn_dn\n"
        << "        ^gn_go:\n"
        << "          %olz = spirv.IEqual %oL, %c0 : i32\n"
        << "          %ols = spirv.Select %olz, %c1, %oL : i1, i32\n"
        << "          %gn_nc = spirv.UDiv %gidx, %ols : i32\n"
        << "          %gn_ol = spirv.UMod %gidx, %ols : i32\n"
        << "          %gn_rb = spirv.IMul %gn_nc, %L : i32\n"
        << "          %gn_st0 = spirv.IMul %gn_ol, %S : i32\n"
        << "          %gn_st = spirv.ISub %gn_st0, %P : i32\n";
    auto emit_gen_fwd_dt = [&](const std::string& pfx, int dt_mode) {
      out << "          spirv.Store \"Function\" %v_bv, %neg_inf : f32\n"
          << "          spirv.Store \"Function\" %v_bi, %c0 : i32\n"
          << "          spirv.Store \"Function\" %v_hv, %false_b : i1\n"
          << "          spirv.Store \"Function\" %v_k, %c0 : i32\n"
          << "          spirv.mlir.loop {\n"
          << "            spirv.Branch ^gh_" << pfx << "\n"
          << "          ^gh_" << pfx << ":\n"
          << "            %gk_" << pfx << " = spirv.Load \"Function\" %v_k : i32\n"
          << "            %gc_" << pfx << " = spirv.ULessThan %gk_" << pfx << ", %K : i32\n"
          << "            spirv.BranchConditional %gc_" << pfx << ", ^gb_" << pfx << ", ^ge_" << pfx
          << "\n"
          << "          ^gb_" << pfx << ":\n"
          << "            %kd_" << pfx << " = spirv.IMul %gk_" << pfx << ", %D : i32\n"
          << "            %il_" << pfx << " = spirv.IAdd %gn_st, %kd_" << pfx << " : i32\n"
          << "            %inb_" << pfx << " = spirv.ULessThan %il_" << pfx << ", %L : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %inb_" << pfx << ", ^gi_" << pfx << ", ^gid_"
          << pfx << "\n"
          << "            ^gi_" << pfx << ":\n"
          << "              %si_" << pfx << " = spirv.IAdd %gn_rb, %il_" << pfx << " : i32\n";
      b210::emit_load_f32_dt(out, pfx + "_t", dt_mode, "%b2_f32", "%b2_i16", "%si_" + pfx,
                             "%tv_" + pfx);
      out << "              %hv_" << pfx << " = spirv.Load \"Function\" %v_hv : i1\n"
          << "              %bv_" << pfx << " = spirv.Load \"Function\" %v_bv : f32\n"
          << "              %bi_" << pfx << " = spirv.Load \"Function\" %v_bi : i32\n"
          << "              %nhv_" << pfx << " = spirv.LogicalNot %hv_" << pfx << " : i1\n"
          << "              %bn_" << pfx << " = spirv.FUnordNotEqual %bv_" << pfx << ", %bv_" << pfx
          << " : f32\n"
          << "              %nbn_" << pfx << " = spirv.LogicalNot %bn_" << pfx << " : i1\n"
          << "              %tn_" << pfx << " = spirv.FUnordNotEqual %tv_" << pfx << ", %tv_" << pfx
          << " : f32\n"
          << "              %gt_" << pfx << " = spirv.FOrdGreaterThan %tv_" << pfx << ", %bv_" << pfx
          << " : f32\n"
          << "              %or_" << pfx << " = spirv.LogicalOr %tn_" << pfx << ", %gt_" << pfx
          << " : i1\n"
          << "              %bt_" << pfx << " = spirv.LogicalAnd %nbn_" << pfx << ", %or_" << pfx
          << " : i1\n"
          << "              %tk_" << pfx << " = spirv.LogicalOr %nhv_" << pfx << ", %bt_" << pfx
          << " : i1\n"
          << "              %nbv_" << pfx << " = spirv.Select %tk_" << pfx << ", %tv_" << pfx
          << ", %bv_" << pfx << " : i1, f32\n"
          << "              %nbi_" << pfx << " = spirv.Select %tk_" << pfx << ", %il_" << pfx
          << ", %bi_" << pfx << " : i1, i32\n"
          << "              spirv.Store \"Function\" %v_bv, %nbv_" << pfx << " : f32\n"
          << "              spirv.Store \"Function\" %v_bi, %nbi_" << pfx << " : i32\n"
          << "              spirv.Store \"Function\" %v_hv, %true_b : i1\n"
          << "              spirv.Branch ^gid_" << pfx << "\n"
          << "            ^gid_" << pfx << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %gkn_" << pfx << " = spirv.IAdd %gk_" << pfx << ", %c1 : i32\n"
          << "            spirv.Store \"Function\" %v_k, %gkn_" << pfx << " : i32\n"
          << "            spirv.Branch ^gh_" << pfx << "\n"
          << "          ^ge_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %fbv_" << pfx << " = spirv.Load \"Function\" %v_bv : f32\n"
          << "          %fbi_" << pfx << " = spirv.Load \"Function\" %v_bi : i32\n";
      b210::emit_store_f32_dt(out, pfx + "_st", dt_mode, "%b0_f32", "%b0_i16", "%gidx",
                              "%fbv_" + pfx);
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %write_idx, ^gwi_" << pfx << ", ^gwid_" << pfx
          << "\n"
          << "          ^gwi_" << pfx << ":\n"
          << "            %iv2_" << pfx << " = spirv.CompositeConstruct %fbi_" << pfx
          << ", %c0 : (i32, i32) -> vector<2xi32>\n"
          << "            %ip_" << pfx << " = spirv.AccessChain %b1_v2i[%c0, %gidx] : "
          << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %ip_" << pfx << ", %iv2_" << pfx
          << " : vector<2xi32>\n"
          << "            spirv.Branch ^gwid_" << pfx << "\n"
          << "          ^gwid_" << pfx << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gnf, ^gnh\n"
        << "          ^gnf:\n";
    emit_gen_fwd_dt("gnf", 0);
    out << "            spirv.Branch ^gn_dtd\n"
        << "          ^gnh:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^gnb, ^gnfp16\n"
        << "            ^gnb:\n";
    emit_gen_fwd_dt("gnb", 1);
    out << "              spirv.Branch ^gn_hd\n"
        << "            ^gnfp16:\n";
    emit_gen_fwd_dt("gnh", 2);
    out << "              spirv.Branch ^gn_hd\n"
        << "            ^gn_hd:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gn_dtd\n"
        << "          ^gn_dtd:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^gn_dn\n"
        << "        ^gn_dn:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^nk2_dn\n"
        << "      ^nk2_dn:\n"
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
        << "@arg0_f32, @arg0_v2i, @arg0_v4f, @arg0_v4i, @arg1_v4i, "
        << "@arg2_f32, @arg2_v2i, @arg2_v4f, @arg2_v4i";
    for (std::size_t i = 0U; i < 8U; ++i) {
      out << ", @arg" << i;
    }
    out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
        << "}\n";
    return out.str();
  }

  // ===========================================================================
  // BACKWARD: 0-atomic deterministic MaxPool1d backward!
  //   fast_k2 (bit7): disjoint 2-tap windows, 4 outputs -> 8 inputs/thread,
  //                   ZERO loops, unified raw 16b copy (0 float conversion!)
  //   fast_k3 (bit8): 4-input register sliding window (k=3,s=1,p=1,d=1,L==oL,L%4==0)
  //   general: hoisted-dt inverse gather over exact overlapping [ol_s, ol_e]
  // ===========================================================================
  out << "    ^path_k2:\n"
      << "      %k2_oq = spirv.ShiftRightLogical %oL, %c2 : i32, i32\n"
      << "      %k2_tot = spirv.IMul %NC, %k2_oq : i32\n"
      << "      %k2_ok = spirv.ULessThan %gidx, %k2_tot : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %k2_ok, ^k2_go, ^k2_dn\n"
      << "      ^k2_go:\n"
      << "        %k2_oqz = spirv.IEqual %k2_oq, %c0 : i32\n"
      << "        %k2_oqs = spirv.Select %k2_oqz, %c1, %k2_oq : i1, i32\n"
      << "        %k2_olq = spirv.UMod %gidx, %k2_oqs : i32\n"
      << "        %k2_ol0 = spirv.ShiftLeftLogical %k2_olq, %c2 : i32, i32\n"
      << "        %k2_il0 = spirv.ShiftLeftLogical %k2_ol0, %c1 : i32, i32\n"
      << "        %k2_g2 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "        %k2_g2p = spirv.IAdd %k2_g2, %c1 : i32\n"
      << "        %k2_ipa = spirv.AccessChain %b2_v4i[%c0, %k2_g2] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "        %k2_ipb = spirv.AccessChain %b2_v4i[%c0, %k2_g2p] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "        %k2_iva = spirv.Load \"StorageBuffer\" %k2_ipa : vector<4xi32>\n"
      << "        %k2_ivb = spirv.Load \"StorageBuffer\" %k2_ipb : vector<4xi32>\n";
  for (int q = 0; q < 4; ++q) {
    const char* iv = (q < 2) ? "%k2_iva" : "%k2_ivb";
    const int el = (q & 1) * 2;
    out << "        %il_" << q << " = spirv.CompositeExtract " << iv << "[" << el
        << " : i32] : vector<4xi32>\n"
        << "        %ih_" << q << " = spirv.CompositeExtract " << iv << "[" << (el + 1)
        << " : i32] : vector<4xi32>\n"
        << "        %hz_" << q << " = spirv.IEqual %ih_" << q << ", %c0 : i32\n"
        << "        %t0_" << q << " = spirv.IAdd %k2_il0, %c" << (2 * q) << " : i32\n"
        << "        %t1_" << q << " = spirv.IAdd %k2_il0, %c" << (2 * q + 1) << " : i32\n"
        << "        %e0_" << q << " = spirv.IEqual %il_" << q << ", %t0_" << q << " : i32\n"
        << "        %e1_" << q << " = spirv.IEqual %il_" << q << ", %t1_" << q << " : i32\n"
        << "        %m0_" << q << " = spirv.LogicalAnd %hz_" << q << ", %e0_" << q << " : i1\n"
        << "        %m1_" << q << " = spirv.LogicalAnd %hz_" << q << ", %e1_" << q << " : i1\n";
  }
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^k2bf, ^k2bh\n"
      << "        ^k2bf:\n"
      << "          %k2_gp = spirv.AccessChain %b1_v4f[%c0, %gidx] : " << b210::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %k2_gv = spirv.Load \"StorageBuffer\" %k2_gp : vector<4xf32>\n";
  for (int q = 0; q < 4; ++q) {
    out << "          %g_" << q << " = spirv.CompositeExtract %k2_gv[" << q
        << " : i32] : vector<4xf32>\n"
        << "          %o" << (2 * q) << " = spirv.Select %m0_" << q << ", %g_" << q
        << ", %z_f : i1, f32\n"
        << "          %o" << (2 * q + 1) << " = spirv.Select %m1_" << q << ", %g_" << q
        << ", %z_f : i1, f32\n";
  }
  out << "          %ov_a = spirv.CompositeConstruct %o0, %o1, %o2, %o3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "          %ov_b = spirv.CompositeConstruct %o4, %o5, %o6, %o7 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "          %op_a = spirv.AccessChain %b0_v4f[%c0, %k2_g2] : " << b210::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %op_b = spirv.AccessChain %b0_v4f[%c0, %k2_g2p] : " << b210::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %op_a, %ov_a : vector<4xf32>\n"
      << "          spirv.Store \"StorageBuffer\" %op_b, %ov_b : vector<4xf32>\n"
      << "          spirv.Branch ^k2b_d\n"
      // Unified raw 16b (bf16 & f16 identical: 0 float conversion, 1x 16B v4i store!)
      << "        ^k2bh:\n"
      << "          %k2_hp = spirv.AccessChain %b1_v2i[%c0, %gidx] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          %k2_hv = spirv.Load \"StorageBuffer\" %k2_hp : vector<2xi32>\n"
      << "          %hw0 = spirv.CompositeExtract %k2_hv[0 : i32] : vector<2xi32>\n"
      << "          %hw1 = spirv.CompositeExtract %k2_hv[1 : i32] : vector<2xi32>\n"
      << "          %u0 = spirv.BitwiseAnd %hw0, %c_lo16 : i32\n"
      << "          %u1 = spirv.ShiftRightLogical %hw0, %c16 : i32, i32\n"
      << "          %u2 = spirv.BitwiseAnd %hw1, %c_lo16 : i32\n"
      << "          %u3 = spirv.ShiftRightLogical %hw1, %c16 : i32, i32\n";
  for (int q = 0; q < 4; ++q) {
    out << "          %hlo_" << q << " = spirv.Select %m0_" << q << ", %u" << q << ", %c0 : i1, i32\n"
        << "          %hhi0_" << q << " = spirv.Select %m1_" << q << ", %u" << q
        << ", %c0 : i1, i32\n"
        << "          %hhi_" << q << " = spirv.ShiftLeftLogical %hhi0_" << q
        << ", %c16 : i32, i32\n"
        << "          %pw_" << q << " = spirv.BitwiseOr %hlo_" << q << ", %hhi_" << q << " : i32\n";
  }
  out << "          %hv4 = spirv.CompositeConstruct %pw_0, %pw_1, %pw_2, %pw_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %hop = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %hop, %hv4 : vector<4xi32>\n"
      << "          spirv.Branch ^k2b_d\n"
      << "        ^k2b_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^k2_dn\n"
      << "      ^k2_dn:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^path_nk2:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fast_k3, ^path_k3, ^path_gen\n"
      // =======================================================================
      // BACKWARD: fast_k3 (k=3,s=1,p=1,d=1,L==oL,L%4==0: 4-input sliding window)
      // =======================================================================
      << "      ^path_k3:\n"
      << "        %k3_lq = spirv.ShiftRightLogical %L, %c2 : i32, i32\n"
      << "        %k3_tot = spirv.IMul %NC, %k3_lq : i32\n"
      << "        %k3_ok = spirv.ULessThan %gidx, %k3_tot : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %k3_ok, ^k3_go, ^k3_dn\n"
      << "        ^k3_go:\n"
      << "          %k3_lqz = spirv.IEqual %k3_lq, %c0 : i32\n"
      << "          %k3_lqs = spirv.Select %k3_lqz, %c1, %k3_lq : i1, i32\n"
      << "          %k3_nc = spirv.UDiv %gidx, %k3_lqs : i32\n"
      << "          %k3_lqi = spirv.UMod %gidx, %k3_lqs : i32\n"
      << "          %k3_l0 = spirv.ShiftLeftLogical %k3_lqi, %c2 : i32, i32\n"
      << "          %k3_l1 = spirv.IAdd %k3_l0, %c1 : i32\n"
      << "          %k3_l2 = spirv.IAdd %k3_l0, %c2 : i32\n"
      << "          %k3_l3 = spirv.IAdd %k3_l0, %c3 : i32\n"
      << "          %k3_lm1 = spirv.ISub %k3_l0, %c1 : i32\n"
      << "          %k3_lp4 = spirv.IAdd %k3_l0, %c4 : i32\n"
      << "          %k3_hasl = spirv.UGreaterThan %k3_l0, %c0 : i32\n"
      << "          %k3_hasr = spirv.ULessThan %k3_lp4, %L : i32\n"
      << "          %k3_rb = spirv.IMul %k3_nc, %L : i32\n"
      << "          %k3_g2 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "          %k3_g2p = spirv.IAdd %k3_g2, %c1 : i32\n"
      << "          %k3_ipa = spirv.AccessChain %b2_v4i[%c0, %k3_g2] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %k3_ipb = spirv.AccessChain %b2_v4i[%c0, %k3_g2p] : " << b210::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %k3_iva = spirv.Load \"StorageBuffer\" %k3_ipa : vector<4xi32>\n"
      << "          %k3_ivb = spirv.Load \"StorageBuffer\" %k3_ipb : vector<4xi32>\n"
      << "          %k3_il0 = spirv.CompositeExtract %k3_iva[0 : i32] : vector<4xi32>\n"
      << "          %k3_ih0 = spirv.CompositeExtract %k3_iva[1 : i32] : vector<4xi32>\n"
      << "          %k3_il1 = spirv.CompositeExtract %k3_iva[2 : i32] : vector<4xi32>\n"
      << "          %k3_ih1 = spirv.CompositeExtract %k3_iva[3 : i32] : vector<4xi32>\n"
      << "          %k3_il2 = spirv.CompositeExtract %k3_ivb[0 : i32] : vector<4xi32>\n"
      << "          %k3_ih2 = spirv.CompositeExtract %k3_ivb[1 : i32] : vector<4xi32>\n"
      << "          %k3_il3 = spirv.CompositeExtract %k3_ivb[2 : i32] : vector<4xi32>\n"
      << "          %k3_ih3 = spirv.CompositeExtract %k3_ivb[3 : i32] : vector<4xi32>\n"
      // Load left/right halo indices (default hi=1 so they never match when OOB!)
      << "          spirv.Store \"Function\" %v_il, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_ih, %c1 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %k3_hasl, ^k3_ihl, ^k3_ihld\n"
      << "          ^k3_ihl:\n"
      << "            %k3_li = spirv.IAdd %k3_rb, %k3_lm1 : i32\n"
      << "            %k3_lip = spirv.AccessChain %b2_v2i[%c0, %k3_li] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            %k3_liv = spirv.Load \"StorageBuffer\" %k3_lip : vector<2xi32>\n"
      << "            %k3_lil = spirv.CompositeExtract %k3_liv[0 : i32] : vector<2xi32>\n"
      << "            %k3_lih = spirv.CompositeExtract %k3_liv[1 : i32] : vector<2xi32>\n"
      << "            spirv.Store \"Function\" %v_il, %k3_lil : i32\n"
      << "            spirv.Store \"Function\" %v_ih, %k3_lih : i32\n"
      << "            spirv.Branch ^k3_ihld\n"
      << "          ^k3_ihld:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %k3_ilL = spirv.Load \"Function\" %v_il : i32\n"
      << "          %k3_ihL = spirv.Load \"Function\" %v_ih : i32\n"
      << "          spirv.Store \"Function\" %v_il, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_ih, %c1 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %k3_hasr, ^k3_ihr, ^k3_ihrd\n"
      << "          ^k3_ihr:\n"
      << "            %k3_ri = spirv.IAdd %k3_rb, %k3_lp4 : i32\n"
      << "            %k3_rip = spirv.AccessChain %b2_v2i[%c0, %k3_ri] : " << b210::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            %k3_riv = spirv.Load \"StorageBuffer\" %k3_rip : vector<2xi32>\n"
      << "            %k3_ril = spirv.CompositeExtract %k3_riv[0 : i32] : vector<2xi32>\n"
      << "            %k3_rih = spirv.CompositeExtract %k3_riv[1 : i32] : vector<2xi32>\n"
      << "            spirv.Store \"Function\" %v_il, %k3_ril : i32\n"
      << "            spirv.Store \"Function\" %v_ih, %k3_rih : i32\n"
      << "            spirv.Branch ^k3_ihrd\n"
      << "          ^k3_ihrd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %k3_ilR = spirv.Load \"Function\" %v_il : i32\n"
      << "          %k3_ihR = spirv.Load \"Function\" %v_ih : i32\n";
  // Precompute all 12 match flags for the 4 inputs (3 neighbors each: L/0/1, 0/1/2, 1/2/3, 2/3/R)
  const char* nb_il[6] = {"%k3_ilL", "%k3_il0", "%k3_il1", "%k3_il2", "%k3_il3", "%k3_ilR"};
  const char* nb_ih[6] = {"%k3_ihL", "%k3_ih0", "%k3_ih1", "%k3_ih2", "%k3_ih3", "%k3_ihR"};
  for (int q = 0; q < 4; ++q) {
    for (int t = 0; t < 3; ++t) {
      const std::string qt = std::to_string(q) + std::to_string(t);
      out << "          %k3hz_" << qt << " = spirv.IEqual " << nb_ih[q + t] << ", %c0 : i32\n"
          << "          %k3eq_" << qt << " = spirv.IEqual " << nb_il[q + t] << ", %k3_l" << q
          << " : i32\n"
          << "          %k3mt_" << qt << " = spirv.LogicalAnd %k3hz_" << qt << ", %k3eq_" << qt
          << " : i1\n";
    }
  }
  auto emit_k3_bwd_dt = [&](const std::string& pfx, int dt_mode) {
    b210::emit_load4_f32_dt(out, pfx + "_g", dt_mode, "%b1_v4f", "%b1_v2i", "%gidx",
                            "%g0_" + pfx, "%g1_" + pfx, "%g2_" + pfx, "%g3_" + pfx);
    out << "          spirv.Store \"Function\" %v_hl, %z_f : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %k3_hasl, ^gl_" << pfx << ", ^gld_" << pfx << "\n"
        << "          ^gl_" << pfx << ":\n"
        << "            %gli_" << pfx << " = spirv.IAdd %k3_rb, %k3_lm1 : i32\n";
    b210::emit_load_f32_dt(out, pfx + "_l", dt_mode, "%b1_f32", "%b1_i16", "%gli_" + pfx,
                           "%glv_" + pfx);
    out << "            spirv.Store \"Function\" %v_hl, %glv_" << pfx << " : f32\n"
        << "            spirv.Branch ^gld_" << pfx << "\n"
        << "          ^gld_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Store \"Function\" %v_hr, %z_f : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %k3_hasr, ^gr_" << pfx << ", ^grd_" << pfx << "\n"
        << "          ^gr_" << pfx << ":\n"
        << "            %gri_" << pfx << " = spirv.IAdd %k3_rb, %k3_lp4 : i32\n";
    b210::emit_load_f32_dt(out, pfx + "_r", dt_mode, "%b1_f32", "%b1_i16", "%gri_" + pfx,
                           "%grv_" + pfx);
    out << "            spirv.Store \"Function\" %v_hr, %grv_" << pfx << " : f32\n"
        << "            spirv.Branch ^grd_" << pfx << "\n"
        << "          ^grd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %gL_" << pfx << " = spirv.Load \"Function\" %v_hl : f32\n"
        << "          %gR_" << pfx << " = spirv.Load \"Function\" %v_hr : f32\n";
    const std::string gv[6] = {"%gL_" + pfx, "%g0_" + pfx, "%g1_" + pfx,
                               "%g2_" + pfx, "%g3_" + pfx, "%gR_" + pfx};
    for (int q = 0; q < 4; ++q) {
      out << "          %t0_" << pfx << "_" << q << " = spirv.Select %k3mt_" << q << "0, "
          << gv[q] << ", %z_f : i1, f32\n"
          << "          %t1_" << pfx << "_" << q << " = spirv.Select %k3mt_" << q << "1, "
          << gv[q + 1] << ", %z_f : i1, f32\n"
          << "          %t2_" << pfx << "_" << q << " = spirv.Select %k3mt_" << q << "2, "
          << gv[q + 2] << ", %z_f : i1, f32\n"
          << "          %s01_" << pfx << "_" << q << " = spirv.FAdd %t0_" << pfx << "_" << q
          << ", %t1_" << pfx << "_" << q << " : f32\n"
          << "          %ac_" << pfx << "_" << q << " = spirv.FAdd %s01_" << pfx << "_" << q
          << ", %t2_" << pfx << "_" << q << " : f32\n";
    }
    b210::emit_store4_f32_dt(out, pfx + "_st", dt_mode, "%b0_v4f", "%b0_v2i", "%gidx",
                             "%ac_" + pfx + "_0", "%ac_" + pfx + "_1", "%ac_" + pfx + "_2",
                             "%ac_" + pfx + "_3");
  };
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^k3bf, ^k3bh\n"
      << "          ^k3bf:\n";
  emit_k3_bwd_dt("k3bf", 0);
  out << "            spirv.Branch ^k3_dtd\n"
      << "          ^k3bh:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^k3bb, ^k3bfp16\n"
      << "            ^k3bb:\n";
  emit_k3_bwd_dt("k3bb", 1);
  out << "              spirv.Branch ^k3_hd\n"
      << "            ^k3bfp16:\n";
  emit_k3_bwd_dt("k3bh", 2);
  out << "              spirv.Branch ^k3_hd\n"
      << "            ^k3_hd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^k3_dtd\n"
      << "          ^k3_dtd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^k3_dn\n"
      << "        ^k3_dn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^nk2_dn\n"
      // =======================================================================
      // BACKWARD: General arbitrary (k, s, p, d) & arbitrary 32-bit L, oL
      //   Exact overlapping output window range:
      //     il + P >= ol * S  AND  il + P <= ol * S + (K - 1) * D
      //     => ol_s = max(0, ceil((il + P - (K-1)*D) / S)), ol_e = min(oL - 1, (il + P) / S)
      // =======================================================================
      << "      ^path_gen:\n"
      << "        %gn_tot = spirv.IMul %NC, %L : i32\n"
      << "        %gn_ok = spirv.ULessThan %gidx, %gn_tot : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %gn_ok, ^gn_go, ^gn_dn\n"
      << "        ^gn_go:\n"
      << "          %lz = spirv.IEqual %L, %c0 : i32\n"
      << "          %ls = spirv.Select %lz, %c1, %L : i1, i32\n"
      << "          %sz = spirv.IEqual %S, %c0 : i32\n"
      << "          %ss = spirv.Select %sz, %c1, %S : i1, i32\n"
      << "          %dz = spirv.IEqual %D, %c0 : i32\n"
      << "          %ds = spirv.Select %dz, %c1, %D : i1, i32\n"
      << "          %gn_nc = spirv.UDiv %gidx, %ls : i32\n"
      << "          %gn_il = spirv.UMod %gidx, %ls : i32\n"
      << "          %gn_orb = spirv.IMul %gn_nc, %oL : i32\n"
      << "          %ilp = spirv.IAdd %gn_il, %P : i32\n"
      << "          %km1 = spirv.ISub %K, %c1 : i32\n"
      << "          %span = spirv.IMul %km1, %D : i32\n"
      << "          %gt_sp = spirv.SGreaterThan %ilp, %span : i32\n"
      << "          %num0 = spirv.ISub %ilp, %span : i32\n"
      << "          %sm1 = spirv.ISub %ss, %c1 : i32\n"
      << "          %num1 = spirv.IAdd %num0, %sm1 : i32\n"
      << "          %ols0 = spirv.UDiv %num1, %ss : i32\n"
      << "          %ol_s = spirv.Select %gt_sp, %ols0, %c0 : i1, i32\n"
      << "          %ole0 = spirv.UDiv %ilp, %ss : i32\n"
      << "          %ole1 = spirv.IAdd %ole0, %c1 : i32\n"
      << "          %ole_lt = spirv.ULessThan %ole1, %oL : i32\n"
      << "          %ol_e = spirv.Select %ole_lt, %ole1, %oL : i1, i32\n";
  auto emit_gen_bwd_dt = [&](const std::string& pfx, int dt_mode) {
    out << "          spirv.Store \"Function\" %v_bv, %z_f : f32\n"
        << "          spirv.Store \"Function\" %v_k, %ol_s : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^gbh_" << pfx << "\n"
        << "          ^gbh_" << pfx << ":\n"
        << "            %ol_" << pfx << " = spirv.Load \"Function\" %v_k : i32\n"
        << "            %oc_" << pfx << " = spirv.ULessThan %ol_" << pfx << ", %ol_e : i32\n"
        << "            spirv.BranchConditional %oc_" << pfx << ", ^gbb_" << pfx << ", ^gbe_" << pfx
        << "\n"
        << "          ^gbb_" << pfx << ":\n"
        << "            %ost_" << pfx << " = spirv.IMul %ol_" << pfx << ", %S : i32\n"
        << "            %off_" << pfx << " = spirv.ISub %ilp, %ost_" << pfx << " : i32\n"
        << "            %drm_" << pfx << " = spirv.UMod %off_" << pfx << ", %ds : i32\n"
        << "            %dok_" << pfx << " = spirv.IEqual %drm_" << pfx << ", %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dok_" << pfx << ", ^gdg_" << pfx << ", ^gdd_"
        << pfx << "\n"
        << "            ^gdg_" << pfx << ":\n"
        << "              %oi_" << pfx << " = spirv.IAdd %gn_orb, %ol_" << pfx << " : i32\n"
        << "              %ip_" << pfx << " = spirv.AccessChain %b2_v2i[%c0, %oi_" << pfx
        << "] : " << b210::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %iv_" << pfx << " = spirv.Load \"StorageBuffer\" %ip_" << pfx
        << " : vector<2xi32>\n"
        << "              %ilo_" << pfx << " = spirv.CompositeExtract %iv_" << pfx
        << "[0 : i32] : vector<2xi32>\n"
        << "              %ihi_" << pfx << " = spirv.CompositeExtract %iv_" << pfx
        << "[1 : i32] : vector<2xi32>\n"
        << "              %hz_" << pfx << " = spirv.IEqual %ihi_" << pfx << ", %c0 : i32\n"
        << "              %eq_" << pfx << " = spirv.IEqual %ilo_" << pfx << ", %gn_il : i32\n"
        << "              %mt_" << pfx << " = spirv.LogicalAnd %hz_" << pfx << ", %eq_" << pfx
        << " : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %mt_" << pfx << ", ^gmg_" << pfx << ", ^gmd_"
        << pfx << "\n"
        << "              ^gmg_" << pfx << ":\n";
    b210::emit_load_f32_dt(out, pfx + "_go", dt_mode, "%b1_f32", "%b1_i16", "%oi_" + pfx,
                           "%gv_" + pfx);
    out << "                %oa_" << pfx << " = spirv.Load \"Function\" %v_bv : f32\n"
        << "                %na_" << pfx << " = spirv.FAdd %oa_" << pfx << ", %gv_" << pfx
        << " : f32\n"
        << "                spirv.Store \"Function\" %v_bv, %na_" << pfx << " : f32\n"
        << "                spirv.Branch ^gmd_" << pfx << "\n"
        << "              ^gmd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^gdd_" << pfx << "\n"
        << "            ^gdd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %oln_" << pfx << " = spirv.IAdd %ol_" << pfx << ", %c1 : i32\n"
        << "            spirv.Store \"Function\" %v_k, %oln_" << pfx << " : i32\n"
        << "            spirv.Branch ^gbh_" << pfx << "\n"
        << "          ^gbe_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %fac_" << pfx << " = spirv.Load \"Function\" %v_bv : f32\n";
    b210::emit_store_f32_dt(out, pfx + "_st", dt_mode, "%b0_f32", "%b0_i16", "%gidx",
                            "%fac_" + pfx);
  };
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^gnbf, ^gnbh\n"
      << "          ^gnbf:\n";
  emit_gen_bwd_dt("gnbf", 0);
  out << "            spirv.Branch ^gn_dtd\n"
      << "          ^gnbh:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^gnbb, ^gnbfp16\n"
      << "            ^gnbb:\n";
  emit_gen_bwd_dt("gnbb", 1);
  out << "              spirv.Branch ^gn_hd\n"
      << "            ^gnbfp16:\n";
  emit_gen_bwd_dt("gnbh", 2);
  out << "              spirv.Branch ^gn_hd\n"
      << "            ^gn_hd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^gn_dtd\n"
      << "          ^gn_dtd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^gn_dn\n"
      << "        ^gn_dn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^nk2_dn\n"
      << "      ^nk2_dn:\n"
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
      << "@arg0_f32, @arg0_v2i, @arg0_v4f, @arg0_v4i, "
      << "@arg1_f32, @arg1_v2i, @arg1_v4f, @arg2_v4i";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
